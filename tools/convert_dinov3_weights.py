"""Convert a HuggingFace-format DINOv3 safetensors checkpoint into the native
`.pth` state dict that `dinov3.hub.backbones` loads with `strict=True`.

Mapping (HF -> native DINOv3):
  embeddings.cls_token            -> cls_token
  embeddings.mask_token           -> mask_token          (squeeze to 1xC)
  embeddings.register_tokens      -> storage_tokens
  embeddings.patch_embeddings.*  -> patch_embed.proj.*
  norm.*                          -> norm.*
  layer.N.attention.q_proj.*      \
  layer.N.attention.k_proj.*       > blocks.N.attn.qkv.*  (fused q|k|v)
  layer.N.attention.v_proj.*      /
  layer.N.attention.o_proj.*      -> blocks.N.attn.proj.*
  layer.N.layer_scale1.lambda1    -> blocks.N.ls1.gamma
  layer.N.layer_scale2.lambda1    -> blocks.N.ls2.gamma
  layer.N.norm1.*                 -> blocks.N.norm1.*
  layer.N.norm2.*                 -> blocks.N.norm2.*
  layer.N.mlp.gate_proj.*         -> blocks.N.mlp.w1.*   (SwiGLU silu branch)
  layer.N.mlp.up_proj.*           -> blocks.N.mlp.w2.*   (SwiGLU linear branch)
  layer.N.mlp.down_proj.*         -> blocks.N.mlp.w3.*

The feed-forward comes in two flavours and the model's own keys decide
which mapping applies. The SwiGLU blocks above are used by the "plus"
backbones; the plain blocks (ViT-B/16, ViT-L/16) use a different pair:

  layer.N.mlp.up_proj.*           -> blocks.N.mlp.fc1.*
  layer.N.mlp.down_proj.*         -> blocks.N.mlp.fc2.*

`blocks.N.attn.qkv.bias_mask` and `rope_embed.periods` are non-persistent
derived buffers; they are taken from a freshly built model so the values match
what the native implementation expects (k-bias masked out, deterministic rope).
"""
import sys

import dinov3.hub.backbones as bb
import torch
from safetensors.torch import load_file

NATIVE_KEYS_ONLY_FROM_MODEL = {'rope_embed.periods'}


def convert(src, dst, model_name='dinov3_vith16plus'):
    hf = load_file(src, device='cpu')

    # Start from the model's own state dict so every native key exists with
    # sensible values (bias_mask, rope periods, ...).
    if model_name not in bb.__dict__:
        raise SystemExit(f'unknown model {model_name}')
    model = bb.__dict__[model_name](pretrained=False)
    native = model.state_dict()

    out = {}

    # --- embeddings / head ---
    out['cls_token'] = hf['embeddings.cls_token'].float()
    out['mask_token'] = hf['embeddings.mask_token'].reshape(1, -1).float()
    out['storage_tokens'] = hf['embeddings.register_tokens'].float()
    out['patch_embed.proj.weight'] = hf['embeddings.patch_embeddings.weight'].float()
    out['patch_embed.proj.bias'] = hf['embeddings.patch_embeddings.bias'].float()
    out['norm.weight'] = hf['norm.weight'].float()
    out['norm.bias'] = hf['norm.bias'].float()

    # --- blocks ---
    # The depth comes from the model itself. It used to be hard-coded to
    # 32, which silently produced an incomplete checkpoint for every
    # backbone that is not ViT-H/16+.
    n_layers = len(model.blocks)
    for i in range(n_layers):
        p = f'layer.{i}.'
        b = f'blocks.{i}.'

        # fused qkv: concatenate along the output dimension in q,k,v order
        qw = hf[p + 'attention.q_proj.weight']
        kw = hf[p + 'attention.k_proj.weight']
        vw = hf[p + 'attention.v_proj.weight']
        out[b + 'attn.qkv.weight'] = torch.cat([qw, kw, vw], dim=0).float()

        # bias: HF omits k_proj.bias (it is masked out in the native model),
        # so the k slice is zeros and bias_mask zeroes it again at runtime.
        qb = hf.get(p + 'attention.q_proj.bias')
        kb = hf.get(p + 'attention.k_proj.bias')
        vb = hf.get(p + 'attention.v_proj.bias')
        qb = torch.zeros(qw.shape[0]) if qb is None else qb
        kb = torch.zeros(kw.shape[0]) if kb is None else kb
        vb = torch.zeros(vw.shape[0]) if vb is None else vb
        out[b + 'attn.qkv.bias'] = torch.cat([qb, kb, vb], dim=0).float()

        out[b + 'attn.proj.weight'] = hf[p + 'attention.o_proj.weight'].float()
        out[b + 'attn.proj.bias'] = hf[p + 'attention.o_proj.bias'].float()

        out[b + 'ls1.gamma'] = hf[p + 'layer_scale1.lambda1'].float()
        out[b + 'ls2.gamma'] = hf[p + 'layer_scale2.lambda1'].float()

        out[b + 'norm1.weight'] = hf[p + 'norm1.weight'].float()
        out[b + 'norm1.bias'] = hf[p + 'norm1.bias'].float()
        out[b + 'norm2.weight'] = hf[p + 'norm2.weight'].float()
        out[b + 'norm2.bias'] = hf[p + 'norm2.bias'].float()

        # The MLP comes in two flavours, and the checkpoint has to match
        # the model's. The SwiGLU blocks (the "plus" backbones) split the
        # feed-forward into three matrices, w1/w2/w3; the plain blocks
        # (ViT-B/16, ViT-L/16) use the usual fc1/fc2 pair. Guessing wrong
        # here produces a state dict the loader rejects, so the model's
        # own keys decide which mapping to use.
        if b + 'mlp.w1.weight' in native:
            out[b + 'mlp.w1.weight'] = hf[p + 'mlp.gate_proj.weight'].float()
            out[b + 'mlp.w1.bias'] = hf[p + 'mlp.gate_proj.bias'].float()
            out[b + 'mlp.w2.weight'] = hf[p + 'mlp.up_proj.weight'].float()
            out[b + 'mlp.w2.bias'] = hf[p + 'mlp.up_proj.bias'].float()
            out[b + 'mlp.w3.weight'] = hf[p + 'mlp.down_proj.weight'].float()
            out[b + 'mlp.w3.bias'] = hf[p + 'mlp.down_proj.bias'].float()
        elif b + 'mlp.fc1.weight' in native:
            out[b + 'mlp.fc1.weight'] = hf[p + 'mlp.up_proj.weight'].float()
            out[b + 'mlp.fc1.bias'] = hf[p + 'mlp.up_proj.bias'].float()
            out[b + 'mlp.fc2.weight'] = hf[p + 'mlp.down_proj.weight'].float()
            out[b + 'mlp.fc2.bias'] = hf[p + 'mlp.down_proj.bias'].float()
        else:
            raise SystemExit(f'unknown MLP layout for block {i}')

    # derived buffers straight from the model
    for k in NATIVE_KEYS_ONLY_FROM_MODEL:
        out[k] = native[k].clone()
    for k in native:
        if k.endswith('attn.qkv.bias_mask'):
            out[k] = native[k].clone()

    missing = sorted(set(native) - set(out))
    extra = sorted(set(out) - set(native))
    bad = [(k, tuple(out[k].shape), tuple(native[k].shape))
           for k in (set(out) & set(native))
           if tuple(out[k].shape) != tuple(native[k].shape)]

    print('native keys :', len(native))
    print('converted   :', len(out))
    print('missing     :', missing)
    print('extra       :', extra)
    print('shape bad   :', bad)
    if missing or extra or bad:
        raise SystemExit('conversion produced an incompatible state dict')

    torch.save(out, dst)
    print('saved ->', dst)
    return out


if __name__ == '__main__':
    if len(sys.argv) < 3:
        raise SystemExit(
            'usage: python tools/convert_dinov3_weights.py '
            '<model.safetensors> <out.pth> [model_name]'
        )
    convert(sys.argv[1], sys.argv[2],
            sys.argv[3] if len(sys.argv) > 3 else 'dinov3_vith16plus')
