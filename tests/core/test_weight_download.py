"""Tests for the backbone weight downloader.

The tests never touch the network. The download is exercised against a
local HTTP server that serves a file, and the conversion is exercised
against a synthetic checkpoint built from the native model itself.
"""
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest
import torch

from src.core.backbones import BACKBONES, get_backbone
from src.core.weight_download import (
    WeightDownloadError,
    ensure_weights,
    find_weights,
    huggingface_source,
    is_ready,
    meta_source,
    modelscope_source,
    sources_for,
)

# ── A tiny local HTTP server, standing in for a mirror ─────────────────────


class _Handler(BaseHTTPRequestHandler):
    """Serves the file named in ``server.payload``."""

    def log_message(self, *args):
        pass

    def do_GET(self):
        payload = self.server.payload
        start = 0

        range_header = self.headers.get("Range")
        if range_header and range_header.startswith("bytes="):
            start = int(range_header.split("=")[1].split("-")[0])

        body = payload[start:]
        status = 206 if start else 200
        self.send_response(status)
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("Content-Length", str(len(body)))
        if start:
            self.send_header("Content-Range", f"bytes {start}-{len(payload)-1}")
        self.end_headers()
        self.wfile.write(body)


@pytest.fixture
def mirror():
    """A local HTTP server that serves an arbitrary payload."""
    server = HTTPServer(("127.0.0.1", 0), _Handler)
    server.payload = b""
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield server
    server.shutdown()
    server.server_close()


@pytest.fixture
def no_network(monkeypatch):
    """Make every download attempt fail.

    Without this the tests would reach out to Meta and ModelScope for
    real, which is slow and makes the suite depend on the network.
    """
    def boom(url, target, on_progress=None, insecure=False):
        raise OSError(f"network disabled: {url}")

    monkeypatch.setattr("src.core.weight_download._download_to", boom)
    return boom


# ── The source list ────────────────────────────────────────────────────────


class TestSources:
    def test_the_meta_link_comes_first(self):
        spec = get_backbone("dinov3_vitb16")
        assert sources_for(spec)[0].name == "Meta 官方"

    def test_the_meta_link_points_at_the_native_file(self):
        spec = get_backbone("dinov3_vitb16")
        source = meta_source(spec)
        assert source.url.endswith(spec.weights_file)
        # The native layout needs no conversion.
        assert source.needs_conversion is False

    def test_the_mirrors_need_conversion(self):
        spec = get_backbone("dinov3_vitb16")
        assert modelscope_source(spec).needs_conversion is True
        assert huggingface_source(spec).needs_conversion is True

    def test_the_modelscope_mirror_names_the_checkpoint(self):
        spec = get_backbone("dinov3_vitb16")
        assert spec.modelscope_repo in modelscope_source(spec).url
        assert "model.safetensors" in modelscope_source(spec).url

    def test_a_backbone_without_a_modelscope_mirror_is_not_auto_downloadable(self):
        # ViT-L/16+ has no ModelScope mirror, so it cannot be fetched
        # unattended — the UI has to say so rather than promise a
        # download that never starts.
        spec = get_backbone("dinov3_vitl16plus")
        assert modelscope_source(spec) is None
        assert spec.auto_downloadable is False

    def test_a_backbone_with_a_mirror_is_auto_downloadable(self):
        for spec in BACKBONES:
            if spec.modelscope_repo:
                assert spec.auto_downloadable is True

    def test_every_auto_downloadable_backbone_has_a_modelscope_mirror(self):
        # ModelScope is the source that works from a Chinese network, so
        # every backbone that can be fetched unattended needs one.
        for spec in BACKBONES:
            if spec.auto_downloadable:
                assert spec.modelscope_repo, spec.key

    def test_the_mirrored_repositories_are_the_huggingface_ones(self):
        for spec in BACKBONES:
            if spec.modelscope_repo and spec.hf_repo:
                assert spec.modelscope_repo == spec.hf_repo


# ── Locating the weights ───────────────────────────────────────────────────


class TestLocating:
    def test_a_missing_file_is_not_found(self, tmp_path):
        spec = get_backbone("dinov3_vitb16")
        assert find_weights(spec, tmp_path) is None

    def test_the_file_is_found_by_its_pattern(self, tmp_path):
        spec = get_backbone("dinov3_vitb16")
        target = tmp_path / spec.weights_file
        target.write_bytes(b"x")
        assert find_weights(spec, tmp_path) == target

    def test_is_ready_follows_the_file(self, tmp_path):
        spec = get_backbone("dinov3_vitb16")
        assert is_ready(spec.key, tmp_path) is False
        (tmp_path / spec.weights_file).write_bytes(b"x")
        assert is_ready(spec.key, tmp_path) is True

    def test_an_unknown_backbone_is_never_ready(self, tmp_path):
        assert is_ready("dinov3_nope", tmp_path) is False


# ── Downloading ────────────────────────────────────────────────────────────


class TestDownload:
    def test_the_file_is_fetched(self, mirror, tmp_path):
        mirror.payload = b"hello world" * 1000
        url = f"http://127.0.0.1:{mirror.server_port}/file.pth"
        target = tmp_path / "out.pth"

        from src.core.weight_download import _download_to

        _download_to(url, target)
        assert target.read_bytes() == mirror.payload

    def test_the_progress_callback_reports_the_total(self, mirror, tmp_path):
        mirror.payload = b"x" * 5000
        url = f"http://127.0.0.1:{mirror.server_port}/file.pth"
        target = tmp_path / "out.pth"

        from src.core.weight_download import _download_to

        seen = []
        _download_to(url, target, on_progress=lambda d, t, m: seen.append((d, t)))
        assert seen
        assert seen[-1][0] == 5000
        assert seen[-1][1] == 5000

    def test_an_interrupted_download_resumes(self, mirror, tmp_path):
        mirror.payload = b"y" * 4000
        url = f"http://127.0.0.1:{mirror.server_port}/file.pth"
        target = tmp_path / "out.pth"

        from src.core.weight_download import _download_to

        # Pretend a previous attempt got half way.
        part = target.with_suffix(target.suffix + ".part")
        part.write_bytes(mirror.payload[:1000])

        _download_to(url, target)
        assert target.read_bytes() == mirror.payload
        assert not part.exists()

    def test_a_failure_leaves_no_partial_file(self, tmp_path):
        url = "http://127.0.0.1:1/does-not-exist.pth"
        target = tmp_path / "out.pth"

        from src.core.weight_download import _download_to

        with pytest.raises(WeightDownloadError):
            _download_to(url, target)

        assert not target.exists()
        assert not target.with_suffix(target.suffix + ".part").exists()


# ── The public entry point ─────────────────────────────────────────────────


class TestEnsureWeights:
    def test_an_unknown_backbone_is_rejected(self, tmp_path):
        with pytest.raises(WeightDownloadError, match="未知"):
            ensure_weights("dinov3_nope", folder=tmp_path)

    def test_an_existing_file_is_returned_as_is(self, tmp_path):
        spec = get_backbone("dinov3_vitb16")
        target = tmp_path / spec.weights_file
        target.write_bytes(b"already here")
        assert ensure_weights(spec.key, folder=tmp_path) == target

    def test_a_backbone_without_a_mirror_says_so(self, tmp_path):
        spec = get_backbone("dinov3_vitl16plus")
        with pytest.raises(WeightDownloadError) as exc:
            ensure_weights(spec.key, folder=tmp_path)
        # The message has to tell the user where to put the file.
        assert str(tmp_path) in str(exc.value)

    def test_every_source_is_tried_before_giving_up(self, tmp_path, no_network):
        # No source works — the error must name all of them, so the user
        # knows what was attempted.
        with pytest.raises(WeightDownloadError) as exc:
            ensure_weights("dinov3_vitb16", folder=tmp_path)
        message = str(exc.value)
        assert "Meta 官方" in message
        assert "ModelScope 魔搭" in message
        assert "Hugging Face" in message

    def test_a_failed_download_is_reported_as_a_download_error(
        self, tmp_path, no_network,
    ):
        with pytest.raises(WeightDownloadError):
            ensure_weights("dinov3_vitb16", folder=tmp_path)

    def test_the_fallback_source_is_used_when_the_first_fails(
        self, tmp_path, monkeypatch,
    ):
        spec = get_backbone("dinov3_vitb16")
        calls = []

        def fake_download(url, target, on_progress=None, insecure=False):
            calls.append(url)
            if "fbaipublicfiles" in url:
                raise OSError("403")
            # The mirror serves the checkpoint as safetensors; the
            # conversion then produces the native file.
            target.write_bytes(b"raw")

        monkeypatch.setattr("src.core.weight_download._download_to", fake_download)

        def fake_convert(raw, target, model_name):
            Path(target).write_bytes(b"converted")

        monkeypatch.setattr(
            "src.core.weight_download.convert_safetensors", fake_convert,
        )

        result = ensure_weights(spec.key, folder=tmp_path)
        assert result == tmp_path / spec.weights_file
        assert any("fbaipublicfiles" in u for u in calls)
        assert any("modelscope" in u for u in calls)


# ── The conversion ─────────────────────────────────────────────────────────


class TestConversion:
    """The converter has to handle both MLP layouts.

    The "plus" backbones use SwiGLU (w1/w2/w3); the plain ones use
    fc1/fc2. Guessing wrong produces a state dict the loader rejects.
    """

    def _hf_style_state(self, model_name: str) -> dict:
        """Build a ``transformers``-layout state dict from the native one.

        The feed-forward is the tricky part: the "plus" backbones use
        SwiGLU (three matrices) and the plain ones use fc1/fc2. The
        helper emits whichever the model actually has.
        """
        import dinov3.hub.backbones as bb

        model = getattr(bb, model_name)(pretrained=False)
        native = model.state_dict()
        out = {
            "embeddings.cls_token": native["cls_token"],
            "embeddings.mask_token": native["mask_token"].reshape(1, 1, -1),
            "embeddings.register_tokens": native["storage_tokens"],
            "embeddings.patch_embeddings.weight": native["patch_embed.proj.weight"],
            "embeddings.patch_embeddings.bias": native["patch_embed.proj.bias"],
            "norm.weight": native["norm.weight"],
            "norm.bias": native["norm.bias"],
        }
        swiglu = "blocks.0.mlp.w1.weight" in native
        for i in range(len(model.blocks)):
            p = f"layer.{i}."
            b = f"blocks.{i}."
            qkv_w = native[b + "attn.qkv.weight"]
            qkv_b = native[b + "attn.qkv.bias"]
            step = qkv_w.shape[0] // 3
            out[p + "attention.q_proj.weight"] = qkv_w[:step]
            out[p + "attention.k_proj.weight"] = qkv_w[step:2 * step]
            out[p + "attention.v_proj.weight"] = qkv_w[2 * step:]
            out[p + "attention.q_proj.bias"] = qkv_b[:step]
            out[p + "attention.v_proj.bias"] = qkv_b[2 * step:]
            out[p + "attention.o_proj.weight"] = native[b + "attn.proj.weight"]
            out[p + "attention.o_proj.bias"] = native[b + "attn.proj.bias"]
            out[p + "layer_scale1.lambda1"] = native[b + "ls1.gamma"]
            out[p + "layer_scale2.lambda1"] = native[b + "ls2.gamma"]
            out[p + "norm1.weight"] = native[b + "norm1.weight"]
            out[p + "norm1.bias"] = native[b + "norm1.bias"]
            out[p + "norm2.weight"] = native[b + "norm2.weight"]
            out[p + "norm2.bias"] = native[b + "norm2.bias"]
            if swiglu:
                out[p + "mlp.gate_proj.weight"] = native[b + "mlp.w1.weight"]
                out[p + "mlp.gate_proj.bias"] = native[b + "mlp.w1.bias"]
                out[p + "mlp.up_proj.weight"] = native[b + "mlp.w2.weight"]
                out[p + "mlp.up_proj.bias"] = native[b + "mlp.w2.bias"]
                out[p + "mlp.down_proj.weight"] = native[b + "mlp.w3.weight"]
                out[p + "mlp.down_proj.bias"] = native[b + "mlp.w3.bias"]
            else:
                out[p + "mlp.up_proj.weight"] = native[b + "mlp.fc1.weight"]
                out[p + "mlp.up_proj.bias"] = native[b + "mlp.fc1.bias"]
                out[p + "mlp.down_proj.weight"] = native[b + "mlp.fc2.weight"]
                out[p + "mlp.down_proj.bias"] = native[b + "mlp.fc2.bias"]
        return out

    def _write_safetensors(self, path: Path, state: dict) -> None:
        from safetensors.torch import save_file

        save_file(state, str(path))

    def test_a_swiglu_backbone_converts(self, tmp_path):
        from tools.convert_dinov3_weights import convert

        state = self._hf_style_state("dinov3_vits16plus")
        src = tmp_path / "model.safetensors"
        dst = tmp_path / "out.pth"
        self._write_safetensors(src, state)

        convert(str(src), str(dst), model_name="dinov3_vits16plus")
        assert dst.exists()

        # The result must load into the native model with strict=True.
        import dinov3.hub.backbones as bb
        model = bb.dinov3_vits16plus(pretrained=False)
        converted = torch.load(dst, map_location="cpu", weights_only=True)
        model.load_state_dict(converted, strict=True)

    def test_a_plain_mlp_backbone_converts(self, tmp_path):
        from tools.convert_dinov3_weights import convert

        state = self._hf_style_state("dinov3_vitb16")
        src = tmp_path / "model.safetensors"
        dst = tmp_path / "out.pth"
        self._write_safetensors(src, state)

        convert(str(src), str(dst), model_name="dinov3_vitb16")
        assert dst.exists()

        import dinov3.hub.backbones as bb
        model = bb.dinov3_vitb16(pretrained=False)
        converted = torch.load(dst, map_location="cpu", weights_only=True)
        model.load_state_dict(converted, strict=True)

    def test_the_converter_rejects_an_unknown_model(self, tmp_path):
        from tools.convert_dinov3_weights import convert

        src = tmp_path / "model.safetensors"
        dst = tmp_path / "out.pth"
        self._write_safetensors(src, {"x": torch.zeros(2)})
        with pytest.raises(SystemExit):
            convert(str(src), str(dst), model_name="dinov3_nope")
