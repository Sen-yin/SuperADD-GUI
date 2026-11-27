"""The DINOv3 backbones this project can train on — Qt-free.

A backbone is more than a name: it decides how many transformer blocks it
has, and the feature-layer indices have to fall inside that range. Getting
this wrong does not fail politely — ``get_intermediate_layers`` asserts and
the training run dies halfway through.

So the block count lives here, next to the name, and the UI asks this
module for the valid layer presets instead of hard-coding one list that
only works for the biggest model.

Every number here was read from the installed ``dinov3`` package rather
than copied from a table: each factory was instantiated with
``pretrained=False`` and its blocks measured. The weight file names come
from the package's own URL builder, so the download matches what the
loader will look for.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class BackboneSpec:
    """One DINOv3 backbone.

    Attributes:
        key: The name the model factory is looked up under.
        label: The name shown in the UI.
        blocks: How many transformer blocks the model has.
        embed_dim: The width of the feature vectors.
        params_m: The parameter count, in millions.
        weights_file: The name of the weight file in the weights folder.
        weights_mb: The size of that file, in megabytes.
        note: A short remark shown as the combo box tooltip.
        hf_repo: The Hugging Face repository holding the checkpoint, or
            ``None`` when the model has no public checkpoint.
        modelscope_repo: The ModelScope (魔搭) mirror of the same
            checkpoint. This is the source that actually works from
            mainland China: Meta's own links are blocked and the
            Hugging Face repositories are license-gated.
    """

    key: str
    label: str
    blocks: int
    embed_dim: int
    params_m: int
    weights_file: str
    weights_mb: int
    note: str = ""

    #: The Hugging Face repository, e.g. ``facebook/dinov3-vitb16-pretrain-lvd1689m``.
    hf_repo: str | None = None

    #: The ModelScope mirror, e.g. ``facebook/dinov3-vitb16-pretrain-lvd1689m``.
    modelscope_repo: str | None = None

    @property
    def summary(self) -> str:
        """A one-line description of the backbone's size."""
        return f"{self.blocks} 层 · {self.embed_dim} 维 · {self.params_m}M 参数"

    @property
    def downloadable(self) -> bool:
        """Whether a checkpoint for this backbone can be fetched at all.

        True even for the Hugging Face repositories, which are
        license-gated: the fetch only works for a user who has accepted
        Meta's DINOv3 license and whose network can reach the domain.
        """
        return bool(self.modelscope_repo or self.hf_repo)

    @property
    def auto_downloadable(self) -> bool:
        """Whether the weights can be fetched without any manual step.

        The ModelScope mirror is the only source that works unattended
        from a mainland Chinese network: it needs no license click and
        its TLS certificate verifies normally.
        """
        return bool(self.modelscope_repo)


#: Every backbone the UI offers, largest first.
BACKBONES: tuple[BackboneSpec, ...] = (
    BackboneSpec(
        key="dinov3_vith16plus",
        label="DINOv3 ViT-H/16+",
        blocks=32,
        embed_dim=1280,
        params_m=841,
        weights_file="dinov3_vith16plus_pretrain_lvd1689m-7c1da9a5.pth",
        weights_mb=3200,
        note="精度最高，速度最慢，显存占用最大（默认）",
        hf_repo="facebook/dinov3-vith16plus-pretrain-lvd1689m",
        modelscope_repo="facebook/dinov3-vith16plus-pretrain-lvd1689m",
    ),
    BackboneSpec(
        key="dinov3_vitl16plus",
        label="DINOv3 ViT-L/16+",
        blocks=24,
        embed_dim=1024,
        params_m=404,
        weights_file="dinov3_vitl16plus_pretrain_lvd1689m-46503df0.pth",
        weights_mb=1600,
        note="精度与速度的折中，显存占用约为 H 的一半",
        hf_repo="facebook/dinov3-vitl16plus-pretrain-lvd1689m",
        # Meta never mirrored ViT-L/16+ to ModelScope, and Hugging Face
        # gates it behind a manual license acceptance, so this backbone
        # cannot be fetched automatically from a Chinese network.
        modelscope_repo=None,
    ),
    BackboneSpec(
        key="dinov3_vitl16",
        label="DINOv3 ViT-L/16",
        blocks=24,
        embed_dim=1024,
        params_m=303,
        weights_file="dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth",
        weights_mb=1210,
        note="与 ViT-L/16+ 同深度，普通 MLP 结构，可自动下载",
        hf_repo="facebook/dinov3-vitl16-pretrain-lvd1689m",
        modelscope_repo="facebook/dinov3-vitl16-pretrain-lvd1689m",
    ),
    BackboneSpec(
        key="dinov3_vitb16",
        label="DINOv3 ViT-B/16",
        blocks=12,
        embed_dim=768,
        params_m=86,
        weights_file="dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth",
        weights_mb=350,
        note="最轻量，训练最快，适合先跑通流程",
        hf_repo="facebook/dinov3-vitb16-pretrain-lvd1689m",
        modelscope_repo="facebook/dinov3-vitb16-pretrain-lvd1689m",
    ),
    BackboneSpec(
        key="dinov3_vits16plus",
        label="DINOv3 ViT-S/16+",
        blocks=12,
        embed_dim=384,
        params_m=29,
        weights_file="dinov3_vits16plus_pretrain_lvd1689m-4057cbaa.pth",
        weights_mb=120,
        note="体积最小，适合显卡显存的机器",
        hf_repo="facebook/dinov3-vits16plus-pretrain-lvd1689m",
        modelscope_repo="facebook/dinov3-vits16plus-pretrain-lvd1689m",
    ),
)

#: The backbone used when nothing else is specified.
DEFAULT_BACKBONE = "dinov3_vith16plus"


def get_backbone(key: str) -> BackboneSpec | None:
    """Look a backbone up by its key.

    Args:
        key: The factory name, e.g. ``dinov3_vith16plus``.

    Returns:
        The spec, or ``None`` when the name is unknown.
    """
    for spec in BACKBONES:
        if spec.key == key:
            return spec
    return None


def backbone_keys() -> list[str]:
    """Every backbone key, largest first."""
    return [spec.key for spec in BACKBONES]


#: The layer presets, as fractions of the model's depth.
#:
#: They are expressed as fractions rather than fixed indices so that the
#: same preset means the same *depth* on a 12-block model and on a 32-block
#: one. The fractions were chosen so that all four presets reproduce the
#: original ViT-H/16+ selections exactly — ``7, 15, 23, 31`` and friends —
#: so models trained with them stay reproducible.
LAYER_PRESETS: tuple[tuple[str, tuple[float, ...]], ...] = (
    ("四层均匀", (0.21875, 0.46875, 0.71875, 0.96875)),
    ("四层偏前", (0.15625, 0.34375, 0.53125, 0.71875)),
    ("三层偏后", (0.34375, 0.53125, 0.71875)),
    ("单层", (0.71875,)),
)

#: The preset used when the user has not chosen one.
DEFAULT_PRESET_INDEX = 0


def layers_for_preset(preset_index: int, blocks: int) -> list[int]:
    """Turn a layer preset into concrete block indices.

    The indices are clamped into the model's real depth, and duplicates are
    dropped — a 12-block model cannot take the layer 31 that a 32-block
    model uses. On a shallow model the presets can collapse onto each
    other, so they are spread out evenly instead.

    Args:
        preset_index: Which preset to use.
        blocks: The backbone's block count.

    Returns:
        The block indices, ascending.
    """
    if blocks <= 0:
        return []

    if 0 <= preset_index < len(LAYER_PRESETS):
        fractions = LAYER_PRESETS[preset_index][1]
    else:
        fractions = LAYER_PRESETS[DEFAULT_PRESET_INDEX][1]

    indices: list[int] = []
    for fraction in fractions:
        # ``int`` truncates towards zero, putting the fraction on a real
        # block; ``round`` would sometimes land on ``blocks`` itself, which
        # does not exist.
        index = min(int(fraction * blocks), blocks - 1)
        if index >= 0 and index not in indices:
            indices.append(index)

    # A shallow model makes the fractions collide. Spread the layers out
    # evenly over the depth instead, so "four layers" really is four
    # different layers.
    if len(indices) < len(fractions) and len(fractions) <= blocks:
        indices = _evenly_spaced(len(fractions), blocks)

    return sorted(indices)


def _evenly_spaced(count: int, blocks: int) -> list[int]:
    """Pick ``count`` block indices spread evenly over the model's depth.

    Args:
        count: How many layers to pick.
        blocks: The backbone's block count.

    Returns:
        The indices, ascending.
    """
    if count <= 0 or blocks <= 0:
        return []
    if count == 1:
        return [blocks - 1]
    if count >= blocks:
        return list(range(blocks))

    # The last layer is always included — the deepest features are the
    # ones that separate the anomalies.
    step = (blocks - 1) / (count - 1)
    indices = sorted({min(round(i * step), blocks - 1) for i in range(count)})
    # Rounding can still collapse two of them; top up from the end.
    for candidate in range(blocks - 1, -1, -1):
        if len(indices) >= count:
            break
        if candidate not in indices:
            indices.append(candidate)
    return sorted(indices[:count])


def default_layers(blocks: int) -> list[int]:
    """The layer indices used when the user picks nothing.

    Args:
        blocks: The backbone's block count.

    Returns:
        The block indices, ascending.
    """
    return layers_for_preset(DEFAULT_PRESET_INDEX, blocks)


def preset_label(preset_index: int, blocks: int) -> str:
    """The text shown in the layer dropdown for one preset.

    Args:
        preset_index: Which preset to describe.
        blocks: The backbone's block count.

    Returns:
        A label like ``7, 15, 23, 31``.
    """
    layers = layers_for_preset(preset_index, blocks)
    return ", ".join(str(x) for x in layers)


def valid_layers(blocks: int) -> list[int]:
    """Every block index a model with this depth has.

    Args:
        blocks: The backbone's block count.

    Returns:
        The indices, ``0`` to ``blocks - 1``.
    """
    return list(range(max(0, blocks)))
