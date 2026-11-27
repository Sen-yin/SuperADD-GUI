"""Fetching the DINOv3 backbone weights — the domain layer of it.

The upstream project assumes the checkpoint is already sitting in
``weights/`` and raises ``FileNotFoundError`` otherwise. That is a fine
assumption for a competition submission reproduced on one machine, but it
is a poor one for a GUI: the user picks a backbone, presses *开始训练*, and
has to wait to find out that a 350 MB file was never downloaded.

So the weights are fetched here instead, from whichever source is
reachable:

1. **Meta's own links** (``dl.fbaipublicfiles.com``) — the file is already
   in the native layout, so no conversion is needed. But the CDN answers
   ``403 AccessDenied`` behind many proxies and from mainland China.
2. **ModelScope (魔搭)** — mirrors the ``facebook/dinov3-*`` repositories
   verbatim, with the checkpoint in the ``transformers`` layout. This is
   the source that works from a Chinese network, and its TLS certificate
   verifies normally.
3. **Hugging Face** — the same repositories as ModelScope, but they are
   *gated*: the user has to accept Meta's DINOv3 license on the web page
   once before the files can be fetched. Only reachable where the domain
   is not blocked.

Sources 2 and 3 ship the checkpoint as ``model.safetensors`` in the
``transformers`` layout, which the native loader cannot read, so the file
is converted into the native layout on the way in. The conversion is
driven by the model itself: the native architecture is instantiated
without weights so that the derived buffers (``rope_embed.periods``, the
attention bias mask) come from a freshly built model.

The module has no Qt dependency, so both the GUI and the command line can
use it.
"""

from __future__ import annotations

import logging
import ssl
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from src.core.backbones import BackboneSpec, get_backbone

logger = logging.getLogger(__name__)

#: Called with ``(downloaded_bytes, total_bytes_or_None, message)``.
ProgressCallback = Callable[[int, int | None, str], None]


class WeightDownloadError(RuntimeError):
    """Raised when a backbone's weights could not be obtained.

    The message is written for the user, not for a log file: it says
    which file is missing, where it was looked for, and what to do about
    it.
    """


#: Where Meta hosts the native checkpoints.
META_BASE_URL = "https://dl.fbaipublicfiles.com/dinov3"

#: The ModelScope host. It serves the same repositories as Hugging Face
#: and is reachable from mainland China.
MODELSCOPE_BASE_URL = "https://www.modelscope.cn"

#: The Hugging Face host.
HUGGINGFACE_BASE_URL = "https://huggingface.co"

#: The file inside a mirrored repository.
SAFETENSORS_NAME = "model.safetensors"

#: How much is read per chunk when downloading.
CHUNK_SIZE = 1024 * 1024

#: How many times a failed transfer is retried before giving up.
MAX_ATTEMPTS = 3

#: The directory partial downloads are written to.
PART_SUFFIX = ".part"


# ── Source descriptions ────────────────────────────────────────────────────


@dataclass(frozen=True)
class WeightSource:
    """One place a checkpoint can be fetched from.

    Attributes:
        name: A short label shown in the log.
        url: Where the file lives.
        needs_conversion: Whether the file is in the ``transformers``
            layout and has to be converted into the native one.
    """

    name: str
    url: str
    needs_conversion: bool


def meta_source(spec: BackboneSpec) -> WeightSource:
    """Meta's own download link — native layout, no conversion."""
    return WeightSource(
        name="Meta 官方",
        url=f"{META_BASE_URL}/{spec.key}/{spec.weights_file}",
        needs_conversion=False,
    )


def modelscope_source(spec: BackboneSpec) -> WeightSource | None:
    """The ModelScope mirror — ``transformers`` layout, needs conversion."""
    if not spec.modelscope_repo:
        return None
    return WeightSource(
        name="ModelScope 魔搭",
        url=(
            f"{MODELSCOPE_BASE_URL}/api/v1/models/{spec.modelscope_repo}/repo"
            f"?Revision=master&FilePath={SAFETENSORS_NAME}"
        ),
        needs_conversion=True,
    )


def huggingface_source(spec: BackboneSpec) -> WeightSource | None:
    """The Hugging Face mirror — ``transformers`` layout, needs conversion.

    These repositories are license-gated: the user has to accept Meta's
    DINOv3 license on the web page once before the files can be fetched.
    """
    if not spec.hf_repo:
        return None
    return WeightSource(
        name="Hugging Face",
        url=f"{HUGGINGFACE_BASE_URL}/{spec.hf_repo}/resolve/main/{SAFETENSORS_NAME}",
        needs_conversion=True,
    )


def sources_for(spec: BackboneSpec) -> list[WeightSource]:
    """Every source to try for a backbone, best first.

    ModelScope comes before Hugging Face because it is reachable without
    a license click from a Chinese network, and the direct Meta link is
    tried first of all because it needs no conversion.
    """
    ordered = [
        meta_source(spec),
        modelscope_source(spec),
        huggingface_source(spec),
    ]
    return [s for s in ordered if s is not None]


# ── Locating the weights on disk ───────────────────────────────────────────


def weights_dir() -> Path:
    """The folder the loader reads the weight files from."""
    from industrial.paths import get_dir

    return Path(get_dir("dino_weights_dir"))


def find_weights(spec: BackboneSpec, folder: Path | None = None) -> Path | None:
    """The weight file for a backbone, if it is already on disk.

    Args:
        spec: The backbone to look for.
        folder: The weights folder; defaults to the project's.

    Returns:
        The path of the file, or ``None`` when it is not there.
    """
    folder = folder if folder is not None else weights_dir()
    matches = sorted(folder.glob(f"{spec.key}_pretrain_*.pth"))
    return matches[0] if matches else None


def is_ready(key: str, folder: Path | None = None) -> bool:
    """Whether a backbone's weights are already on disk."""
    spec = get_backbone(key)
    if spec is None:
        return False
    return find_weights(spec, folder) is not None


# ── Downloading ────────────────────────────────────────────────────────────


def _ssl_context(insecure: bool = False) -> ssl.SSLContext | None:
    """The SSL context to download with.

    Args:
        insecure: Whether to skip certificate verification.

    Returns:
        A context, or ``None`` to use Python's default.
    """
    if not insecure:
        return None
    context = ssl.create_default_context()
    context.check_hostname = False
    context.verify_mode = ssl.CERT_NONE
    return context


def _download_to(
    url: str,
    target: Path,
    on_progress: ProgressCallback | None = None,
    insecure: bool = False,
) -> None:
    """Fetch one file into ``target``, resuming a partial download.

    A ``.part`` file is used so an interrupted download never leaves a
    truncated file that looks complete. The partial file is kept when the
    transfer fails, so the next attempt continues from where it stopped
    instead of starting over.

    Args:
        url: Where to fetch from.
        target: Where to save the file.
        on_progress: Progress callback.
        insecure: Whether to skip certificate verification.

    Raises:
        WeightDownloadError: When the file could not be fetched.
    """
    part = target.with_suffix(target.suffix + PART_SUFFIX)
    context = _ssl_context(insecure)

    last_error: Exception | None = None
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            _fetch_once(url, part, on_progress, context)
        except Exception as exc:  # noqa: BLE001 - retried below
            last_error = exc
            logger.warning(
                "Download attempt %d/%d for %s failed: %s",
                attempt, MAX_ATTEMPTS, url, exc,
            )
            if attempt < MAX_ATTEMPTS:
                continue
            break
        else:
            part.replace(target)
            return

    part.unlink(missing_ok=True)
    raise WeightDownloadError(
        f"下载失败：{url}\n原因：{type(last_error).__name__}: {last_error}"
    )


def _fetch_once(
    url: str,
    part: Path,
    on_progress: ProgressCallback | None,
    context: ssl.SSLContext | None,
) -> None:
    """Do one download attempt into the ``.part`` file."""
    offset = part.stat().st_size if part.exists() else 0

    headers = {"User-Agent": "Mozilla/5.0"}
    if offset:
        headers["Range"] = f"bytes={offset}-"

    request = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(request, timeout=60, context=context) as response:
        # A server that ignores the Range header answers 200 and sends the
        # whole file, so the partial download has to start over.
        if offset and response.status != 206:
            offset = 0
            part.unlink(missing_ok=True)

        total_header = response.headers.get("Content-Length")
        total = int(total_header) + offset if total_header else None

        mode = "ab" if offset else "wb"
        with part.open(mode) as out:
            while True:
                chunk = response.read(CHUNK_SIZE)
                if not chunk:
                    break
                out.write(chunk)
                offset += len(chunk)
                if on_progress is not None:
                    on_progress(offset, total, f"正在下载 {url.split('/')[-1]}")


# ── Conversion ─────────────────────────────────────────────────────────────


def convert_safetensors(
    safetensors: Path,
    target: Path,
    model_name: str,
) -> None:
    """Convert a ``transformers``-layout checkpoint into the native one.

    The native architecture is instantiated without weights so that the
    derived buffers — the RoPE periods and the attention bias mask — come
    from a real model instead of being guessed.

    Args:
        safetensors: The downloaded ``model.safetensors``.
        target: Where the native ``.pth`` goes.
        model_name: The backbone the checkpoint belongs to.

    Raises:
        WeightDownloadError: When the conversion does not produce a state
            dict the native loader accepts.
    """
    from tools.convert_dinov3_weights import convert as convert_weights

    try:
        convert_weights(str(safetensors), str(target), model_name=model_name)
    except Exception as exc:
        raise WeightDownloadError(
            f"权重格式转换失败：{type(exc).__name__}: {exc}"
        ) from exc


# ── The public entry point ─────────────────────────────────────────────────


def ensure_weights(
    key: str,
    on_progress: ProgressCallback | None = None,
    folder: Path | None = None,
    insecure: bool = False,
) -> Path:
    """Make sure a backbone's weights are on disk, downloading them if not.

    This is the function the training path calls before the model is
    built. When the file is already there it returns immediately, so the
    common case costs nothing.

    Args:
        key: The backbone key, e.g. ``dinov3_vits16plus``.
        on_progress: Progress callback, called with
            ``(downloaded_bytes, total_bytes, message)``.
        folder: The weights folder; defaults to the project's.
        insecure: Whether to skip TLS certificate verification — for
            networks that intercept TLS with their own certificate.

    Returns:
        The path of the weight file.

    Raises:
        WeightDownloadError: When the weights could not be obtained.
    """
    spec = get_backbone(key)
    if spec is None:
        raise WeightDownloadError(f"未知的骨干网络：{key}")

    folder = folder if folder is not None else weights_dir()
    folder.mkdir(parents=True, exist_ok=True)

    existing = find_weights(spec, folder)
    if existing is not None:
        logger.info("Weights for %s already present: %s", key, existing)
        return existing

    if not spec.downloadable:
        raise WeightDownloadError(
            f"缺少 {spec.label} 的权重文件，且没有可自动下载的镜像。\n"
            f"请手动下载后放到：{folder}\n"
            f"文件名应形如：{spec.weights_file}\n"
            f"下载地址：https://ai.meta.com/resources/models-and-libraries/dinov3-downloads/"
        )

    target = folder / spec.weights_file
    errors: list[str] = []

    for source in sources_for(spec):
        if on_progress is not None:
            on_progress(0, None, f"正在从 {source.name} 获取 {spec.label} 权重…")

        try:
            if source.needs_conversion:
                raw = folder / f"{spec.key}.safetensors"
                _download_to(source.url, raw, on_progress, insecure)
                if on_progress is not None:
                    on_progress(0, None, "正在转换权重格式…")
                convert_safetensors(raw, target, spec.key)
                raw.unlink(missing_ok=True)
            else:
                _download_to(source.url, target, on_progress, insecure)
        except Exception as exc:  # noqa: BLE001 - try the next source
            errors.append(f"{source.name}: {exc}")
            logger.warning("Source %s failed for %s: %s", source.name, key, exc)
            continue

        if target.exists():
            logger.info("Fetched %s weights from %s", key, source.name)
            return target

    raise WeightDownloadError(
        f"无法获取 {spec.label} 的权重文件。\n"
        f"权重目录：{folder}\n"
        f"文件名应形如：{spec.weights_file}\n"
        f"尝试过的下载源：\n  " + "\n  ".join(errors) + "\n"
        "也可以手动下载后放到上面的目录里。"
    )


def missing_backbones(folder: Path | None = None) -> list[BackboneSpec]:
    """Every backbone whose weights are not on disk yet."""
    folder = folder if folder is not None else weights_dir()
    return [s for s in get_all_backbones() if find_weights(s, folder) is None]


def get_all_backbones() -> list[BackboneSpec]:
    """Every backbone the project offers."""
    from src.core.backbones import BACKBONES

    return list(BACKBONES)


def clear_cache(folder: Path | None = None) -> None:
    """Remove leftover ``.part`` files from interrupted downloads.

    Args:
        folder: The weights folder; defaults to the project's.
    """
    folder = folder if folder is not None else weights_dir()
    if not folder.exists():
        return
    for leftover in folder.glob("*" + PART_SUFFIX):
        leftover.unlink(missing_ok=True)


def free_disk_space(folder: Path | None = None) -> int:
    """How many bytes the weights folder occupies."""
    folder = folder if folder is not None else weights_dir()
    if not folder.exists():
        return 0
    return sum(f.stat().st_size for f in folder.glob("*.pth"))
