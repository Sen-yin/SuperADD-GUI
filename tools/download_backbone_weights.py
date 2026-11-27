"""Download the DINOv3 weight files for the backbones this project offers.

The heavy lifting lives in :mod:`src.core.weight_download`, which the GUI
uses as well — this script is the command-line front end for the same
thing, so the two can never drift apart.

Sources, in the order they are tried:

1. **Meta's direct link** — already in the native layout, no conversion.
2. **ModelScope (魔搭)** — mirrors the ``facebook/dinov3-*`` repositories
   and is reachable from mainland China, where Meta's CDN answers
   ``403`` and Hugging Face is license-gated.
3. **Hugging Face** — the same repositories, but the user has to accept
   Meta's DINOv3 license on the web page once before they can be fetched.

The mirrored checkpoints ship in the ``transformers`` layout, so they are
converted into the native one on the way in.

Usage::

    python tools/download_backbone_weights.py              # show what is missing
    python tools/download_backbone_weights.py --download   # fetch and convert
    python tools/download_backbone_weights.py --download --backbone dinov3_vitb16
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.core.backbones import BACKBONES
from src.core.weight_download import (
    WeightDownloadError,
    ensure_weights,
    find_weights,
    weights_dir,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--download", action="store_true",
        help="actually fetch the missing files (without it, only report)",
    )
    parser.add_argument(
        "--backbone", action="append", dest="backbones",
        help="only this backbone (may be given more than once)",
    )
    parser.add_argument(
        "--insecure", action="store_true",
        help="skip TLS certificate verification (for intercepting proxies)",
    )
    args = parser.parse_args()

    folder = weights_dir()
    folder.mkdir(parents=True, exist_ok=True)

    # Interrupted downloads leave a partial file behind; it would be
    # resumed on the next attempt, which is usually what the user wants,
    # so it is only reported, not deleted.
    stale = list(folder.glob("*.part"))
    if stale:
        print("未完成的下载（将自动续传）：")
        for f in stale:
            print(f"    {f.name}  {f.stat().st_size / 1e6:.1f} MB")
        print()

    print(f"权重目录：{folder}\n")

    wanted = [s for s in BACKBONES
              if not args.backbones or s.key in args.backbones]
    missing = []
    for spec in wanted:
        existing = find_weights(spec, folder)
        if existing:
            size = existing.stat().st_size / 1e6
            print(f"  [已就绪] {spec.label:20s} {size:7.1f} MB  {existing.name}")
        else:
            missing.append(spec)
            source = "ModelScope 魔搭" if spec.modelscope_repo else "无"
            print(f"  [缺失]   {spec.label:20s} {spec.weights_mb:7.1f} MB  {source}")

    if not missing:
        print("\n所有权重都已就绪。")
        return 0

    if not args.download:
        total = sum(s.weights_mb for s in missing)
        print(f"\n共 {len(missing)} 个缺失，合计约 {total:.0f} MB。")
        print("加上 --download 参数即可下载。")
        return 1

    print()
    failures = []
    for spec in missing:
        print(f"正在获取 {spec.label}（约 {spec.weights_mb} MB）…")
        try:
            path = ensure_weights(
                spec.key, folder=folder, insecure=args.insecure,
                on_progress=lambda done, total, msg: print(
                    f"  {msg}" + (f"  {done / 1e6:.0f}/{total / 1e6:.0f} MB"
                                 if total else "")
                ),
            )
            print(f"  完成 → {path.name}\n")
        except WeightDownloadError as exc:
            print(f"  失败：{exc}\n")
            failures.append(spec.label)

    if failures:
        print(f"以下骨干网络下载失败：{', '.join(failures)}")
        print("可以手动下载后放到上面的权重目录里。")
        return 1

    print("完成。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
