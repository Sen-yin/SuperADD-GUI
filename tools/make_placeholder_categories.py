"""Create placeholder MVTec AD 2 categories so the full train/test/submit loop
can be exercised end-to-end without the real (licence-restricted) dataset.

Each category gets a few synthetic 1024x1024 images in train/good, test_private
and test_private_mixed. These are NOT real MVTec AD 2 samples -- they only
exercise the code paths.
"""
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path('data/mvtec_ad_2')
CATEGORIES = [
    'can', 'fabric', 'fruit_jelly', 'rice',
    'sheet_metal', 'vial', 'wallplugs', 'walnuts',
]

rng = np.random.default_rng(0)


def synth(seed: int) -> Image.Image:
    r = np.random.default_rng(seed)
    h = w = 1024
    base = r.integers(60, 200, size=(1, 1, 3), dtype=np.uint8)
    img = np.repeat(np.repeat(base, h, axis=0), w, axis=1).astype(np.float32)

    # Add a few blobs so the images are not perfectly flat.
    for _ in range(12):
        cy, cx = r.integers(0, h), r.integers(0, w)
        rad = r.integers(20, 120)
        yy, xx = np.ogrid[:h, :w]
        mask = (yy - cy) ** 2 + (xx - cx) ** 2 <= rad ** 2
        img[mask] += r.integers(-40, 40, size=3)

    img = np.clip(img, 0, 255).astype(np.uint8)
    return Image.fromarray(img)


for cat in CATEGORIES:
    cat_dir = ROOT / cat
    for split, n in [('train/good', 6), ('test_private', 3), ('test_private_mixed', 3)]:
        d = cat_dir / split
        d.mkdir(parents=True, exist_ok=True)
        prefix = 's' if split.startswith('train') else 't'
        for i in range(n):
            f = d / f'{prefix}{i:03d}.png'
            if not f.exists():
                synth(hash((cat, split, i)) % (2 ** 31)).save(f)
    print('prepared', cat)

print('done')
