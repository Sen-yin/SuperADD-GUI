"""Verify the submission packaging path end-to-end.

The real MVTec AD 2 dataset is unavailable here, so `validate_submission`
rejects the placeholder predictions (wrong file count / naming). This script
builds a *synthetic* output tree that satisfies every documented constraint
(exact per-category counts, `###_regular` / `###_mixed` naming, float16
single-channel TIFFs, binary PNGs) and then runs the real
`validate_submission` + `prepare_submission` against it.

This proves the packaging code is correct; it does NOT produce a valid
competition submission (the underlying predictions are synthetic).
"""
import shutil
import tarfile
import tempfile
from pathlib import Path

import numpy as np
import tifffile
from PIL import Image

from industrial.submission import prepare_submission, validate_submission
from industrial.types import Category, Split

EXPECTED_COUNTS = {
    Category.CAN: 321,
    Category.FABRIC: 314,
    Category.FRUIT_JELLY: 255,
    Category.RICE: 277,
    Category.SHEET_METAL: 142,
    Category.VIAL: 276,
    Category.WALLPLUGS: 232,
    Category.WALNUTS: 228,
}

SUFFIX = {Split.TEST_PRIVATE: 'regular', Split.TEST_PRIVATE_MIXED: 'mixed'}

rng = np.random.default_rng(0)
tmp = Path(tempfile.mkdtemp(prefix='superadd_submission_check_'))
anomaly_root = tmp / 'anomaly_images'
threshold_root = tmp / 'anomaly_images_thresholded'

for category, count in EXPECTED_COUNTS.items():
    for split, suffix in SUFFIX.items():
        a_dir = anomaly_root / category / split
        t_dir = threshold_root / category / split
        a_dir.mkdir(parents=True, exist_ok=True)
        t_dir.mkdir(parents=True, exist_ok=True)
        for i in range(count):
            # 256x256 float16 anomaly map
            arr = rng.random((256, 256)).astype(np.float16)
            tifffile.imwrite(a_dir / f'{i:03d}_{suffix}.tiff', arr)
            # binary PNG
            Image.fromarray((rng.random((256, 256)) > 0.5).astype(np.uint8) * 255).save(
                t_dir / f'{i:03d}_{suffix}.png')

print('synthetic outputs built at', tmp)

ok = validate_submission(tmp)
print('validate_submission ->', ok)

archive = tmp.with_suffix('.tar.gz')
prepare_submission(tmp, archive)
print('archive:', archive, f'{archive.stat().st_size / 1024 / 1024:.1f} MB')

with tarfile.open(archive) as tar:
    names = tar.getnames()
print('archive entries:', len(names))
print('sample:', names[:3])

assert ok
shutil.rmtree(tmp, ignore_errors=True)
archive.unlink(missing_ok=True)
print('SUBMISSION PACKAGING OK')
