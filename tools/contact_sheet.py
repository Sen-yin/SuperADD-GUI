"""Build a contact sheet of the user's own test images so we can see them."""
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(r'C:\Users\Admin\Desktop\test')
OUT = Path('.downloads/user_test_contact_sheet.png')

groups = sorted(d for d in ROOT.iterdir() if d.is_dir())

TW, TH = 480, 300
sheet = Image.new('RGB', (TW * 3, (TH + 26) * len(groups)), (18, 18, 22))
d = ImageDraw.Draw(sheet)

for gi, g in enumerate(groups):
    y0 = gi * (TH + 26)
    d.text((6, y0 + 6), f'{g.name}  ({len(list(g.glob("*.jpg")))} images)', fill=(240, 240, 245))
    for i, f in enumerate(sorted(g.glob('*.jpg'))):
        im = Image.open(f).convert('RGB')
        im.thumbnail((TW, TH), Image.LANCZOS)
        x = i * TW + (TW - im.width) // 2
        sheet.paste(im, (x, y0 + 22))
        d.text((i * TW + 6, y0 + 22 + im.height + 4), f.name, fill=(160, 160, 170))

sheet.save(OUT)
print('wrote', OUT, sheet.size)
