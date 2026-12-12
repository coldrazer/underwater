"""Build the README banner (docs/images/banner.jpg).

The background, docs/images/banner_bg.jpg, was generated with Figma's AI image
tool (gpt-image-2.5-flare). This script adds the title text on top of it.
Usage: python docs/make_banner.py
"""
import os
from PIL import Image, ImageDraw, ImageFont, ImageFilter

HERE = os.path.dirname(os.path.abspath(__file__))
IMG = os.path.join(HERE, "images")


def font(names, size):
    for n in names:
        for d in ("/usr/share/fonts/opentype/inter", "/usr/share/fonts/truetype/dejavu",
                  "/Library/Fonts", "C:/Windows/Fonts"):
            p = os.path.join(d, n)
            if os.path.exists(p):
                return ImageFont.truetype(p, size)
    return ImageFont.load_default()


bg = Image.open(os.path.join(IMG, "banner_bg.jpg")).convert("RGBA")
W, H = bg.size

# soft dark wash on the left so the text reads cleanly
wash = Image.new("RGBA", bg.size, (0, 0, 0, 0))
d = ImageDraw.Draw(wash)
for x in range(W):
    a = int(150 * max(0.0, 1 - x / (W * 0.55)) ** 1.5)
    d.line([(x, 0), (x, H)], fill=(2, 8, 20, a))
img = Image.alpha_composite(bg, wash)

title = font(["InterDisplay-Bold.otf", "Inter-Bold.otf", "DejaVuSans-Bold.ttf", "arialbd.ttf"], 88)
sub = font(["Inter-Medium.otf", "DejaVuSans.ttf", "arial.ttf"], 34)
small = font(["Inter-Regular.otf", "DejaVuSans.ttf", "arial.ttf"], 26)

lines = [
    ("Underwater Vessel Noise", title, (255, 255, 255, 255), 150),
    ("How much of the sound in the sea is ships?", sub, (190, 234, 255, 255), 265),
    ("Synthetic mixes + LightGBM  ·  10 South African stations  ·  25 bands", small,
     (127, 196, 230, 255), 322),
]
shadow = Image.new("RGBA", img.size, (0, 0, 0, 0))
sd = ImageDraw.Draw(shadow)
for text, f, _, y in lines:
    sd.text((92, y + 3), text, font=f, fill=(0, 0, 0, 200))
img = Image.alpha_composite(img, shadow.filter(ImageFilter.GaussianBlur(6)))
draw = ImageDraw.Draw(img)
for text, f, col, y in lines:
    draw.text((90, y), text, font=f, fill=col)

out = os.path.join(IMG, "banner.jpg")
img.convert("RGB").save(out, quality=92, optimize=True)
print(out)
