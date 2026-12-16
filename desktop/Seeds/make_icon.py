"""Draw the Seeds app icon (a Game of Life glider) and build Seeds.icns.  python3 make_icon.py OUT_DIR"""
import os
import subprocess
import sys

from PIL import Image, ImageDraw, ImageFilter

LIVE = {(1, 0), (2, 1), (0, 2), (1, 2), (2, 2)}  # the glider


def draw(size: int = 1024) -> Image.Image:
    s = size / 1024
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    # macOS icon grid: an 824 px rounded square centred on the 1024 canvas
    pad, r = 100 * s, 185 * s
    bg = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(bg)
    d.rounded_rectangle([pad, pad, size - pad, size - pad], r, fill=(17, 22, 30, 255), outline=(48, 54, 61, 255), width=max(1, int(4 * s)))
    shadow = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    ImageDraw.Draw(shadow).rounded_rectangle([pad, pad + 14 * s, size - pad, size - pad + 14 * s], r, fill=(0, 0, 0, 120))
    img.alpha_composite(shadow.filter(ImageFilter.GaussianBlur(18 * s)))
    img.alpha_composite(bg)
    cell, gap = 168 * s, 30 * s
    grid = 3 * cell + 2 * gap
    x0 = y0 = (size - grid) / 2
    glow = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    gd = ImageDraw.Draw(glow)
    for y in range(3):
        for x in range(3):
            box = [x0 + x * (cell + gap), y0 + y * (cell + gap), x0 + x * (cell + gap) + cell, y0 + y * (cell + gap) + cell]
            if (x, y) in LIVE:
                gd.rounded_rectangle(box, 34 * s, fill=(61, 220, 151, 150))
    img.alpha_composite(glow.filter(ImageFilter.GaussianBlur(26 * s)))
    cells = Image.new("RGBA", (size, size), (0, 0, 0, 0))  # its own layer, so faint cells blend instead of punching through
    cd = ImageDraw.Draw(cells)
    for y in range(3):
        for x in range(3):
            box = [x0 + x * (cell + gap), y0 + y * (cell + gap), x0 + x * (cell + gap) + cell, y0 + y * (cell + gap) + cell]
            cd.rounded_rectangle(box, 34 * s, fill=(61, 220, 151, 255) if (x, y) in LIVE else (61, 220, 151, 26))
    img.alpha_composite(cells)
    return img


def main() -> None:
    out = sys.argv[1]
    iconset = os.path.join(out, "Seeds.iconset")
    os.makedirs(iconset, exist_ok=True)
    big = draw(1024)
    big.save(os.path.join(out, "Seeds.png"))
    for px in (16, 32, 128, 256, 512):
        big.resize((px, px), Image.LANCZOS).save(os.path.join(iconset, f"icon_{px}x{px}.png"))
        big.resize((px * 2, px * 2), Image.LANCZOS).save(os.path.join(iconset, f"icon_{px}x{px}@2x.png"))
    subprocess.run(["iconutil", "-c", "icns", iconset, "-o", os.path.join(out, "Seeds.icns")], check=True)


if __name__ == "__main__":
    main()
