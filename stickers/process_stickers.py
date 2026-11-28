#!/usr/bin/env python3
"""Chroma-key, trim, outline, and export Telegram static stickers."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps

RAW = Path(__file__).parent / "raw"
OUT = Path(__file__).parent
PNG_DIR = OUT / "png"
WEBP_DIR = OUT / "webp"
PNG_DIR.mkdir(exist_ok=True)
WEBP_DIR.mkdir(exist_ok=True)

STICKERS = ["hi", "ok", "think", "work", "yay", "oops", "approve", "sleepy", "heart", "huh"]
LABELS = {
    "hi": "hi / wave",
    "ok": "thumbs-up",
    "think": "thinking",
    "work": "working",
    "yay": "celebrating",
    "oops": "oops",
    "approve": "approve please",
    "sleepy": "sleepy",
    "heart": "thanks",
    "huh": "confused",
}


def bg_mask(rgb: np.ndarray) -> np.ndarray:
    """Flood-fill chroma green from the image edges so enclosed greens (checkmark) stay."""
    h, w, _ = rgb.shape
    # median of a thin border as the key color
    border = np.concatenate([
        rgb[0:8, :, :].reshape(-1, 3),
        rgb[-8:, :, :].reshape(-1, 3),
        rgb[:, 0:8, :].reshape(-1, 3),
        rgb[:, -8:, :].reshape(-1, 3),
    ])
    key = np.median(border, axis=0).astype(np.float32)
    dist = np.sqrt(((rgb.astype(np.float32) - key) ** 2).sum(axis=2))
    close = dist < 70  # generous for JPEG banding on the flat green

    bg = np.zeros((h, w), dtype=bool)
    stack = []
    for x in range(w):
        if close[0, x]:
            stack.append((0, x))
        if close[h - 1, x]:
            stack.append((h - 1, x))
    for y in range(h):
        if close[y, 0]:
            stack.append((y, 0))
        if close[y, w - 1]:
            stack.append((y, w - 1))
    seen = np.zeros((h, w), dtype=bool)
    while stack:
        y, x = stack.pop()
        if seen[y, x] or not close[y, x]:
            continue
        seen[y, x] = True
        bg[y, x] = True
        if y > 0:
            stack.append((y - 1, x))
        if y + 1 < h:
            stack.append((y + 1, x))
        if x > 0:
            stack.append((y, x - 1))
        if x + 1 < w:
            stack.append((y, x + 1))
    return bg


def erode(mask: np.ndarray, r: int) -> np.ndarray:
    im = Image.fromarray((mask.astype(np.uint8) * 255))
    im = im.filter(ImageFilter.MinFilter(2 * r + 1))
    return np.array(im) > 127


def dilate(mask: np.ndarray, r: int) -> np.ndarray:
    im = Image.fromarray((mask.astype(np.uint8) * 255))
    im = im.filter(ImageFilter.MaxFilter(2 * r + 1))
    return np.array(im) > 127


def process(name: str) -> Image.Image:
    src = Image.open(RAW / f"{name}.jpg").convert("RGB")
    rgb = np.array(src)
    bg = bg_mask(rgb)
    # eat a couple of green fringe pixels
    fg = erode(~bg, 2)
    alpha = (fg.astype(np.uint8) * 255)
    alpha_im = Image.fromarray(alpha).filter(ImageFilter.GaussianBlur(radius=0.8))
    rgba = Image.fromarray(rgb, "RGB").convert("RGBA")
    rgba.putalpha(alpha_im)

    # trim to foreground with padding for the outline
    bbox = Image.fromarray(np.array(alpha_im) > 10).getbbox()
    if not bbox:
        raise SystemExit(f"no foreground in {name}")
    pad = 40
    l, t, r, b = bbox
    l, t = max(0, l - pad), max(0, t - pad)
    r, b = min(rgba.width, r + pad), min(rgba.height, b + pad)
    rgba = rgba.crop((l, t, r, b))

    # scale longest side to 512, leaving a little room for outline
    w, h = rgba.size
    scale = 500 / max(w, h)
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    rgba = rgba.resize((nw, nh), Image.Resampling.LANCZOS)

    # thin white outline (~4px)
    a = np.array(rgba.getchannel("A"))
    core = a > 80
    ring = dilate(core, 4) & ~erode(core, 1)
    canvas = Image.new("RGBA", (512, 512), (0, 0, 0, 0))
    ox, oy = (512 - nw) // 2, (512 - nh) // 2
    # paint outline in white
    outline = Image.new("RGBA", (nw, nh), (0, 0, 0, 0))
    outline_px = np.zeros((nh, nw, 4), dtype=np.uint8)
    outline_px[ring] = (255, 255, 255, 255)
    # slightly soften the outline edge
    outline = Image.fromarray(outline_px, "RGBA").filter(ImageFilter.GaussianBlur(radius=0.4))
    canvas.paste(outline, (ox, oy), outline)
    canvas.paste(rgba, (ox, oy), rgba)

    # trim again if we padded to 512x512 with empty space? Telegram wants one side exactly 512.
    # Keep 512x512 so both sides are 512 — that's valid (one side 512, other 512).
    return canvas


def save_webp(im: Image.Image, path: Path, max_kb: int = 500) -> None:
    for q in (95, 90, 85, 80, 75):
        im.save(path, "WEBP", lossless=False, quality=q, method=6)
        if path.stat().st_size <= max_kb * 1024:
            return
    im.save(path, "WEBP", lossless=True, method=6)


def contact_sheet(images: list[tuple[str, Image.Image]]) -> Image.Image:
    cols, rows = 5, 2
    cell, gap, header = 220, 16, 36
    W = cols * cell + (cols + 1) * gap
    H = rows * (cell + header) + (rows + 1) * gap + 48
    sheet = Image.new("RGBA", (W, H), (230, 242, 250, 255))  # light blue like the mascot bg
    draw = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 16)
        title = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 22)
    except Exception:
        font = title = ImageFont.load_default()
    draw.text((gap, 12), "Chit the Chick — sticker pack", fill=(20, 40, 70, 255), font=title)
    for i, (name, im) in enumerate(images):
        r, c = divmod(i, cols)
        x = gap + c * (cell + gap)
        y = 48 + gap + r * (cell + header + gap)
        thumb = im.copy()
        thumb.thumbnail((cell, cell - 4), Image.Resampling.LANCZOS)
        # checkerboard so transparency is visible
        chk = Image.new("RGBA", (cell, cell), (255, 255, 255, 255))
        cd = ImageDraw.Draw(chk)
        s = 12
        for yy in range(0, cell, s):
            for xx in range(0, cell, s):
                if (xx // s + yy // s) % 2 == 0:
                    cd.rectangle([xx, yy, xx + s, yy + s], fill=(220, 228, 234, 255))
        tx, ty = (cell - thumb.width) // 2, (cell - thumb.height) // 2
        chk.paste(thumb, (tx, ty), thumb)
        sheet.paste(chk, (x, y))
        label = LABELS[name]
        draw.text((x, y + cell + 6), label, fill=(20, 40, 70, 255), font=font)
    return sheet.convert("RGB")


def main() -> None:
    done = []
    for name in STICKERS:
        im = process(name)
        png = PNG_DIR / f"{name}.png"
        webp = WEBP_DIR / f"{name}.webp"
        im.save(png, "PNG")
        save_webp(im, webp)
        a = np.array(im.getchannel("A"))
        print(f"{name:8} png={png.stat().st_size//1024}KB webp={webp.stat().st_size//1024}KB "
              f"size={im.size} opaque={(a>8).mean():.2%}")
        done.append((name, im))
    sheet = contact_sheet(done)
    sheet_path = OUT / "preview-contact-sheet.png"
    sheet.save(sheet_path, "PNG")
    print("sheet", sheet_path, sheet.size, sheet_path.stat().st_size)


if __name__ == "__main__":
    main()
