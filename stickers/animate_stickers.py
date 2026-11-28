#!/usr/bin/env python3
"""Procedural looping video stickers (WEBM VP9 + alpha) from the static chick PNGs."""
from __future__ import annotations

import math
import random
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps

ROOT = Path(__file__).resolve().parent
PNG_DIR = ROOT / "png"
WEBM_DIR = ROOT / "webm"
FRAME_ROOT = Path("/tmp/chit-anim-frames")
WEBM_DIR.mkdir(exist_ok=True)

FPS = 24
DURATION = 2.0
NFRAMES = int(FPS * DURATION)  # 48
SIZE = 512
MAX_BYTES = 256 * 1024

MOMENTS = ["hi", "ok", "think", "work", "yay", "oops", "approve", "sleepy", "heart", "huh"]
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

YELLOW = (252, 216, 40, 255)
NAVY = (10, 40, 110, 255)
WHITE = (255, 255, 255, 255)


def load(name: str) -> Image.Image:
    return Image.open(PNG_DIR / f"{name}.png").convert("RGBA")


def arr(im: Image.Image) -> np.ndarray:
    return np.array(im)


def to_im(a: np.ndarray) -> Image.Image:
    return Image.fromarray(a, "RGBA")


def alpha(im: Image.Image) -> np.ndarray:
    return np.array(im.getchannel("A"))


def dilate(mask: np.ndarray, r: int) -> np.ndarray:
    if r <= 0:
        return mask
    im = Image.fromarray((mask.astype(np.uint8) * 255))
    return np.array(im.filter(ImageFilter.MaxFilter(2 * r + 1))) > 127


def erode(mask: np.ndarray, r: int) -> np.ndarray:
    if r <= 0:
        return mask
    im = Image.fromarray((mask.astype(np.uint8) * 255))
    return np.array(im.filter(ImageFilter.MinFilter(2 * r + 1))) > 127


def bbox_of(mask: np.ndarray):
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())


def body_color(im: Image.Image) -> tuple[int, int, int, int]:
    a = arr(im)
    opa = a[:, :, 3] > 200
    # prefer bright yellow (not white outline, not beak)
    y = (a[:, :, 0] > 200) & (a[:, :, 1] > 170) & (a[:, :, 1] < 240) & (a[:, :, 2] < 80) & opa
    if y.sum() < 100:
        y = opa
    mean = a[y][:, :3].mean(axis=0)
    return (int(mean[0]), int(mean[1]), int(mean[2]), 255)


def find_eyes(im: Image.Image) -> list[tuple[float, float, float, float]]:
    a = arr(im)
    r, g, b, al = a[:, :, 0], a[:, :, 1], a[:, :, 2], a[:, :, 3]
    navy = (al > 200) & (b > r + 40) & (b > g + 20) & (r < 90)
    ys, xs = np.where(navy)
    if len(xs) < 30:
        return []
    pts = np.stack([xs.astype(float), ys.astype(float)], axis=1)
    # 2-means
    c0, c1 = pts[0], pts[-1]
    for _ in range(12):
        d0 = np.linalg.norm(pts - c0, axis=1)
        d1 = np.linalg.norm(pts - c1, axis=1)
        g0, g1 = pts[d0 <= d1], pts[d0 > d1]
        if len(g0) and len(g1):
            c0, c1 = g0.mean(0), g1.mean(0)
    eyes = []
    for c, grp in ((c0, pts[np.linalg.norm(pts - c0, axis=1) <= np.linalg.norm(pts - c1, axis=1)]),
                   (c1, pts[np.linalg.norm(pts - c0, axis=1) > np.linalg.norm(pts - c1, axis=1)])):
        if len(grp) < 10:
            continue
        rx = max(6, (grp[:, 0].max() - grp[:, 0].min()) / 2 + 2)
        ry = max(6, (grp[:, 1].max() - grp[:, 1].min()) / 2 + 2)
        eyes.append((float(c[0]), float(c[1]), float(rx), float(ry)))
    eyes.sort(key=lambda e: e[0])
    return eyes


def apply_blink(im: Image.Image, eyes, amount: float, color) -> Image.Image:
    """amount 0 = open, 1 = fully closed."""
    if amount <= 0.02 or not eyes:
        return im
    out = im.copy()
    draw = ImageDraw.Draw(out)
    for cx, cy, rx, ry in eyes:
        # eyelid comes down from the top of the eye
        top = cy - ry - 1
        bot = cy - ry + (2 * ry + 2) * amount
        # slightly wider than the eye so edges are covered
        box = [cx - rx * 1.15, top, cx + rx * 1.15, bot]
        draw.ellipse(box, fill=color)
        # a faint crease line when nearly closed
        if amount > 0.7:
            y = cy + ry * 0.15
            draw.arc([cx - rx, y - 3, cx + rx, y + 5], 0, 180, fill=(230, 170, 20, 255), width=2)
    return out


def transform(im: Image.Image, *, scale_x=1.0, scale_y=1.0, angle=0.0,
              dx=0.0, dy=0.0, pivot=None) -> Image.Image:
    """Scale/rotate around pivot (default: bottom-center of opaque pixels), then translate."""
    a = alpha(im)
    bb = bbox_of(a > 10)
    if bb is None:
        return im
    l, t, r, b = bb
    if pivot is None:
        pivot = ((l + r) / 2, b)  # feet
    # scale about pivot: resize then offset so pivot stays
    w, h = im.size
    nw = max(1, int(round(w * scale_x)))
    nh = max(1, int(round(h * scale_y)))
    scaled = im.resize((nw, nh), Image.Resampling.BICUBIC)
    # pivot in scaled coords
    px, py = pivot[0] * scale_x, pivot[1] * scale_y
    canvas = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    # paste so that (px,py) lands on original pivot, plus dx/dy
    ox = int(round(pivot[0] - px + dx))
    oy = int(round(pivot[1] - py + dy))
    canvas.paste(scaled, (ox, oy), scaled)
    if abs(angle) > 0.05:
        canvas = canvas.rotate(angle, center=(pivot[0] + dx, pivot[1] + dy),
                               resample=Image.Resampling.BICUBIC)
    return canvas


def left_profile(mask: np.ndarray) -> np.ndarray:
    h, w = mask.shape
    out = np.full(h, -1, dtype=int)
    for y in range(h):
        xs = np.where(mask[y])[0]
        if len(xs):
            out[y] = int(xs[0])
    return out


def detect_left_limb(im: Image.Image, min_protrude: int = 18) -> tuple[np.ndarray, tuple[float, float]] | None:
    """Mask of a left-side protruding limb (wave / thumbs-up) and a shoulder pivot."""
    mask = alpha(im) > 20
    prof = left_profile(mask)
    valid = prof >= 0
    if valid.sum() < 20:
        return None
    # torso left edge ≈ median of rows that aren't the most protruding 25%
    vals = prof[valid]
    torso = int(np.median(vals))
    # protrusion rows
    rows = np.where(valid & (prof < torso - min_protrude))[0]
    if len(rows) < 8:
        return None
    y0, y1 = int(rows.min()), int(rows.max())
    # expand a little
    y0 = max(0, y0 - 4)
    y1 = min(mask.shape[0] - 1, y1 + 6)
    cut = torso + 6
    limb = np.zeros_like(mask)
    limb[y0:y1 + 1, :cut] = mask[y0:y1 + 1, :cut]
    # drop any bit of the head that sneaked in (upper-left of a big head)
    # keep the connected component that contains the leftmost tip
    ys, xs = np.where(limb)
    if len(xs) == 0:
        return None
    tip_i = int(np.argmin(xs))
    seed = (int(ys[tip_i]), int(xs[tip_i]))
    # flood fill
    keep = np.zeros_like(limb)
    stack = [seed]
    h, w = limb.shape
    while stack:
        y, x = stack.pop()
        if y < 0 or y >= h or x < 0 or x >= w or keep[y, x] or not limb[y, x]:
            continue
        keep[y, x] = True
        stack.extend(((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)))
    if keep.sum() < 80:
        return None
    # shoulder: rightmost pixel of the limb near its vertical middle
    ys, xs = np.where(keep)
    mid = (ys.min() + ys.max()) / 2
    band = keep.copy()
    band[: int(mid - 20), :] = False
    band[int(mid + 20) :, :] = False
    bys, bxs = np.where(band if band.any() else keep)
    pivot = (float(bxs.max() - 2), float(bys.mean()))
    return keep, pivot


def rotate_limb(im: Image.Image, limb: np.ndarray, pivot: tuple[float, float], angle: float) -> Image.Image:
    if abs(angle) < 0.35:
        return im  # keep the loop perfectly seamless at t=0
    a = arr(im)
    # leave a generous stump; fill the cleared wedge with nearby body color
    yy, xx = np.ogrid[: a.shape[0], : a.shape[1]]
    dist = np.sqrt((xx - pivot[0]) ** 2 + (yy - pivot[1]) ** 2)
    clear = limb & (dist > 24)
    base = a.copy()
    base[clear] = 0
    fill = np.array(Image.fromarray(base, "RGBA").filter(ImageFilter.MaxFilter(13)))
    hole = clear & (base[:, :, 3] == 0) & (fill[:, :, 3] > 128)
    base[hole] = fill[hole]
    layer = a.copy()
    layer[~(dilate(limb, 2))] = 0  # include the white outline around the limb
    base_im = to_im(base)
    rot = to_im(layer).rotate(angle, center=pivot, resample=Image.Resampling.BICUBIC)
    out = Image.alpha_composite(base_im, rot)
    # stamp the original shoulder (with its shading) back on top so the joint stays clean
    patch = a.copy()
    feather = np.clip((22 - dist) / 8.0, 0, 1)
    patch[:, :, 3] = (patch[:, :, 3].astype(np.float32) * feather).astype(np.uint8)
    return Image.alpha_composite(out, to_im(patch))


def extract_color_blob(im: Image.Image, pred) -> tuple[Image.Image, Image.Image, tuple[float, float]]:
    """Return (base with blob removed + filled, blob layer, center)."""
    a = arr(im)
    mask = pred(a)
    if mask.sum() < 10:
        return im, Image.new("RGBA", im.size, (0, 0, 0, 0)), (SIZE / 2, SIZE / 2)
    mask_d = dilate(mask, 2)
    ys, xs = np.where(mask)
    cx, cy = float(xs.mean()), float(ys.mean())
    layer = a.copy()
    layer[~mask_d] = 0
    base = a.copy()
    base[mask_d] = 0
    # fill the hole with nearby body yellow by a simple inward bleed
    fill = Image.fromarray(base, "RGBA").filter(ImageFilter.MaxFilter(7))
    fill_a = np.array(fill)
    hole = mask_d & (base[:, :, 3] == 0)
    base[hole] = fill_a[hole]
    return to_im(base), to_im(layer), (cx, cy)


def paste_scaled(base: Image.Image, layer: Image.Image, center, scale: float) -> Image.Image:
    if scale == 1.0:
        return Image.alpha_composite(base, layer)
    w, h = layer.size
    nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
    # scale about center
    # first crop to blob bbox to keep resize cheap and clean
    a = np.array(layer.getchannel("A"))
    bb = bbox_of(a > 0)
    if not bb:
        return base
    l, t, r, b = bb
    pad = 4
    l, t = max(0, l - pad), max(0, t - pad)
    r, b = min(w - 1, r + pad), min(h - 1, b + pad)
    crop = layer.crop((l, t, r + 1, b + 1))
    cw, ch = crop.size
    sw, sh = max(1, int(cw * scale)), max(1, int(ch * scale))
    scaled = crop.resize((sw, sh), Image.Resampling.BICUBIC)
    # original center should stay
    ox = int(round(center[0] - (center[0] - l) * scale))
    oy = int(round(center[1] - (center[1] - t) * scale))
    out = base.copy()
    out.alpha_composite(scaled, (ox, oy))
    return out


def blink_amount(t: float, at=0.55, width=0.12) -> float:
    # one quick blink per loop, seamless (0 at 0 and 1)
    d = min(abs(t - at), abs(t - at - 1), abs(t - at + 1))
    if d >= width:
        return 0.0
    # 0->1->0 inside the window
    u = d / width
    return float(0.5 + 0.5 * math.cos(math.pi * u))  # 1 at center, 0 at edges... wait
    # at d=0 (center) we want 1, at d=width we want 0
    # 0.5+0.5*cos(pi*u): u=0 -> 1, u=1 -> 0. Yes.


def bob_scales(t: float, amp=0.045) -> tuple[float, float, float]:
    s = math.sin(2 * math.pi * t)
    sy = 1 + amp * s
    sx = 1 - amp * 0.7 * s
    dy = -8 * amp * 20 * max(0, s)  # slight lift on stretch
    return sx, sy, dy


# --- per-moment animations -------------------------------------------------

def anim_hi(im, t, ctx):
    sx, sy, dy = bob_scales(t, 0.03)
    limb, pivot = ctx["limb"]
    angle = 13 * math.sin(2 * math.pi * t)  # wave
    posed = rotate_limb(im, limb, pivot, angle) if limb is not None else im
    posed = apply_blink(posed, ctx["eyes"], blink_amount(t), ctx["color"])
    return transform(posed, scale_x=sx, scale_y=sy, dy=dy)


def anim_ok(im, t, ctx):
    sx, sy, dy = bob_scales(t, 0.04)
    # a little proud nod
    ang = 4 * math.sin(2 * math.pi * t)
    posed = apply_blink(im, ctx["eyes"], blink_amount(t, at=0.4), ctx["color"])
    if ctx.get("limb"):
        limb, pivot = ctx["limb"]
        posed = rotate_limb(posed, limb, pivot, 8 * math.sin(2 * math.pi * t + 0.4))
    return transform(posed, scale_x=sx, scale_y=sy, angle=ang, dy=dy)


def anim_think(im, t, ctx):
    ang = 7 * math.sin(2 * math.pi * t)
    posed = apply_blink(im, ctx["eyes"], blink_amount(t, at=0.7, width=0.1), ctx["color"])
    posed = transform(posed, angle=ang, dy=3 * math.sin(2 * math.pi * t))
    # three thought dots, cycling
    draw = ImageDraw.Draw(posed)
    # place above-right of the head
    a = alpha(im) > 20
    ys, xs = np.where(a)
    hx, hy = int(min(xs.max() + 8, 430)), int(ys.min() + 28)
    positions = [(hx + 6, hy - 4), (hx + 24, hy - 18), (hx + 40, hy - 34)]
    for i, (x, y) in enumerate(positions):
        phase = (t * 1.0 + i / 3.0) % 1.0
        alpha_d = int(255 * max(0, math.sin(math.pi * phase) ** 1.2))
        r = 6 + i * 2
        if alpha_d > 8:
            draw.ellipse([x - r, y - r, x + r, y + r], fill=(10, 40, 110, alpha_d))
            draw.ellipse([x - r + 2, y - r + 2, x - 1, y - 1], fill=(255, 255, 255, min(200, alpha_d)))
    return posed


def anim_work(im, t, ctx):
    # typing jiggle: two small positions, plus a slower bob
    jx = 2.2 * math.sin(2 * math.pi * t * 6)
    jy = 1.6 * math.sin(2 * math.pi * t * 8 + 0.3)
    sx, sy, dy = bob_scales(t, 0.02)
    posed = apply_blink(im, ctx["eyes"], blink_amount(t, at=0.35, width=0.1), ctx["color"])
    return transform(posed, scale_x=sx, scale_y=sy, dx=jx, dy=dy + jy)


def anim_yay(im, t, ctx):
    # hop: up and down twice in the loop, squash on landing
    hop = abs(math.sin(2 * math.pi * t * 1))  # 0 at start/end, 1 at mid — one hop? 
    # two hops: sin(4pi t)
    phase = (1 - math.cos(4 * math.pi * t)) / 2  # 0-1-0-1-0, two hops, seamless
    # actually (1-cos(4pi t))/2 is 0 at t=0 and t=1, 1 at 1/4 and 3/4. Good.
    # squash when near the ground (phase near 0)
    land = math.cos(4 * math.pi * t)  # 1 on ground, -1 at apex
    squash = 0.06 * max(0, land)
    sy = 1 - squash + 0.04 * phase
    sx = 1 + squash * 0.8 - 0.03 * phase
    dy = -70 * phase
    posed = apply_blink(im, ctx["eyes"], blink_amount(t, at=0.2, width=0.08), ctx["color"])
    posed = transform(posed, scale_x=sx, scale_y=sy, dy=dy)
    # confetti
    rng = random.Random(7)
    draw = ImageDraw.Draw(posed)
    colors = [(255, 90, 90, 255), (80, 180, 255, 255), (255, 210, 40, 255),
              (120, 220, 120, 255), (255, 140, 40, 255), (255, 255, 255, 255)]
    for i in range(16):
        seed = rng.random()
        x0 = 120 + (i * 17) % 280
        speed = 60 + (i * 13) % 80
        drift = 18 * math.sin(2 * math.pi * (t + seed))
        # wrap fall for a seamless loop
        y = (40 + speed * t + i * 20) % 500
        x = x0 + drift
        col = colors[i % len(colors)]
        if i % 3 == 0:
            draw.ellipse([x, y, x + 7, y + 7], fill=col)
        else:
            draw.rectangle([x, y, x + 5, y + 8], fill=col)
    return posed


def anim_oops(im, t, ctx):
    # nervous shake + the extracted sweat drop slides down and loops
    shake = 2.5 * math.sin(2 * math.pi * t * 8)
    sx, sy, dy = bob_scales(t, 0.02)
    base, drop, center = ctx["sweat"]
    posed = apply_blink(base, ctx["eyes"], blink_amount(t, at=0.8, width=0.1), ctx["color"])
    posed = transform(posed, scale_x=sx, scale_y=sy, dx=shake, dy=dy)
    # drop slides ~40px down, fades at the bottom, reappears at the top of its path
    u = (t + 0.0) % 1.0
    drop_dy = 48 * u
    fade = 1.0
    if u < 0.08:
        fade = u / 0.08
    elif u > 0.82:
        fade = max(0, (1 - u) / 0.18)
    d = drop.copy()
    if fade < 1:
        da = np.array(d)
        da[:, :, 3] = (da[:, :, 3].astype(np.float32) * fade).astype(np.uint8)
        d = to_im(da)
    # also a tiny second drop delayed
    posed = posed.copy()
    posed.alpha_composite(d, (int(shake), int(drop_dy)))
    return posed


def anim_approve(im, t, ctx):
    sx, sy, dy = bob_scales(t, 0.035)
    posed = apply_blink(im, ctx["eyes"], blink_amount(t, at=0.45), ctx["color"])
    # slight nod as if offering the card
    ang = 3 * math.sin(2 * math.pi * t)
    return transform(posed, scale_x=sx, scale_y=sy, angle=ang, dy=dy)


def anim_sleepy(im, t, ctx):
    sx, sy, dy = bob_scales(t, 0.025)
    ang = 3 * math.sin(2 * math.pi * t)
    posed = transform(im, scale_x=sx, scale_y=sy, angle=ang, dy=dy)
    draw = ImageDraw.Draw(posed)
    try:
        font_s = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 22)
        font_m = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 28)
        font_l = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 34)
    except Exception:
        font_s = font_m = font_l = ImageFont.load_default()
    fonts = [font_s, font_m, font_l]
    a = alpha(im) > 20
    ys, xs = np.where(a)
    origin = (int(xs.max() - 20), int(ys.min() + 30))
    for i, font in enumerate(fonts):
        phase = (t + i / 3) % 1.0
        x = origin[0] + 18 * i + 8 * math.sin(2 * math.pi * phase)
        y = origin[1] - 90 * phase
        fade = math.sin(math.pi * phase)
        col = (30, 50, 110, int(230 * fade))
        draw.text((x, y), "z", font=font, fill=col)
    return posed


def anim_heart(im, t, ctx):
    sx, sy, dy = bob_scales(t, 0.03)
    pulse = 1.0 + 0.12 * (0.5 - 0.5 * math.cos(2 * math.pi * t * 2))  # two beats, seamless
    base, heart, center = ctx["heart"]
    posed = apply_blink(base, ctx["eyes"], blink_amount(t, at=0.6, width=0.1), ctx["color"])
    posed = paste_scaled(posed, heart, center, pulse)
    return transform(posed, scale_x=sx, scale_y=sy, dy=dy)


def anim_huh(im, t, ctx):
    # confused head tilt, pendulum, plus a "?"
    ang = 12 * math.sin(2 * math.pi * t)
    posed = apply_blink(im, ctx["eyes"], blink_amount(t, at=0.3, width=0.1), ctx["color"])
    posed = transform(posed, angle=ang, dy=2 * math.sin(2 * math.pi * t))
    draw = ImageDraw.Draw(posed)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 54)
    except Exception:
        font = ImageFont.load_default()
    a = alpha(im) > 20
    ys, xs = np.where(a)
    x = int(xs.max() - 10)
    y = int(ys.min() - 8 + 6 * math.sin(2 * math.pi * t + 1))
    # pop in and stay, slight bob — always visible so the loop is readable
    fade = 0.75 + 0.25 * math.sin(2 * math.pi * t)
    col = (15, 40, 110, int(255 * fade))
    # white outline for legibility
    for ox, oy in ((-2, 0), (2, 0), (0, -2), (0, 2), (-1, -1), (1, 1)):
        draw.text((x + ox, y + oy), "?", font=font, fill=(255, 255, 255, col[3]))
    draw.text((x, y), "?", font=font, fill=col)
    return posed


ANIMS = {
    "hi": anim_hi,
    "ok": anim_ok,
    "think": anim_think,
    "work": anim_work,
    "yay": anim_yay,
    "oops": anim_oops,
    "approve": anim_approve,
    "sleepy": anim_sleepy,
    "heart": anim_heart,
    "huh": anim_huh,
}


def prepare_ctx(name: str, im: Image.Image) -> dict:
    ctx = {"eyes": find_eyes(im), "color": body_color(im), "limb": (None, None)}
    if name in {"hi", "ok"}:
        found = detect_left_limb(im, min_protrude=16 if name == "hi" else 22)
        if found:
            ctx["limb"] = found
    if name == "oops":
        def pred(a):
            r, g, b, al = a[:, :, 0], a[:, :, 1], a[:, :, 2], a[:, :, 3]
            return (al > 200) & (b > 200) & (g > 180) & (r < 200) & (b > r + 30) & (g > r + 15)
        ctx["sweat"] = extract_color_blob(im, pred)
    if name == "heart":
        def pred(a):
            r, g, b, al = a[:, :, 0], a[:, :, 1], a[:, :, 2], a[:, :, 3]
            return (al > 180) & (r > 160) & (g < 100) & (b < 100)
        ctx["heart"] = extract_color_blob(im, pred)
    return ctx


def encode_webm(frame_dir: Path, dest: Path, crf: int) -> None:
    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-framerate", str(FPS),
        "-i", str(frame_dir / "%03d.png"),
        "-c:v", "libvpx-vp9", "-pix_fmt", "yuva420p", "-auto-alt-ref", "0",
        "-b:v", "0", "-crf", str(crf), "-an",
        "-deadline", "good", "-cpu-used", "2",
        "-metadata", "title=Chit the Chick",
        str(dest),
    ]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(r.stderr[-800:])


def render_moment(name: str) -> Path:
    im = load(name)
    ctx = prepare_ctx(name, im)
    fn = ANIMS[name]
    frame_dir = FRAME_ROOT / name
    if frame_dir.exists():
        for p in frame_dir.glob("*.png"):
            p.unlink()
    frame_dir.mkdir(parents=True, exist_ok=True)
    print(f"  {name}: eyes={len(ctx['eyes'])} limb={ctx['limb'][0] is not None if isinstance(ctx['limb'], tuple) else False}")
    for i in range(NFRAMES):
        t = i / NFRAMES
        frame = fn(im, t, ctx)
        if frame.size != (SIZE, SIZE):
            canvas = Image.new("RGBA", (SIZE, SIZE), (0, 0, 0, 0))
            canvas.paste(frame, (0, 0), frame)
            frame = canvas
        frame.save(frame_dir / f"{i:03d}.png")
    dest = WEBM_DIR / f"{name}.webm"
    # try a few CRFs to stay under 256KB without looking mushy
    for crf in (34, 38, 42, 46, 50):
        encode_webm(frame_dir, dest, crf)
        size = dest.stat().st_size
        print(f"    crf={crf} {size} bytes")
        if size <= MAX_BYTES:
            break
    else:
        raise RuntimeError(f"{name} still {dest.stat().st_size} bytes after CRF 50")
    return dest


def contact_preview(moments: list[str]) -> None:
    """Static mid-frame sheet + a looping grid GIF."""
    mid = NFRAMES // 2
    cells = []
    for name in moments:
        im = Image.open(FRAME_ROOT / name / f"{mid:03d}.png").convert("RGBA")
        cells.append((name, im))
    cols, rows = 5, 2
    cell, gap, header = 220, 16, 36
    W = cols * cell + (cols + 1) * gap
    H = rows * (cell + header) + (rows + 1) * gap + 48
    sheet = Image.new("RGBA", (W, H), (230, 242, 250, 255))
    draw = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 16)
        title = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 22)
    except Exception:
        font = title = ImageFont.load_default()
    draw.text((gap, 12), "Chit the Chick — moving stickers", fill=(20, 40, 70, 255), font=title)
    for i, (name, im) in enumerate(cells):
        r, c = divmod(i, cols)
        x = gap + c * (cell + gap)
        y = 48 + gap + r * (cell + header + gap)
        thumb = im.copy()
        thumb.thumbnail((cell, cell - 4), Image.Resampling.LANCZOS)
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
        draw.text((x, y + cell + 6), LABELS[name], fill=(20, 40, 70, 255), font=font)
    sheet_path = ROOT / "preview-moves.png"
    sheet.convert("RGB").save(sheet_path, "PNG")
    print("sheet", sheet_path, sheet_path.stat().st_size)

    # grid GIF at 12 fps (every other frame), small cells
    gif_cell = 140
    gw = cols * gif_cell + (cols + 1) * 8
    gh = rows * gif_cell + (rows + 1) * 8
    gif_frames = []
    # use 24 frames (every other) for a 1s? Wait duration is 2s at 24fps, every other = 24 frames at 12fps = 2s. Good.
    for i in range(0, NFRAMES, 2):
        canvas = Image.new("RGBA", (gw, gh), (230, 242, 250, 255))
        for k, name in enumerate(moments):
            r, c = divmod(k, cols)
            fr = Image.open(FRAME_ROOT / name / f"{i:03d}.png").convert("RGBA")
            fr.thumbnail((gif_cell - 4, gif_cell - 4), Image.Resampling.LANCZOS)
            x = 8 + c * (gif_cell + 8) + (gif_cell - fr.width) // 2
            y = 8 + r * (gif_cell + 8) + (gif_cell - fr.height) // 2
            canvas.alpha_composite(fr, (x, y))
        gif_frames.append(canvas.convert("P", palette=Image.Palette.ADAPTIVE, colors=128))
    gif_path = ROOT / "preview-moves.gif"
    gif_frames[0].save(
        gif_path, save_all=True, append_images=gif_frames[1:],
        duration=int(1000 / (FPS / 2)), loop=0, optimize=True, disposal=2,
    )
    print("gif", gif_path, gif_path.stat().st_size)


def main() -> None:
    FRAME_ROOT.mkdir(parents=True, exist_ok=True)
    for name in MOMENTS:
        render_moment(name)
    contact_preview(MOMENTS)
    print("done")


if __name__ == "__main__":
    main()
