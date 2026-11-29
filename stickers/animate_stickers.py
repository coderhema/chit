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
# Opaque pixels must stay well inside the canvas (Telegram crop / visual clip).
# Pinned limb warps keep the body still; this margin is enforced on every frame.
SAFE_MARGIN = 24
BORDER_CHECK = 24
# Extra inset when placing the still character, so antialias fringes stay inside 24px.
PLACE_MARGIN = 28

# Max bone-warp angles (degrees) for pinned limb animations. 0 at t=0 and t=1.
PIN_ANGLE = {"hi": 18.0, "ok": 10.0}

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
    """amount 0 = open, 1 = fully closed. Drawn at 2x so the lid edge is antialiased."""
    if amount <= 0.001 or not eyes:
        return im
    w, h = im.size
    overlay = Image.new("RGBA", (w * 2, h * 2), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    for cx, cy, rx, ry in eyes:
        top = cy - ry - 1
        bot = cy - ry + (2 * ry + 2) * amount
        box = [2 * (cx - rx * 1.15), 2 * top, 2 * (cx + rx * 1.15), 2 * bot]
        draw.ellipse(box, fill=color)
        if amount > 0.7:
            y = cy + ry * 0.15
            draw.arc([2 * (cx - rx), 2 * (y - 3), 2 * (cx + rx), 2 * (y + 5)],
                     0, 180, fill=(230, 170, 20, 255), width=3)
    lid = overlay.resize((w, h), Image.Resampling.BOX)
    return Image.alpha_composite(im, lid)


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


def _smoothstep(t: np.ndarray | float) -> np.ndarray | float:
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _limb_tip(limb: np.ndarray, pivot: tuple[float, float]) -> tuple[float, float]:
    ys, xs = np.where(limb)
    py = pivot[1]
    tip_i = int(np.argmin(xs.astype(np.float64) + 0.04 * np.abs(ys - py)))
    return float(xs[tip_i]), float(ys[tip_i])


def pin_weight_map(limb: np.ndarray, pivot: tuple[float, float], pin_radius: float = 26.0) -> tuple[np.ndarray, tuple[float, float]]:
    """Bone weights: 0 along the whole shoulder seam, 1 at the limb tip.

    The pin is a vertical strip at the attachment (not just a disk around the
    pivot). That keeps the joint from tearing when the top or bottom of the
    wing swings.
    """
    from scipy.ndimage import distance_transform_edt

    h, w = limb.shape
    px, py = float(pivot[0]), float(pivot[1])
    tip = _limb_tip(limb, pivot)
    yy, xx = np.indices((h, w))
    outside = distance_transform_edt(~limb)
    mem = _smoothstep((8.0 - outside) / 8.0)
    # 0 at the vertical shoulder seam, 1 at the tip's x
    span = max(px - tip[0], 8.0)
    across = (px - xx) / span
    # Pin a band at the seam (~10px, plus 18% of the wing width)
    pin_w = max(12.0 / span, 0.22)
    along = _smoothstep((across - pin_w) / max(0.25, 1.0 - pin_w))
    # Never rotate pixels on or to the right of the seam
    along = np.where(xx >= px - 4, 0.0, along)
    # Extra pin at the upper and lower attachment creases so they don't open a notch.
    lys, lxs = np.where(limb)
    y_top, y_bot = float(lys.min()), float(lys.max())
    corner = np.exp(-((yy - y_top) / 16.0) ** 2) * np.exp(-((xx - px) / 16.0) ** 2)
    corner = np.maximum(corner, np.exp(-((yy - y_bot) / 16.0) ** 2) * np.exp(-((xx - px) / 16.0) ** 2))
    along = along * (1.0 - 0.85 * np.clip(corner, 0, 1))
    weight = mem * along
    return weight.astype(np.float32), tip


def _bilinear_splat(src: np.ndarray, sy: np.ndarray, sx: np.ndarray,
                    dest_x: np.ndarray, dest_y: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Forward-warp selected source pixels with bilinear coverage splat (premultiplied)."""
    h, w = shape
    out = np.zeros((h, w, 4), dtype=np.float64)
    premul = src[sy, sx].astype(np.float64)
    premul[:, :3] *= (premul[:, 3] / 255.0)[:, None]
    x0 = np.floor(dest_x).astype(np.int32)
    y0 = np.floor(dest_y).astype(np.int32)
    fx = dest_x - x0
    fy = dest_y - y0
    for ox, oy, ww in (
        (0, 0, (1 - fx) * (1 - fy)),
        (1, 0, fx * (1 - fy)),
        (0, 1, (1 - fx) * fy),
        (1, 1, fx * fy),
    ):
        x = x0 + ox
        y = y0 + oy
        valid = (x >= 0) & (x < w) & (y >= 0) & (y < h) & (ww > 1e-8)
        if not np.any(valid):
            continue
        xv, yv, wv = x[valid], y[valid], ww[valid]
        np.add.at(out, (yv, xv), premul[valid] * wv[:, None])
    # un-premultiply; keep splat alpha (coverage-weighted)
    alpha = np.clip(out[:, :, 3], 0, 255)
    rgb = out[:, :, :3]
    nz = alpha > 0.5
    rgb[nz] = rgb[nz] / (alpha[nz] / 255.0)[:, None]
    out[:, :, :3] = rgb
    out[:, :, 3] = alpha
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def swing_aabb(limb: np.ndarray, pivot: tuple[float, float], max_angle: float,
               pin_radius: float = 26.0) -> tuple[int, int, int, int]:
    """Axis-aligned bounds of the limb after the full pin-warp swing."""
    weight, _ = pin_weight_map(limb, pivot, pin_radius)
    ys, xs = np.where(weight > 0.02)
    px, py = float(pivot[0]), float(pivot[1])
    wts = weight[ys, xs]
    dx = xs.astype(np.float64) - px
    dy = ys.astype(np.float64) - py
    xs_all = [xs.astype(np.float64)]
    ys_all = [ys.astype(np.float64)]
    for sign in (1.0, -1.0):
        ang = np.deg2rad(sign * max_angle) * wts
        c, s = np.cos(ang), np.sin(ang)
        xs_all.append(px + dx * c + dy * s)
        ys_all.append(py - dx * s + dy * c)
    xa = np.concatenate(xs_all)
    ya = np.concatenate(ys_all)
    return int(np.floor(xa.min())), int(np.floor(ya.min())), int(np.ceil(xa.max())), int(np.ceil(ya.max()))


def place_still(im: Image.Image, content_box, margin: int = PLACE_MARGIN) -> Image.Image:
    """One uniform scale+center of the still character so content_box sits inside margin."""
    l, t, r, b = content_box
    avail = SIZE - 2 * margin
    bw, bh = r - l + 1, b - t + 1
    scale = min(1.0, avail / bw, avail / bh)
    new_w, new_h = bw * scale, bh * scale
    new_l = margin + (avail - new_w) / 2
    new_t = margin + (avail - new_h) / 2
    already = (scale >= 0.999 and l >= margin and t >= margin
               and r <= SIZE - 1 - margin and b <= SIZE - 1 - margin)
    if already:
        return im
    ox = new_l - l * scale
    oy = new_t - t * scale
    affine = (1 / scale, 0, -ox / scale, 0, 1 / scale, -oy / scale)
    out = im.transform((SIZE, SIZE), Image.Transform.AFFINE, affine,
                       resample=Image.Resampling.BICUBIC)
    a = arr(out)
    a[a[:, :, 3] < 8] = 0
    return to_im(a)


def settle_for_swing(im: Image.Image, name: str, max_angle: float,
                     margin: int = PLACE_MARGIN) -> Image.Image:
    """Scale the still pose once so the body and the full limb swing stay inside margin."""
    found = detect_left_limb(im, min_protrude=16 if name == "hi" else 22)
    box = bbox_of(alpha(im) > 10)
    if box is None:
        return im
    if found:
        limb, pivot = found
        sl, st, sr, sb = swing_aabb(limb, pivot, max_angle)
        box = (min(box[0], sl), min(box[1], st), max(box[2], sr), max(box[3], sb))
    return place_still(im, box, margin)


def _sample_bilinear(src: np.ndarray, sy: np.ndarray, sx: np.ndarray) -> np.ndarray:
    """Bilinear sample RGBA at floating source coords; out-of-bounds is clear."""
    h, w = src.shape[:2]
    out = np.zeros((sy.size, 4), dtype=np.float32)
    valid = (sx >= 0) & (sy >= 0) & (sx < w - 1) & (sy < h - 1)
    if not np.any(valid):
        return out
    x = sx[valid]
    y = sy[valid]
    x0 = np.floor(x).astype(np.int32)
    y0 = np.floor(y).astype(np.int32)
    x1, y1 = x0 + 1, y0 + 1
    fx, fy = (x - x0).astype(np.float32), (y - y0).astype(np.float32)
    s = src.astype(np.float32)
    w00 = (1 - fx) * (1 - fy)
    w10 = fx * (1 - fy)
    w01 = (1 - fx) * fy
    w11 = fx * fy
    out[valid] = (
        s[y0, x0] * w00[:, None]
        + s[y0, x1] * w10[:, None]
        + s[y1, x0] * w01[:, None]
        + s[y1, x1] * w11[:, None]
    )
    return out


def _fill_tri(out: np.ndarray, src: np.ndarray, dest: np.ndarray, source: np.ndarray) -> None:
    """Rasterize one dest triangle, sampling the source triangle."""
    h, w = out.shape[:2]
    minx = max(0, int(np.floor(dest[:, 0].min())))
    maxx = min(w - 1, int(np.ceil(dest[:, 0].max())))
    miny = max(0, int(np.floor(dest[:, 1].min())))
    maxy = min(h - 1, int(np.ceil(dest[:, 1].max())))
    if minx > maxx or miny > maxy:
        return
    v0, v1, v2 = dest[0], dest[1], dest[2]
    den = (v1[1] - v2[1]) * (v0[0] - v2[0]) + (v2[0] - v1[0]) * (v0[1] - v2[1])
    if abs(den) < 1e-8:
        return
    xs = np.arange(minx, maxx + 1)
    ys = np.arange(miny, maxy + 1)
    xx, yy = np.meshgrid(xs, ys)
    # Test pixel centers so adjacent triangles share a cover and don't crack.
    px_ = xx.astype(np.float64) + 0.5
    py_ = yy.astype(np.float64) + 0.5
    a = ((v1[1] - v2[1]) * (px_ - v2[0]) + (v2[0] - v1[0]) * (py_ - v2[1])) / den
    b = ((v2[1] - v0[1]) * (px_ - v2[0]) + (v0[0] - v2[0]) * (py_ - v2[1])) / den
    c = 1.0 - a - b
    mask = (a >= -1e-5) & (b >= -1e-5) & (c >= -1e-5)
    if not mask.any():
        return
    sx = a[mask] * source[0, 0] + b[mask] * source[1, 0] + c[mask] * source[2, 0]
    sy = a[mask] * source[0, 1] + b[mask] * source[1, 1] + c[mask] * source[2, 1]
    sampled = _sample_bilinear(src, sy, sx)
    # don't paint empty source into dest
    keep = sampled[:, 3] >= 4
    if not keep.any():
        return
    yy_m = yy[mask][keep]
    xx_m = xx[mask][keep]
    out[yy_m, xx_m] = sampled[keep]


def _box_down2(img: np.ndarray) -> np.ndarray:
    """2x2 premultiplied box filter, 2x RGBA -> 1x."""
    h, w = img.shape[:2]
    premul = img.astype(np.float32, copy=True)
    premul[:, :, :3] *= (premul[:, :, 3:4] / 255.0)
    down = premul.reshape(h // 2, 2, w // 2, 2, 4).mean(axis=(1, 3))
    alpha = down[:, :, 3]
    nz = alpha > 0.5
    down[nz, :3] /= (alpha[nz] / 255.0)[:, None]
    down[~nz] = 0
    return down


def _close_alpha_holes(img: np.ndarray) -> np.ndarray:
    """Inpaint 1px cracks whose opposite neighbours are both opaque."""
    out = img.copy()
    for _ in range(2):
        a = out[:, :, 3]
        hole = a < 4
        for axis in (0, 1):
            prev = np.roll(out, 1, axis=axis)
            nxt = np.roll(out, -1, axis=axis)
            mid = hole & (prev[:, :, 3] > 128) & (nxt[:, :, 3] > 128)
            if mid.any():
                out[mid] = (prev[mid].astype(np.float32) + nxt[mid].astype(np.float32)) * 0.5
    return out


def _forward_mesh_warp(src: np.ndarray, weight: np.ndarray, pivot: tuple[float, float],
                       angle: float, cell: int = 3, scale: int = 2) -> np.ndarray:
    """Puppet-mesh warp: deform a grid around the pinned shoulder and rasterize.

    Rasterizes at `scale` (default 2x) and box-filters back to 1x so the
    moving outline is antialiased and doesn't sparkle from frame to frame.
    Even a 0° warp goes through this path so the rest pose matches its
    neighbors (no snap back to the unfiltered original).
    """
    h, w = src.shape[:2]
    out = np.zeros((h * scale, w * scale, 4), dtype=np.float32)
    ys, xs = np.where(weight > 0.01)
    if len(xs) == 0:
        return np.zeros((h, w, 4), dtype=np.float32)
    px, py = float(pivot[0]), float(pivot[1])
    theta = np.deg2rad(angle)
    x0, x1 = max(0, int(xs.min()) - cell), min(w - 1, int(xs.max()) + cell)
    y0, y1 = max(0, int(ys.min()) - cell), min(h - 1, int(ys.max()) + cell)
    gx = np.unique(np.clip(np.append(np.arange(x0, x1 + 1, cell), x1), 0, w - 1))
    gy = np.unique(np.clip(np.append(np.arange(y0, y1 + 1, cell), y1), 0, h - 1))
    grid_x, grid_y = np.meshgrid(gx, gy)
    wts = weight[grid_y, grid_x]
    ang = wts * theta
    c, s = np.cos(ang), np.sin(ang)
    dx, dy = grid_x.astype(np.float64) - px, grid_y.astype(np.float64) - py
    # Dest is in the supersampled pixel grid; source stays in 1x coordinates.
    dest_x = (px + dx * c + dy * s) * scale
    dest_y = (py - dx * s + dy * c) * scale
    for iy in range(len(gy) - 1):
        for ix in range(len(gx) - 1):
            if (wts[iy, ix] + wts[iy, ix + 1] + wts[iy + 1, ix] + wts[iy + 1, ix + 1]) < 0.01:
                continue
            src_q = np.array([
                [gx[ix], gy[iy]],
                [gx[ix + 1], gy[iy]],
                [gx[ix + 1], gy[iy + 1]],
                [gx[ix], gy[iy + 1]],
            ], dtype=np.float64)
            dst_q = np.array([
                [dest_x[iy, ix], dest_y[iy, ix]],
                [dest_x[iy, ix + 1], dest_y[iy, ix + 1]],
                [dest_x[iy + 1, ix + 1], dest_y[iy + 1, ix + 1]],
                [dest_x[iy + 1, ix], dest_y[iy + 1, ix]],
            ], dtype=np.float64)
            _fill_tri(out, src, dst_q[[0, 1, 2]], src_q[[0, 1, 2]])
            _fill_tri(out, src, dst_q[[0, 2, 3]], src_q[[0, 2, 3]])
    out = _close_alpha_holes(out)
    if scale == 2:
        return _box_down2(out)
    if scale == 1:
        return out
    # fallback
    im = to_im(np.clip(np.rint(out), 0, 255).astype(np.uint8))
    im = im.resize((w, h), Image.Resampling.BOX)
    return arr(im).astype(np.float32)


def make_pin_base(im: Image.Image, limb: np.ndarray, weight: np.ndarray,
                  pivot: tuple[float, float]) -> Image.Image:
    """Still body with the moving limb softly erased.

    A feathered fade (not a hard mask cut) hides the original wing so the
    warped layer can replace it without a flickering seam or double edge.
    """
    a = arr(im).astype(np.float32)
    fade = _smoothstep((weight - 0.04) / 0.18)
    a[:, :, 3] *= (1.0 - fade)
    a[a[:, :, 3] < 1] = 0
    return to_im(np.clip(np.rint(a), 0, 255).astype(np.uint8))


def pin_warp_limb(im: Image.Image, limb: np.ndarray, pivot: tuple[float, float],
                  angle: float, pin_radius: float = 26.0,
                  weight: np.ndarray | None = None,
                  base: Image.Image | None = None) -> Image.Image:
    """Puppet-warp only the limb around a pinned shoulder; the body is unchanged.

    A mesh over the wing is deformed around the joint (weight 0 on the shoulder
    seam, 1 at the tip) and rasterized, so the wing stays solid. Angle is
    degrees, PIL-style CCW.
    """
    a = arr(im)
    if weight is None:
        weight, _ = pin_weight_map(limb, pivot, pin_radius)
    if base is None:
        base = make_pin_base(im, limb, weight, pivot)

    # Always resample (even at 0°) so the rest pose doesn't snap back to the
    # unfiltered original. 2x raster + box downsample keeps the outline stable.
    warped = _forward_mesh_warp(a, weight, pivot, angle, cell=3, scale=2)
    warped_im = to_im(np.clip(np.rint(warped), 0, 255).astype(np.uint8))
    return Image.alpha_composite(base, warped_im)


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
    # Body is pinned. Only the wing is puppet-warped around the shoulder.
    limb, pivot = ctx["limb"]
    angle = PIN_ANGLE["hi"] * math.sin(2 * math.pi * t)
    posed = im
    if limb is not None:
        posed = pin_warp_limb(
            im, limb, pivot, angle,
            weight=ctx.get("pin_weight"),
            base=ctx.get("pin_base"),
        )
    posed = apply_blink(posed, ctx["eyes"], blink_amount(t), ctx["color"])
    return posed


def anim_ok(im, t, ctx):
    # Body is pinned. The thumb/wing gets a small nodding warp, no whole-body bob.
    limb, pivot = ctx["limb"]
    posed = im
    if limb is not None:
        posed = pin_warp_limb(
            im, limb, pivot, PIN_ANGLE["ok"] * math.sin(2 * math.pi * t),
            weight=ctx.get("pin_weight"),
            base=ctx.get("pin_base"),
        )
    posed = apply_blink(posed, ctx["eyes"], blink_amount(t, at=0.4), ctx["color"])
    return posed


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
            limb, pivot = found
            ctx["pin_weight"], ctx["pin_tip"] = pin_weight_map(limb, pivot)
            ctx["pin_base"] = make_pin_base(im, limb, ctx["pin_weight"], pivot)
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



def frame_bbox(im: Image.Image, thresh: int = 10):
    a = alpha(im)
    return bbox_of(a > thresh)


def union_bbox(frames: list[Image.Image], thresh: int = 10):
    box = None
    for im in frames:
        bb = frame_bbox(im, thresh)
        if bb is None:
            continue
        if box is None:
            box = list(bb)
        else:
            box[0] = min(box[0], bb[0])
            box[1] = min(box[1], bb[1])
            box[2] = max(box[2], bb[2])
            box[3] = max(box[3], bb[3])
    return tuple(box) if box else None


def fit_frames(frames: list[Image.Image], margin: int = SAFE_MARGIN) -> list[Image.Image]:
    """One uniform scale+translate so every frame's opaque pixels stay inside `margin`."""
    box = union_bbox(frames)
    if box is None:
        return frames
    l, t, r, b = box
    avail = SIZE - 2 * margin
    bw, bh = r - l + 1, b - t + 1
    scale = min(1.0, avail / bw, avail / bh)
    # Target: centered in the safe square.
    new_w, new_h = bw * scale, bh * scale
    new_l = margin + (avail - new_w) / 2
    new_t = margin + (avail - new_h) / 2
    already_safe = (scale >= 0.999 and l >= margin and t >= margin
                    and r <= SIZE - 1 - margin and b <= SIZE - 1 - margin)
    if already_safe:
        return frames
    ox = new_l - l * scale
    oy = new_t - t * scale
    # output (x,y) <- input ((x-ox)/scale, (y-oy)/scale)
    affine = (1 / scale, 0, -ox / scale, 0, 1 / scale, -oy / scale)
    fitted = []
    for im in frames:
        out = im.transform((SIZE, SIZE), Image.Transform.AFFINE, affine,
                           resample=Image.Resampling.BICUBIC)
        # BICUBIC can leave a faint fringe; zero almost-clear pixels.
        a = arr(out)
        a[a[:, :, 3] < 8] = 0
        fitted.append(to_im(a))
    return fitted


def border_hits(im: Image.Image, margin: int = BORDER_CHECK, thresh: int = 10) -> dict:
    a = alpha(im)
    border = np.zeros(a.shape, dtype=bool)
    border[:margin, :] = True
    border[-margin:, :] = True
    border[:, :margin] = True
    border[:, -margin:] = True
    hit = (a > thresh) & border
    edges = []
    if hit[:margin, :].any():
        edges.append("top")
    if hit[-margin:, :].any():
        edges.append("bottom")
    if hit[:, :margin].any():
        edges.append("left")
    if hit[:, -margin:].any():
        edges.append("right")
    return {"count": int(hit.sum()), "edges": edges, "bbox": frame_bbox(im, thresh)}


def assert_safe_frames(frames: list[Image.Image], name: str, margin: int = BORDER_CHECK) -> None:
    bad = []
    for i, im in enumerate(frames):
        info = border_hits(im, margin)
        if info["count"]:
            bad.append((i, info))
    if bad:
        raise RuntimeError(
            f"{name}: {len(bad)}/{len(frames)} frames have opaque pixels in the outer {margin}px "
            f"(e.g. frame {bad[0][0]} hits={bad[0][1]['count']} edges={bad[0][1]['edges']})"
        )
    print(f"    border check ok: {len(frames)} frames, no pixels in outer {margin}px")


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
    if name in PIN_ANGLE:
        # Scale the still character once (no per-frame zoom or shift).
        before = bbox_of(alpha(im) > 10)
        im = settle_for_swing(im, name, PIN_ANGLE[name], PLACE_MARGIN)
        after = bbox_of(alpha(im) > 10)
        print(f"    still place: {before} -> {after}")
    ctx = prepare_ctx(name, im)
    fn = ANIMS[name]
    frame_dir = FRAME_ROOT / name
    if frame_dir.exists():
        for p in frame_dir.glob("*.png"):
            p.unlink()
    frame_dir.mkdir(parents=True, exist_ok=True)
    print(f"  {name}: eyes={len(ctx['eyes'])} limb={ctx['limb'][0] is not None if isinstance(ctx['limb'], tuple) else False}")
    # Seamless loop: t=0 and t=1 must be the same pose (angle 0, no blink).
    a0, a1 = arr(fn(im, 0.0, ctx)), arr(fn(im, 1.0, ctx))
    if not np.array_equal(a0, a1):
        diff = int(np.abs(a0.astype(np.int16) - a1.astype(np.int16)).max())
        raise RuntimeError(f"{name}: t=0 and t=1 frames differ (max channel delta {diff})")
    frames = []
    for i in range(NFRAMES):
        t = i / NFRAMES
        frame = fn(im, t, ctx)
        if frame.size != (SIZE, SIZE):
            canvas = Image.new("RGBA", (SIZE, SIZE), (0, 0, 0, 0))
            canvas.paste(frame, (0, 0), frame)
            frame = canvas
        frames.append(frame)
    box = union_bbox(frames)
    print(f"    union bbox: {box}")
    # Safety only: for pinned moments the still place should already be inside.
    if name not in PIN_ANGLE:
        print(f"    union bbox before fit: {box}")
        frames = fit_frames(frames, SAFE_MARGIN)
        print(f"    union bbox after fit:  {union_bbox(frames)}")
    elif box is not None:
        l, t_, r, b = box
        mins = (l, t_, SIZE - 1 - r, SIZE - 1 - b)
        print(f"    min margins LTRB: {mins}")
    assert_safe_frames(frames, name, BORDER_CHECK)
    for i, frame in enumerate(frames):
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


def main(moments: list[str] | None = None) -> None:
    import sys
    moments = moments or (sys.argv[1:] if sys.argv[1:] else MOMENTS)
    for name in moments:
        if name not in ANIMS:
            raise SystemExit(f"unknown moment {name!r}; choose from {MOMENTS}")
    FRAME_ROOT.mkdir(parents=True, exist_ok=True)
    for name in moments:
        render_moment(name)
    if moments == MOMENTS:
        contact_preview(MOMENTS)
    print("done")


if __name__ == "__main__":
    main()
