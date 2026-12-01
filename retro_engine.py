#!/usr/bin/env python3
"""Millidot - a real-time procedural retro dot-matrix animation engine.

Everything is computed on a tiny float32 RGB grid with vectorised NumPy, then
dithered, palette-quantised, blown up to native resolution through a
precomputed dot-matrix mask, and finished with bloom + haze.

    uv run retro_engine.py                       # lakeside, 4K, live preview
    uv run retro_engine.py --image photo.jpg     # custom image mode
    uv run retro_engine.py --export out.mp4      # native-res frames -> ffmpeg
"""
from __future__ import annotations

import argparse
import keyword
import math
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
import pygame  # noqa: E402

np.seterr(over="ignore")

# ==== Constants & layout ====================================================
FPS = 30
LOOP_DURATION = 20.0  # seconds; every periodic effect repeats exactly once per loop
DESIGN_AX = 0.865  # width/height of the lakeside design window
TAU = math.tau
SEASONS = ("summer", "autumn", "winter", "spring")
RES_SHORT_SIDE = {"4k": 2160, "2k": 1440, "1080p": 1080}
RES_BADGE = {"4k": "4K", "2k": "2K", "1080p": "1080p"}
SCENE_FRACTION = 0.65
BASE_CELL_4K = 18
SNOW_WHITE = np.array((0.94, 0.97, 1.0), np.float32)


@dataclass(frozen=True)
class Layout:
    width: int
    height: int
    scale: float
    cell: int
    scene_h: int
    gw: int
    gh: int

    @property
    def ax(self) -> float:
        return self.gw / self.gh

    @staticmethod
    def build(res: str, aspect: str, dot_size: int | None = None, panel: bool = True) -> "Layout":
        short = RES_SHORT_SIDE[res]
        long_ = short * 16 // 9
        w, h = (short, long_) if aspect == "9:16" else (long_, short)
        scale = short / 2160.0
        cell = max(2, round((dot_size or (BASE_CELL_4K if aspect == "9:16" else 12)) * scale))
        scene_h = round(h * SCENE_FRACTION) if panel else h
        return Layout(w, h, scale, cell, scene_h, math.ceil(w / cell), math.ceil(scene_h / cell))


# ==== Procedural math primitives ============================================
def smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def lerp(a, b, t):
    return a + (b - a) * t


def hash01(ix, iy, seed=0):
    ix = np.asarray(ix).astype(np.int64).astype(np.uint32)
    iy = np.asarray(iy).astype(np.int64).astype(np.uint32)
    h = ix * np.uint32(374761393) + iy * np.uint32(668265263)
    h = h + np.uint32((seed * 1274126177 + 12345) & 0xFFFFFFFF)
    h = (h ^ (h >> np.uint32(13))) * np.uint32(1274126177)
    h = h ^ (h >> np.uint32(16))
    return h.astype(np.float32) * np.float32(1.0 / 4294967295.0)


def cell_noise(x, y, seed=0):
    return hash01(np.floor(x), np.floor(y), seed)


def value_noise(x, y, seed=0, period=None):
    """Bilinear value noise; `period` makes it tile in x (for seamless drift)."""
    x = np.asarray(x, np.float32)
    y = np.asarray(y, np.float32)
    x0, y0 = np.floor(x), np.floor(y)
    u, v = x - x0, y - y0
    u, v = u * u * (3 - 2 * u), v * v * (3 - 2 * v)
    ix, iy = x0.astype(np.int64), y0.astype(np.int64)
    ix1 = ix + 1
    if period:
        ix, ix1 = ix % period, ix1 % period
    a, b = hash01(ix, iy, seed), hash01(ix1, iy, seed)
    c, d = hash01(ix, iy + 1, seed), hash01(ix1, iy + 1, seed)
    top = a + (b - a) * u
    return top + ((c + (d - c) * u) - top) * v


def fbm(x, y, octaves=3, seed=0, period=None):
    total, amp, norm = 0.0, 0.5, 0.0
    for o in range(octaves):
        f = 2**o
        total = total + amp * value_noise(x * f, y * f, seed + 17 * o, period * f if period else None)
        norm += amp
        amp *= 0.5
    return total / norm


def worley(x, y, seed=0):
    """Cellular noise. Returns nearest-feature distance, the vector to it, and a per-cell id."""
    x, y = np.asarray(x, np.float32), np.asarray(y, np.float32)
    ix, iy = np.floor(x).astype(np.int64), np.floor(y).astype(np.int64)
    fx, fy = x - ix, y - iy
    best = np.full(x.shape, 9.0, np.float32)
    vx, vy = np.zeros_like(best), np.zeros_like(best)
    cid = np.zeros_like(best)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            cx, cy = ix + dx, iy + dy
            px = dx + 0.15 + 0.7 * hash01(cx, cy, seed) - fx
            py = dy + 0.15 + 0.7 * hash01(cx, cy, seed + 7) - fy
            d = np.hypot(px, py)
            nb = d < best
            best = np.where(nb, d, best)
            vx, vy = np.where(nb, px, vx), np.where(nb, py, vy)
            cid = np.where(nb, hash01(cx, cy, seed + 13), cid)
    return best, vx, vy, cid


def bezier(p0, p1, p2, p3, n=48):
    t = np.linspace(0, 1, n, dtype=np.float32)[:, None]
    p0, p1, p2, p3 = (np.asarray(p, np.float32) for p in (p0, p1, p2, p3))
    return (1 - t) ** 3 * p0 + 3 * (1 - t) ** 2 * t * p1 + 3 * (1 - t) * t * t * p2 + t**3 * p3


def loop_phase(t):
    """Normalised position in the seamless loop, 0..1."""
    return (t % LOOP_DURATION) / LOOP_DURATION


def ramp3(dark, mid, light, lum):
    a = np.clip(lum * 2.0, 0, 1)[..., None]
    b = np.clip(lum * 2.0 - 1.0, 0, 1)[..., None]
    return dark + (mid - dark) * a + (light - mid) * b


def stroke(X, Y, pts, w0, w1, min_w):
    """Thick polyline mask via nearest-sample distance. Returns (mask, side)."""
    wd = np.maximum(np.linspace(w0, w1, len(pts), dtype=np.float32), min_w)[:, None, None]
    dx = X[None] - pts[:, 0, None, None]
    d2 = (dx * dx + (Y[None] - pts[:, 1, None, None]) ** 2) / (wd * wd)
    k = d2.argmin(0)
    return d2.min(0) <= 1.0, (X - pts[k, 0]) / wd[:, 0, 0][k]


def seg_dist(X, Y, a, b):
    abx, aby = b[0] - a[0], b[1] - a[1]
    t = np.clip(((X - a[0]) * abx + (Y - a[1]) * aby) / (abx * abx + aby * aby + 1e-9), 0, 1)
    return np.hypot(X - (a[0] + t * abx), Y - (a[1] + t * aby))


def box_blur(a, r, passes=1):
    for _ in range(passes):
        for axis in (0, 1):
            a = np.moveaxis(a, axis, 0)
            p = np.concatenate([np.repeat(a[:1], r, 0), a, np.repeat(a[-1:], r, 0)], 0)
            c = np.cumsum(p, 0, dtype=np.float32)
            c = np.concatenate([np.zeros_like(c[:1]), c], 0)
            n = 2 * r + 1
            a = np.moveaxis((c[n:] - c[:-n]) / n, 0, axis)
    return a


def put(buf, x, y, color, alpha=1.0, add=False, unit=None, yoff=0.0):
    """Scatter points (height-unit coords) into the float grid. No Python loops."""
    gh, gw = buf.shape[:2]
    unit = unit or gh
    c = np.rint(np.asarray(x) * unit + gw / 2 - 0.5).astype(np.int64)
    r = np.rint((np.asarray(y) + yoff) * unit - 0.5).astype(np.int64)
    ok = (c >= 0) & (c < gw) & (r >= 0) & (r < gh)
    if not ok.any():
        return
    col = np.asarray(color, np.float32)
    if col.ndim == 2:
        col = col[ok]
    a = np.asarray(alpha, np.float32)
    if a.ndim >= 1:
        a = np.broadcast_to(a, ok.shape)[ok][:, None]
    r, c = r[ok], c[ok]
    if add:
        buf[r, c] += col * a
    else:
        buf[r, c] = buf[r, c] * (1 - a) + col * a


def rings(buf, cx, cy, radius, inten, color=(0.85, 0.93, 1.0), squash=0.38, k=48, **view):
    """Elliptical ripple rings (perspective-squashed circles), additive."""
    ang = np.linspace(0, TAU, k, endpoint=False)[None, :]
    cx, cy, radius, inten = (np.atleast_1d(np.asarray(v, np.float32))[:, None] for v in (cx, cy, radius, inten))
    x = cx + radius * np.cos(ang)
    y = cy + radius * np.sin(ang) * squash
    put(buf, x.ravel(), y.ravel(), color, (np.broadcast_to(inten, x.shape) * 0.8).ravel(), add=True, **view)


# ==== Seasonal & weather state machine ======================================
def _tab(*rows):
    return np.array(rows, np.float32)


#            summer             autumn             winter             spring
PALETTES = {
    "sky_top": _tab((.62, .84, .84), (.80, .86, .78), (.52, .60, .72), (.74, .90, .88)),
    "back_lo": _tab((.05, .15, .15), (.20, .20, .12), (.16, .22, .34), (.12, .30, .24)),
    "back_hi": _tab((.38, .54, .50), (.62, .60, .44), (.46, .54, .66), (.54, .72, .62)),
    "far": _tab((.06, .20, .20), (.20, .22, .12), (.14, .20, .32), (.10, .28, .22)),
    "leaf_dark": _tab((.02, .09, .03), (.18, .03, .02), (.16, .11, .08), (.05, .19, .07)),
    "leaf_mid": _tab((.16, .34, .06), (.64, .19, .03), (.38, .28, .19), (.30, .52, .14)),
    "leaf_light": _tab((.55, .70, .14), (.98, .62, .10), (.78, .78, .78), (.74, .84, .36)),
    "leaf_hi": _tab((.86, .96, .60), (1.0, .76, .32), (.96, .98, 1.0), (1.0, .86, .90)),
    "grass_dark": _tab((.03, .13, .05), (.24, .15, .03), (.30, .24, .09), (.06, .22, .07)),
    "grass_mid": _tab((.27, .48, .08), (.62, .46, .07), (.68, .54, .16), (.40, .66, .16)),
    "grass_light": _tab((.68, .84, .20), (.90, .72, .16), (.90, .78, .34), (.80, .92, .36)),
    "water_far": _tab((.02, .18, .24), (.06, .20, .24), (.06, .11, .20), (.04, .24, .30)),
    "water_near": _tab((.18, .58, .60), (.30, .58, .56), (.17, .28, .40), (.28, .66, .66)),
    "bark": _tab((.27, .15, .09), (.25, .13, .08), (.19, .12, .10), (.28, .17, .10)),
    "sun": _tab((1.0, .92, .65), (1.0, .72, .40), (1.0, .95, .90), (1.0, .93, .80)),
}
CLOUDINESS = np.array((0.20, 0.50, 0.80, 0.45), np.float32)
SEASON_TINT = {
    "summer": (255, 214, 102), "autumn": (255, 150, 70),
    "winter": (170, 210, 255), "spring": (160, 235, 150),
}


@dataclass
class SceneState:
    t: float
    w: np.ndarray
    label: str
    locked: bool
    leafage: float
    snowfall: float
    snow_cover: float
    leaf_litter: float
    rain: float
    wind: float
    sun: float

    def pick(self, key):
        return (self.w @ PALETTES[key]).astype(np.float32)


def season_state(t: float, weather: str = "auto") -> SceneState:
    ph = loop_phase(t)
    w = np.zeros(4, np.float32)
    rain_mode = weather == "rain"
    u = ph * 4.0
    if weather == "natural":
        pass
    elif weather in SEASONS:
        w[SEASONS.index(weather)] = 1.0
    elif rain_mode:
        w[0] = 1.0
    else:
        i, f = int(u) % 4, u - int(u)
        b = float(smoothstep(0.72, 1.0, f))
        w[i], w[(i + 1) % 4] = 1.0 - b, b

    if rain_mode:
        rain = 0.85 + 0.15 * math.sin(TAU * 3 * ph)
    elif weather == "auto":
        sp = min(max(u - 3.0, 0.0), 1.0)
        rain = 0.8 * float(w[3] * smoothstep(0.15, 0.4, sp) * (1 - smoothstep(0.6, 0.85, sp)))
    else:
        rain = 0.0
    wind = 0.40 + 0.14 * math.sin(TAU * 2 * ph + 0.6) + 0.09 * math.sin(TAU * 5 * ph + 1.9)
    wind += 0.05 * math.sin(TAU * 13 * ph) + 0.12 * rain
    order = np.argsort(-w)
    if weather == "natural":
        label = "natural"
    elif rain_mode:
        label = "rain"
    elif w[order[0]] > 0.9:
        label = SEASONS[order[0]]
    else:
        label = f"{SEASONS[order[0]]}>{SEASONS[order[1]]}"
    return SceneState(
        t=t, w=w, label=label, locked=weather != "auto",
        leafage=float(w @ np.array((1.0, 0.55, 0.02, 0.60), np.float32)),
        snowfall=float(w[2]) * (0.80 + 0.20 * math.sin(TAU * 2 * ph)),
        snow_cover=float(w[2]),
        leaf_litter=float(w[1]),
        rain=rain,
        wind=float(np.clip(wind, 0.05, 1.0)),
        sun=(1 - rain) * float(0.95 * w[0] + 0.25 * w[1] + 0.30 * w[3]),
    )


# ==== The "beautify" look: one reusable grade for any frame =================
TEAL_SHADOW = np.array((-0.030, 0.042, 0.050), np.float32)
WARM_LIGHT = np.array((0.085, 0.050, -0.050), np.float32)
RAY_COLOR = np.array((1.0, 0.96, 0.78), np.float32)
LUMA = np.array((0.299, 0.587, 0.114), np.float32)


@dataclass
class Look:
    """Knobs of the look. amount=0 is a plain pixelise, 1 is the full treatment."""

    amount: float = 1.0
    light: tuple | None = None  # (u, v) of the light source for god-rays; None = auto-detect
    focus: float = 0.5  # v of the sharp band; the rest falls off into soft bokeh
    glitter: float = 1.0
    dream: float = 1.0  # exposure lift, matte blacks, luminous haze, heavy glow, vivid mids


def clip_stats(bases) -> dict:
    """Measure the footage once so the dreamy grade is the same on every frame (no flicker)."""
    px = np.concatenate([b.reshape(-1, 3) for b in bases])
    lum = px @ LUMA
    p50, p98 = np.percentile(lum, (50, 98))
    gain = float(np.clip(0.80 / max(p98, 0.05), 0.9, 1.6))
    gamma = float(np.clip(np.log(0.30) / np.log(np.clip(p50 * gain, 0.02, 0.95)), 0.80, 1.0))
    lx = (np.clip(lum * gain, 0, 1.3)) ** gamma
    hl = px[lum >= np.percentile(lum, 97)].mean(0)
    mid = px.mean(0)
    matte = 0.7 * mid / max(float(mid.max()), 1e-3) + 0.3 * np.array((0.15, 0.55, 0.65), np.float32)
    need = float(np.clip((0.62 - p50) / 0.34, 0.0, 1.0))  # how dark/murky the clip is: 0 = already bright
    return dict(need=need, gain=gain, gamma=gamma, hi0=float(np.percentile(lx, 94)), hi1=float(np.percentile(lx, 99.7)) + 0.02,
                light=(hl / max(float(hl.max()), 1e-3)).astype(np.float32),
                matte=matte.astype(np.float32))


def find_light(bases) -> tuple[float, float]:
    """Centroid of the brightest region in the upper part of the frame."""
    lum = np.mean([b @ LUMA for b in bases], axis=0)
    gh, gw = lum.shape
    top = lum[: int(gh * 0.6)]
    thr = np.percentile(top, 97)
    ys, xs = np.nonzero(top >= thr)
    if len(xs) == 0:
        return 0.5, 0.10
    return float(xs.mean() + 0.5) / gw, max(0.0, float(ys.mean() + 0.5) / gh - 0.05)


class Beautifier:
    """Depth of field -> soft-focus glow -> filmic tone -> teal/gold split-tone ->
    god-rays from the brightest region -> specular glitter -> vignette.

    Works on the logical float grid, so it is cheap and loops exactly: every
    animated term uses an integer number of cycles per loop."""

    K = 14
    ray_gain = 1.0  # scenes may modulate this per frame (e.g. fewer shafts in winter)

    def __init__(self, gw: int, gh: int, look: Look, light: tuple[float, float], stats: dict | None = None):
        self.look, self.gw, self.gh = look, gw, gh
        st = stats or dict(need=1.0, gain=1.0, gamma=1.0, hi0=0.55, hi1=0.95, light=RAY_COLOR, matte=np.zeros(3, np.float32))
        self.stats = st
        u, v = (np.arange(gw) + 0.5) / gw, (np.arange(gh) + 0.5) / gh
        U, V = np.meshgrid(u, v)
        ax = gw / gh
        r = np.hypot((U - 0.5) / 0.64, (V - 0.5) / 0.78)
        self.vig = (1.0 - 0.34 * smoothstep(0.60, 1.15, r)).astype(np.float32)
        self.dof = np.clip(0.50 * smoothstep(0.22, 0.70, np.abs(V - look.focus))
                           + 0.15 * smoothstep(0.35, 0.55, np.abs(U - 0.5) * min(1.0, 1.0 / ax)), 0, 1).astype(np.float32)
        lx, ly = light[0] * gw, light[1] * gh
        cc, rr = np.meshgrid(np.arange(gw, dtype=np.float32), np.arange(gh, dtype=np.float32))
        t = (np.arange(self.K) + 1) / self.K * 0.85
        ci = np.clip(np.rint(cc[None] + (lx - cc[None]) * t[:, None, None]), 0, gw - 1).astype(np.intp)
        ri = np.clip(np.rint(rr[None] + (ly - rr[None]) * t[:, None, None]), 0, gh - 1).astype(np.intp)
        self.ray_idx = (ri * gw + ci).reshape(self.K, -1)
        w = 0.93 ** np.arange(self.K)
        self.ray_w = (w / w.sum()).astype(np.float32)[:, None]
        self.ray_ang = np.arctan2(V - light[1], (U - light[0]) * ax).astype(np.float32)
        self.ray_below = smoothstep(-0.02, 0.10, V - light[1]).astype(np.float32)
        self.gh_hash = cell_noise(np.arange(gw)[None, :], np.arange(gh)[:, None], 83)
        self.gh_freq = np.floor(cell_noise(np.arange(gw)[None, :], np.arange(gh)[:, None], 89) * 4) + 2

    def apply(self, img: np.ndarray, ph: float = 0.0) -> np.ndarray:
        a, d = self.look.amount, self.look.dream * self.look.amount
        if a <= 0:
            return img
        st = self.stats
        d = d * (0.25 + 0.75 * st["need"])  # bright footage is already luminous: dial the haze back
        if d > 0:
            img = np.clip(img * lerp(1.0, st["gain"], d), 0.0, 1.3) ** lerp(1.0, st["gamma"], d)
            img = img * lerp(1.0, 0.80, (1 - st["need"]) * d)  # leave headroom so whites keep their detail
        img = np.clip(img, 0.0, 1.3)
        m = (self.dof * a)[..., None]
        b1, b2 = box_blur(img, 1, 1), box_blur(img, 3, 2)
        img = img + (b1 - img) * np.clip(2 * m, 0, 1) + (b2 - b1) * np.clip(2 * m - 1, 0, 1)
        img = lerp(img, box_blur(img, 2, 2) * 1.04 + 0.015, 0.12 * a + 0.16 * d)
        if d > 0:  # Orton: screen a heavily blurred copy over the sharp one
            veil = box_blur(img, 3, 3)
            img = 1.0 - (1.0 - np.clip(img, 0, 1)) * (1.0 - 0.28 * d * np.clip(veil, 0, 1))
        img = img + (0.24 * a * (0.3 + 0.7 * st["need"]) + 0.12 * d) * box_blur(np.clip(img - 0.62, 0, None), 4, 2)
        x = np.clip(img, 0, 1) ** 1.02
        x = lerp(x, x * x * (3 - 2 * x), 0.38 * a * (1 - 0.65 * d))
        L = (x @ LUMA)[..., None]
        x = x + a * ((1 - L) ** 2 * TEAL_SHADOW * (1 - 0.7 * d) + L * L * WARM_LIGHT)
        if d > 0:
            x = x + (st["matte"] - x) * (0.10 * d * (1 - L) ** 2)  # matte, tinted blacks
            L = (x @ LUMA)[..., None]
            x = L + (x - L) * (1.0 + 0.06 * d)  # vivid mid-tones
        bright = smoothstep(st["hi0"], st["hi1"], L[..., 0]).ravel()
        rays = (bright[self.ray_idx] * self.ray_w).sum(0).reshape(self.gh, self.gw)
        wave = 0.5 + 0.5 * np.sin(self.ray_ang * 16 + TAU * ph + 0.9 * np.sin(self.ray_ang * 5 - TAU * 2 * ph))
        ray_col = lerp(RAY_COLOR, st["light"], 0.6 * d)
        x = x + (rays * (0.20 + 0.80 * wave**1.8) * self.ray_below * (0.85 - 0.35 * d) * a * self.ray_gain * (0.12 + 0.88 * st["need"]))[..., None] * ray_col
        Ls = L[..., 0]
        spec = ((Ls - box_blur(Ls, 2)) > 0.045) & (Ls > 0.5) & (self.gh_hash > 0.35)
        blink = np.clip(np.sin(TAU * self.gh_freq * ph + self.gh_hash * TAU * 9) * 1.6 + 0.3, 0, 1)
        x = x + (spec * blink * 0.7 * self.look.glitter * a * (0.30 + 0.70 * st["need"]))[..., None]
        vig = lerp(1.0, self.vig, a * (1 - 0.45 * d))[..., None]
        return lerp(st["matte"] * 0.55, x, vig) if d > 0 else x * vig


# ==== Particles (shared by both scene modes) ================================
class Particles:
    def __init__(self, gw, gh, lake=None, seed=3, view=None):
        rng = np.random.default_rng(seed)
        self.ax, self.px = gw / gh, 1.0 / gh
        self.lake, self.view = lake, view or {}
        unit = self.view.get("unit", gh)
        self.dax, self.dpx = gw / unit, 1.0 / unit
        self.snow_layers = []
        for n, cy, cx, size, bright in ((110, 5, 0, 1, 0.55), (70, 9, 1, 1, 0.80), (36, 15, -1, 2, 1.0)):
            self.snow_layers.append(dict(
                u0=rng.random(n), v0=rng.random(n), ph=rng.uniform(0, TAU, n),
                sw=rng.integers(2, 6, n), gate=rng.random(n), cy=cy, cx=cx, size=size, b=bright))
        n = 190
        self.rain_p = dict(u0=rng.random(n), v0=rng.random(n), cyc=rng.integers(34, 46, n), gate=rng.random(n))
        n = 18
        lo, hi = lake if lake else (0.0, 1.0)
        self.leaf_p = dict(
            x0=rng.uniform(-0.5, 0.5, n) * self.dax, ys=rng.uniform(0.12, 0.30, n) if lake else np.full(n, -0.02),
            yl=rng.uniform(lo, hi, n) if lake else np.full(n, 1.02), k=rng.integers(2, 4, n),
            p0=rng.random(n), gate=rng.random(n), col=rng.integers(0, 3, n), sw=rng.integers(4, 8, n),
            ph=rng.uniform(0, TAU, n))
        n = 40
        self.fly_p = dict(
            x=rng.uniform(-0.5, 0.5, n) * self.ax, y=rng.uniform(0.25, 0.95, n), c1=rng.integers(2, 6, n),
            c2=rng.integers(3, 8, n), c3=rng.integers(3, 9, n), ph=rng.uniform(0, TAU, (3, n)),
            gate=rng.random(n))
        n = 30
        self.ripple_p = dict(
            x=rng.uniform(-0.45, 0.45, n) * self.dax, y=rng.uniform(*(lake or (0.5, 0.9)), n),
            p=rng.random(n), gate=rng.random(n))

    def snow(self, buf, st):
        ph, px = loop_phase(st.t), self.px
        for L in self.snow_layers:
            alive = L["gate"] < st.snowfall
            if not alive.any():
                continue
            sway = (0.008 + 0.03 * st.wind) * np.sin(TAU * L["sw"] * ph + L["ph"])
            x = ((L["u0"] + L["cx"] * ph) % 1.0 - 0.5) * self.ax + sway
            y = (L["v0"] + L["cy"] * ph) % 1.0
            x, y = x[alive], y[alive]
            for dx in range(L["size"]):
                for dy in range(L["size"]):
                    put(buf, x + dx * px, y + dy * px, SNOW_WHITE, L["b"])

    def rain(self, buf, st):
        P, px = self.rain_p, self.px
        alive = P["gate"] < st.rain
        if not alive.any():
            return
        ph = loop_phase(st.t)
        v = (P["v0"] + P["cyc"] * ph) % 1.0
        slant = (0.35 + 0.9 * st.wind) * px
        x = ((P["u0"] + 0.25 * v) % 1.0 - 0.5) * self.ax
        for k in range(5):
            put(buf, (x - k * slant)[alive], (v - k * px)[alive], (0.72, 0.84, 1.0), 0.55 * (1 - k / 5))

    def leaves(self, buf, st, palette):
        P, px, ph = self.leaf_p, self.dpx, loop_phase(st.t)
        alive = P["gate"] < st.leaf_litter * 0.95
        if not alive.any():
            return
        f = (P["p0"] + P["k"] * ph) % 1.0
        fall = 0.82 if self.lake else 1.0
        u = np.clip(f / fall, 0, 1)
        y = P["ys"] + (P["yl"] - P["ys"]) * u
        x = P["x0"] + 0.05 * np.sin(TAU * P["sw"] * ph + P["ph"]) + (0.04 + 0.12 * st.wind) * u
        resting = f >= fall
        flip = np.sin(TAU * 7 * ph + P["ph"]) > 0
        col = palette[P["col"]]
        fade = np.where(resting, 1 - smoothstep(0.85, 1.0, (f - fall) / (1 - fall + 1e-6)), 1.0)
        a = (alive * fade).astype(np.float32)
        put(buf, x, y, col, a, **self.view)
        put(buf, x + np.where(flip, px, 0), y + np.where(flip, 0, px), col, a, **self.view)
        if self.lake:
            m = alive & resting
            if m.any():
                age = (f[m] - fall) / (1 - fall)
                rings(buf, x[m], y[m], 0.004 + age * 0.055, (1 - age) * 0.7, **self.view)
                rings(buf, x[m], y[m], 0.002 + age * 0.030, (1 - age) * 0.5, **self.view)

    def lake_rain_ripples(self, buf, st):
        P = self.ripple_p
        m = P["gate"] < st.rain
        if not m.any():
            return
        f = (P["p"] + 8 * loop_phase(st.t)) % 1.0
        rings(buf, P["x"][m], P["y"][m], 0.006 + 0.035 * f[m], (1 - f[m]) * 0.9, k=24, **self.view)

    def fireflies(self, buf, st):
        P, ph = self.fly_p, loop_phase(st.t)
        warm = st.w[0] + st.w[3]
        vis = float(warm * (1 - st.rain))
        alive = P["gate"] < vis
        if not alive.any():
            return
        x = P["x"] + 0.035 * np.sin(TAU * P["c1"] * ph + P["ph"][0]) + 0.02 * st.wind * np.sin(TAU * 2 * ph)
        y = P["y"] + 0.03 * np.sin(TAU * P["c2"] * ph + P["ph"][1])
        tw = (0.5 + 0.5 * np.sin(TAU * P["c3"] * ph + P["ph"][2])) ** 2
        firefly = np.array((0.80, 1.0, 0.40), np.float32)
        pollen = np.array((0.98, 0.93, 0.62), np.float32)
        col = lerp(pollen, firefly, float(st.w[0] / max(warm, 1e-4)))
        put(buf, x[alive], y[alive], col, (0.25 + 0.75 * tw)[alive], add=True)
        put(buf, x[alive] + self.px, y[alive], col, (0.3 * tw)[alive], add=True)


AUTUMN_LEAVES = np.array(((0.90, 0.35, 0.10), (0.95, 0.65, 0.15), (0.65, 0.20, 0.08)), np.float32)


# ==== Scene A: procedural lakeside willow ===================================
def ramp4(d, m, l, h, x):
    a = np.clip(x / 0.40, 0, 1)[..., None]
    b = np.clip((x - 0.40) / 0.32, 0, 1)[..., None]
    c = np.clip((x - 0.72) / 0.28, 0, 1)[..., None]
    return d + (m - d) * a + (l - m) * b + (h - l) * c


class LakesideScene:
    """Under-the-willow view: trunk and arching boughs frame a misty lake."""

    name = "lakeside"
    FAR, BANK, SEAT_V = 0.50, 0.745, 0.70
    FISH = ((0.12, 0.30, 0.60), (0.38, 0.62, 0.56), (0.62, 0.20, 0.66), (0.80, 0.55, 0.64))  # loop fractions

    def __init__(self, lay: Layout, look: Look | None = None, seed=7):
        self.gw, self.gh = lay.gw, lay.gh
        gw, gh = self.gw, self.gh
        # The composition lives in a 0.865-wide, 1.0-tall design window. Taller frames
        # extend the canopy upward and the meadow downward instead of squeezing it.
        self.unit = min(gh, gw / DESIGN_AX)
        self.ax = ax = gw / self.unit
        self.y0 = 0.40 * (gh / self.unit - 1.0)
        self.view = dict(unit=self.unit, yoff=self.y0)
        self.cols = np.arange(gw, dtype=np.float32)
        self.rows = np.arange(gh, dtype=np.float32)
        xs, ys = (self.cols + 0.5) / self.unit - ax / 2, (self.rows + 0.5) / self.unit - self.y0
        self.X = np.tile(xs[None, :], (gh, 1)).astype(np.float32)
        self.Y = np.tile(ys[:, None], (1, gw)).astype(np.float32)
        self.U = (self.X / ax + 0.5).astype(np.float32)
        self.px, self.D = 1.0 / self.unit, max(1.0, ax)
        self.far_r = self.row(self.FAR)
        self.wr1 = self.row(self.BANK + 0.03) + 1
        self.mr0 = self.row(self.BANK - 0.03)
        self.parts = Particles(gw, gh, lake=(0.54, 0.70), seed=seed, view=self.view)
        self.events: list[str] = []
        self.telemetry = ""
        self.theta, self.sparkles = 0.0, 0
        rng = np.random.default_rng(seed)
        u1 = (self.cols + 0.5) / gw
        self.bank_col = (self.BANK + 0.012 * np.sin(u1 * 7 + 1) + 0.008 * np.sin(u1 * 17 + 2)).astype(np.float32)
        cc, rr = self.cols[None, :], self.rows[:, None]
        self.sparkle_h = cell_noise(cc, rr, 23)
        self.sparkle_f = np.floor(cell_noise(cc, rr, 29) * 4) + 2
        self.glint_u = 0.36
        self._build_backdrop()
        self._build_trunk()
        self._build_boughs(rng)
        self._build_canopy()
        self._build_fronds(rng)
        self._build_meadow()
        self._build_swing()
        look = look or Look()
        to_frame = lambda v: (v + self.y0) * self.unit / gh  # design v -> frame fraction
        light = look.light or (0.50, to_frame(0.12))
        focus = to_frame(look.focus if look.focus != 0.5 else 0.42)
        self.beauty = Beautifier(gw, gh, Look(look.amount, light, focus, 0.5 * look.glitter, look.dream), light)
        self.src_xy = ((0.50 - 0.5) * ax, 0.08)
        dx, dy = self.X - self.src_xy[0], self.Y - self.src_xy[1]
        self.ray_ang = np.arctan2(dx, dy).astype(np.float32)
        self.ray_dist = np.hypot(dx, dy).astype(np.float32)
        self.ray_below = smoothstep(0.0, 0.10, dy)

    # ---- static geometry ---------------------------------------------------
    def row(self, v):
        return int((v + self.y0) * self.unit)

    def _uv(self, pts):
        return np.stack(((pts[:, 0] - 0.5) * self.ax, pts[:, 1]), 1).astype(np.float32)

    def _build_backdrop(self):
        X, Y, fr = self.X, self.Y, self.far_r
        self.bn = fbm(X * 4 + 20, Y * 4, 3, 12)
        xs = self.X[0]
        h = 0.025 + 0.05 * value_noise(xs * 9 + 3, np.full_like(xs, 0.5), 13) + 0.02 * cell_noise(self.cols // 2, 0, 14)
        self.shore = Y[:fr] >= (self.FAR - h)[None, :]
        self.shore_top = self.shore & ~np.roll(self.shore, 1, 0)
        self.shore_tex = cell_noise(self.cols[None, :], self.rows[:fr, None], 41)

    def _build_trunk(self):
        X, Y, U, gh = self.X, self.Y, self.U, self.gh
        u_l = 0.865 + 0.02 * np.sin(Y * 5.0) - 0.07 * smoothstep(0.55, 0.80, Y)
        tw = U - u_l
        self.trunk = (tw > 0) & (Y < 0.80 + 0.07 * np.clip(tw, 0, 0.3))
        streak = fbm(X * 42, Y * 3.5, 3, 31)
        rim = np.exp(-np.clip(tw, 0, 1) / 0.022)
        self.trunk_mul = ((0.80 + 1.2 * rim) * (0.50 + 1.0 * streak)).astype(np.float32)

    def _build_boughs(self, rng):
        minw = 0.62 / self.unit
        n = int(90 * max(1.0, self.ax / DESIGN_AX) * 1.4)
        self.arches = [
            self._uv(bezier((.97, .05), (.75, -.03), (.35, .03), (-.05, .13), n)),
            self._uv(bezier((.90, .25), (.72, .17), (.40, .15), (-.05, .36), n)),
        ]
        self.boughs = list(self.arches)
        m = np.zeros(self.X.shape, bool)
        for pts, (w0, w1) in zip(self.arches, ((0.034, 0.008), (0.028, 0.006))):
            m |= stroke(self.X, self.Y, pts, w0, w1, minw)[0]
        for i in range(18):
            arch = self.arches[i % 2]
            base = arch[int(rng.uniform(0.12, 0.75) * len(arch))]
            end = base + np.array((rng.uniform(-0.20, 0.02), rng.uniform(0.07, 0.22)))
            ctl1 = base + (end - base) * 0.30 + np.array((0.0, -0.03))
            ctl2 = base + (end - base) * np.array((0.7, 0.5))
            pts = bezier(base, ctl1, ctl2, end, 40)
            self.boughs.append(pts)
            m |= stroke(self.X, self.Y, pts, 0.006, 0.0015, minw)[0]
        self.wood = m
        self.wood_top = m & ~np.roll(m, 1, 0)
        self.wood_mul = (0.65 + 0.7 * cell_noise(self.cols[None, :], self.rows[:, None], 3)).astype(np.float32)

    def edge_fn(self, u):
        u = np.asarray(u, np.float32)
        return 0.22 + 0.26 * (value_noise(u * 4.5, np.full_like(u, 0.3), 6) - 0.5) + 0.10 * (value_noise(u * 11, np.full_like(u, 0.7), 8) - 0.5) + 0.06 * (0.5 - u)

    def _clump_layer(self, size, seed):
        """Dome-shaped leaf clusters lit from the upper-left, dark crevices between them."""
        d, vx, vy, cid = worley(self.X / size, self.Y / size, seed)
        shade = np.clip(0.50 + 0.95 * (vx * 0.55 + vy * 0.80) / (d + 0.25), 0, 1)
        crev = smoothstep(0.42, 0.78, d)
        val = (0.26 + 0.62 * shade) * (1.0 - 0.80 * crev)
        return val.astype(np.float32), crev.astype(np.float32), cid, d

    def _build_canopy(self):
        X, Y, U = self.X, self.Y, self.U
        coarse, crev_c, id_c, d_c = self._clump_layer(0.085, 40)
        fine, _, id_f, _ = self._clump_layer(0.038, 50)
        self.can_lum = (0.60 * coarse + 0.40 * fine + 0.30 * (id_c - 0.5) + 0.10 * (id_f - 0.5)).astype(np.float32)
        self.can_n1 = fbm(X * 6 + 5, Y * 6, 3, 4)
        self.can_lum += 0.18 * (self.can_n1 - 0.5)
        field = (self.edge_fn(U) - Y) / 0.12 + 0.85 * (id_c - 0.5) + 0.60 * (0.62 - d_c) - 0.05
        self.can_field = field.astype(np.float32)
        self.leaf_tex = cell_noise(self.cols[None, :], self.rows[:, None], 70)
        self.leaf_tex2 = cell_noise(self.cols[None, :], self.rows[:, None], 71)
        self.can_gap = (crev_c > 0.97) & (Y > 0.02) & (Y < 0.22) & (id_c > 0.55)

    def _build_fronds(self, rng):
        N, S = 115, 72
        u, v = np.empty(N), np.empty(N)
        n_wood = int(N * 0.55)
        for i in range(n_wood):
            b = self.boughs[int(rng.integers(0, len(self.boughs)))]
            p = b[int(rng.integers(6, len(b)))]
            u[i], v[i] = p[0] / self.ax + 0.5, p[1] + 0.01
        uc = rng.beta(1.1, 1.6, N - n_wood) * 0.95
        u[n_wood:], v[n_wood:] = uc, self.edge_fn(uc) + rng.uniform(-0.02, 0.03, N - n_wood)
        ln = 0.10 + 0.32 * rng.beta(1.6, 1.7, N)
        swing_zone = (u > 0.40) & (u < 0.64)
        keep = ~(swing_zone & (rng.random(N) < 0.93)) & ~((u > 0.78) & (rng.random(N) < 0.8))
        ln = np.where(swing_zone, np.minimum(ln, 0.16), ln)
        ln = np.clip(np.minimum(ln, 0.60 - v), 0.05, None)
        self.fr_keep = keep[:, None]
        self.fr_ax = ((u - 0.5) * self.ax)[:, None]
        self.fr_ay, self.fr_len = v[:, None], ln[:, None]
        self.fr_ph = rng.uniform(0, TAU, (N, 1))
        self.fr_f = rng.integers(4, 9, (N, 1))
        self.fr_bow = rng.uniform(-0.012, 0.012, (N, 1))
        self.fr_s = np.linspace(0.03, 1.0, S)[None, :]
        self.fr_r = rng.random((N, S))
        self.fr_c = rng.random((N, S))
        self.fr_bead = (rng.random((N, S)) < 0.22)

    def _build_meadow(self):
        X, Y, U = self.X, self.Y, self.U
        self.gp = fbm(X * 5 + 3, Y * 7, 3, 15)
        sh = np.exp(-(((U - 0.46) / 0.36) ** 2 + ((Y - 0.92) / 0.13) ** 2))
        self.shadow = np.clip(sh * (0.85 + 0.6 * (fbm(X * 9, Y * 9, 2, 16) - 0.5)), 0, 1).astype(np.float32)
        self.sunp = smoothstep(0.55, 0.75, fbm(X * 4 + 9, Y * 6, 2, 17))
        self.dapple = smoothstep(0.50, 0.62, fbm(X * 7 + 30, Y * 9, 3, 19))
        self.cell_a = cell_noise(self.cols[None, :], self.rows[:, None], 11)

    def _build_swing(self):
        arch = self.arches[1]
        k = int(np.abs(arch[:, 0] - 0.02 * self.ax).argmin())
        self.pivot = (float(arch[k, 0]), float(arch[k, 1]))
        self.sw_len = self.SEAT_V - self.pivot[1]
        r0, r1 = max(0, self.row(0.08)), min(self.gh, self.row(0.80))
        c0 = max(0, int((self.pivot[0] - 0.30 + self.ax / 2) * self.unit))
        c1 = min(self.gw, int((self.pivot[0] + 0.30 + self.ax / 2) * self.unit))
        self.sw_sl = (slice(r0, r1), slice(c0, c1))
        self.sw_X, self.sw_Y = self.X[self.sw_sl], self.Y[self.sw_sl]

    # ---- layers ----------------------------------------------------------------
    def _backdrop(self, img, st, P, ph):
        fr, Y = self.far_r, self.Y[: self.far_r]
        t = np.clip(0.20 + 0.65 * smoothstep(0.08, 0.50, Y) + 0.55 * (self.bn[:fr] - 0.5), 0, 1)[..., None]
        bg = lerp(P["back_lo"], P["back_hi"], t)
        sky = lerp(P["sky_top"], P["back_hi"], 0.15)
        bg = lerp(sky, bg, smoothstep(0.02, 0.30, Y)[..., None])
        glow = np.exp(-(((self.X[:fr] - self.src_xy[0]) / 0.30) ** 2 + ((Y - 0.10) / 0.16) ** 2))
        bg = bg + (glow * 0.30 * (1 - 0.6 * st.rain))[..., None] * P["sun"]
        img[:fr] = bg
        far = lerp(P["far"], P["back_hi"], 0.18)
        view = img[:fr]
        view[self.shore] = far + (self.shore_tex[self.shore] - 0.5)[:, None] * 0.10
        if st.snow_cover > 0.05:
            tp = self.shore_top & (self.shore_tex > 1 - 0.7 * st.snow_cover)
            view[tp] = SNOW_WHITE

    def _tree(self, st, P, ph):
        gh, gw = self.gh, self.gw
        tree = np.zeros((gh, gw, 3), np.float32)
        ta = np.zeros((gh, gw), np.float32)
        sunf = 0.75 + 0.25 * (1 - st.rain)
        wm = self.wood
        tree[wm] = P["bark"] * 0.75 * (self.wood_mul[wm] * sunf)[:, None]
        ta[wm] = 1.0
        top = self.wood_top & (st.snow_cover > 0.05)
        if top.any():
            tree[top] = lerp(tree[top], SNOW_WHITE, min(1.0, st.snow_cover * 1.1))
        if st.leafage > 0.04:
            thr = (1 - st.leafage) * 0.95
            alive = (self.can_field > thr) & ~self.can_gap
            dn = fbm(14 * (self.X + ph), self.Y * 14 + 1.5 * math.sin(TAU * 3 * ph), 2, 6, 14)
            lum = self.can_lum + 0.14 * (dn - 0.5) + 0.06 * st.sun
            lum = np.clip(lum, 0, 1) * (0.62 + 0.38 * smoothstep(0.0, 0.45, self.can_field - thr))
            lum = np.clip(lum + 0.10 * (self.leaf_tex - 0.5), 0, 1)
            col = ramp4(P["leaf_dark"], P["leaf_mid"], P["leaf_light"], P["leaf_hi"], lum)
            bloom = self.leaf_tex2 > 1 - 0.12 * float(st.w[3])
            col[bloom] = P["leaf_hi"]
            tree[alive] = col[alive]
            ta[alive] = 1.0
        self._fronds(tree, ta, st, P, ph)
        tm = self.trunk
        tree[tm] = P["bark"] * (self.trunk_mul[tm] * sunf)[:, None]
        ta[tm] = 1.0
        return tree, ta

    def _fronds(self, tree, ta, st, P, ph):
        s = self.fr_s
        amp = (0.006 + 0.035 * st.wind) * s**1.4 * (0.6 + 0.8 * self.fr_len / 0.3)
        sway = amp * np.sin(TAU * self.fr_f * ph + self.fr_ph - 1.7 * s)
        gust = st.wind * 0.025 * s * s * np.sin(TAU * 2 * ph + self.fr_ax * 4.0)
        x = self.fr_ax + self.fr_bow * np.sin(math.pi * s) + sway + gust
        y = self.fr_ay + self.fr_len * s
        dens = 0.50 + 0.50 * st.leafage
        alive = self.fr_keep & (self.fr_r < dens * (1.15 - 0.20 * s))
        lum = 0.18 + 0.30 * self.fr_c + 0.55 * self.fr_bead + 0.25 * s * st.leafage
        lum = np.clip(lum + 0.10 * np.sin(TAU * 3 * ph + x * 25 + y * 20), 0, 1)
        col = ramp4(P["leaf_dark"], P["leaf_mid"], P["leaf_light"], P["leaf_hi"], lum)
        c = np.rint((x + self.ax / 2) * self.unit - 0.5).astype(np.int64)
        r = np.rint((y + self.y0) * self.unit - 0.5).astype(np.int64)
        ok = alive & (c >= 0) & (c < self.gw) & (r >= 0) & (r < self.gh)
        tree[r[ok], c[ok]] = col[ok]
        ta[r[ok], c[ok]] = 1.0

    def _water(self, img, st, P, ph):
        fr, wr, gw = self.far_r, self.wr1, self.gw
        rr = np.arange(fr, wr)
        Yw, Xw, Uw = self.Y[fr:wr], self.X[fr:wr], self.U[fr:wr]
        d = np.clip((Yw[:, :1] - self.FAR) / (self.BANK - self.FAR), 0, 1)
        base = lerp(P["water_far"], P["water_near"], (d**1.7)[..., None])
        src = np.clip(2 * fr - 1 - rr, 0, fr - 1)
        amp = (0.5 + 2.2 * d[:, 0]) * (0.7 + 0.9 * st.wind)
        cols = self.cols[None, :]
        w1 = np.sin((rr * 0.85 - TAU * 8 * ph)[:, None] + cols * 0.11)
        w2 = 0.5 * np.sin((rr * 1.9 + TAU * 13 * ph)[:, None] - cols * 0.07)
        sc = np.clip(cols + np.rint(amp[:, None] * (w1 + w2) * 0.7), 0, gw - 1).astype(np.intp)
        refl = img[src[:, None], sc] * np.array((0.9, 0.97, 1.0), np.float32)
        out = lerp(base, refl, (0.32 * (1 - 0.5 * d))[..., None])
        n = int(round(8 * self.D))
        sn = value_noise(n * (Xw / self.D + ph), Yw * 60, 12, n)
        out = out + (smoothstep(0.62, 0.80, sn) * 0.20)[..., None] * P["water_near"]
        g = np.exp(-(((Uw - self.glint_u) / 0.10) ** 2 + ((Yw - 0.64) / 0.05) ** 2))
        sunw = (1 - st.rain) * float(st.w @ np.array((1.0, 0.7, 0.45, 0.85), np.float32))
        out = out + (g * 0.34 * sunw)[..., None] * np.array((0.95, 1.0, 0.85), np.float32)
        h = self.sparkle_h[fr:wr]
        dens = 0.004 + (0.012 + 0.40 * g) * sunw
        blink = np.clip(np.sin(TAU * self.sparkle_f[fr:wr] * ph + h * TAU * 9) * 1.6 + 0.2, 0, 1)
        spark = (h > 1 - dens) * blink
        self.sparkles = int((spark > 0.5).sum())
        img[fr:wr] = out + spark[..., None] * np.array((1.0, 1.0, 0.95), np.float32)

    def _ground(self, img, st, P, ph):
        r0 = self.mr0
        Y, rows, cols = self.Y[r0:], self.rows[r0:, None], self.cols[None, :]
        sh = np.floor(np.sin(TAU * 3 * ph + cols * 0.23) * (0.4 + 1.5 * st.wind))
        blade = cell_noise(cols + sh, np.floor(rows * 0.5), 5)
        shadow = self.shadow[r0:]
        lum = 0.60 + 1.25 * (self.gp[r0:] - 0.5) + 0.38 * (blade - 0.5) - 0.72 * shadow - 0.36 * self.dapple[r0:]
        lum = np.clip(lum + 0.30 * self.sunp[r0:] * (1 - shadow), 0, 1)
        col = ramp3(P["grass_dark"], P["grass_mid"], P["grass_light"], lum)
        if st.leaf_litter > 0.02:
            m = self.cell_a[r0:] > 1 - 0.07 * st.leaf_litter
            idx = (cell_noise(cols, rows, 32) * 3).astype(int) % 3
            col[m] = AUTUMN_LEAVES[idx[m]]
        if st.w[3] > 0.02:
            fl = self.cell_a[r0:] > 1 - 0.035 * float(st.w[3])
            fc = np.array(((1, 1, 1), (1, .85, .2), (1, .6, .8)), np.float32)
            col[fl] = fc[(cell_noise(cols, rows, 33) * 3).astype(int)[fl] % 3]
        bank = self.bank_col[None, :]
        edge = (Y - bank >= 0) & (Y - bank < 0.010)
        col = np.where(edge[..., None], lerp(col, P["grass_light"], 0.55), col)
        if st.snow_cover > 0.02:
            a = smoothstep(0.0, 0.3, st.snow_cover * 0.98 - 0.55 * shadow - 0.30 * cell_noise(cols, rows, 41) - 0.25 * (1 - self.gp[r0:]) ** 2)
            snow = lerp(np.array((0.68, 0.76, 0.90), np.float32), SNOW_WHITE, (smoothstep(0.25, 0.65, self.gp[r0:]) * (1 - 0.5 * shadow))[..., None])
            col = lerp(col, snow * (0.92 + 0.08 * blade[..., None]), a[..., None])
        view = img[r0:]
        m = Y >= bank
        view[m] = col[m]

    def _mist(self, img, st, P, ph):
        r0, r1 = self.row(0.34), self.row(0.62)
        X, Y = self.X[r0:r1], self.Y[r0:r1]
        n = int(round(10 * self.D))
        m = fbm(n * (X / self.D - ph), Y * 14, 2, 15, n)
        band = np.exp(-(((Y - 0.50) / 0.09) ** 2))
        strength = 0.18 + 0.25 * float(st.w[1] + st.w[2] + 0.8 * st.w[3]) + 0.25 * st.rain
        a = (np.clip((m - 0.30) * 2.0, 0, 1) * band * strength)[..., None]
        img[r0:r1] = lerp(img[r0:r1], lerp(P["back_hi"], np.ones(3, np.float32), 0.35), a)

    def _beams(self, img, st, P, ph):
        amt = (1 - st.rain) * float(st.w @ np.array((1.0, 0.8, 0.55, 0.85), np.float32))
        if amt < 0.03:
            return
        rays = 0.5 + 0.5 * np.sin(self.ray_ang * 16 + TAU * ph + 0.9 * np.sin(self.ray_ang * 5 - TAU * 2 * ph))
        beam = smoothstep(0.45, 1.0, rays) * np.clip(1.25 - self.ray_dist * 0.95, 0, 1) * self.ray_below
        img += (beam * 0.20 * amt)[..., None] * lerp(P["sun"], np.ones(3, np.float32), 0.5)

    def _swing(self, img, st, P, ph):
        th = self.theta = (0.03 + 0.06 * st.wind) * math.sin(TAU * 6 * ph)
        L, hw, px = self.sw_len, 0.075, self.px
        ar = self.arches[1]
        yat = lambda x: float(np.interp(x, ar[::-1, 0], ar[::-1, 1]))
        a1, a2 = (self.pivot[0] - hw, yat(self.pivot[0] - hw)), (self.pivot[0] + hw, yat(self.pivot[0] + hw))
        s1 = (a1[0] + L * math.sin(th), self.SEAT_V + 0.0)
        s2 = (a2[0] + L * math.sin(th), self.SEAT_V)
        Xs, Ys, view = self.sw_X, self.sw_Y, img[self.sw_sl]
        rope = (seg_dist(Xs, Ys, a1, s1) < 0.55 * px) | (seg_dist(Xs, Ys, a2, s2) < 0.55 * px)
        view[rope] = (0.90, 0.76, 0.52)
        e1, e2 = (s1[0] - 0.03, s1[1]), (s2[0] + 0.03, s2[1])
        seat = seg_dist(Xs, Ys, e1, e2) < 1.1 * px
        view[seat] = np.array((0.92, 0.74, 0.50), np.float32) * (0.85 + 0.15 * st.sun)
        top = seg_dist(Xs, Ys, (e1[0], e1[1] - px), (e2[0], e2[1] - px)) < 0.5 * px
        view[top & ~seat] = (1.0, 0.92, 0.74)
        if st.snow_cover > 0.05:
            sn = seg_dist(Xs, Ys, (e1[0], e1[1] - 1.6 * px), (e2[0], e2[1] - 1.6 * px)) < (0.4 + 0.6 * st.snow_cover) * px
            view[sn] = SNOW_WHITE

    def _fish(self, img, st):
        tl, warm = st.t % LOOP_DURATION, float(st.w[0] + st.w[3])
        LD = LOOP_DURATION
        jumping = False
        if warm < 0.3:
            return jumping
        for t0f, fu, fy in self.FISH:
            t0 = t0f * LD
            fx = (fu - 0.5) * self.ax
            for off in (0.0, 0.8):
                age = tl - t0 - off
                if 0 <= age < 1.6:
                    rings(img, fx + 0.05 * off, fy, 0.004 + age * 0.045, (1 - age / 1.6) * warm, **self.view)
                    rings(img, fx + 0.05 * off, fy, 0.002 + age * 0.026, (1 - age / 1.6) * warm * 0.7, **self.view)
            u = (tl - t0) / 0.8
            if 0 < u < 1:
                jumping = True
                pu = np.clip(u - np.array([0.0, 0.05, 0.10]), 0, 1)
                put(img, fx + 0.10 * (pu - 0.5), fy - 0.07 * 4 * pu * (1 - pu), (0.9, 0.97, 1.0),
                    np.array((1.0, 0.9, 0.7)) * warm, **self.view)
        return jumping

    def _butterfly(self, img, st, ph):
        vis = float((st.w[0] + st.w[3]) * (1 - st.rain))
        if vis < 0.3:
            return False
        bx = (0.45 + 0.20 * math.sin(TAU * 2 * ph) - 0.5) * self.ax
        by = 0.82 + 0.04 * math.sin(TAU * 5 * ph + 1.0)
        span = 1 + int(round(1.6 * abs(math.sin(TAU * 100 * ph))))
        k = np.arange(1, span + 1) * self.px
        wing = np.array((1.0, 0.70, 0.20) if st.w[0] >= st.w[3] else (1.0, 0.65, 0.85), np.float32)
        put(img, np.concatenate((bx + k, bx - k)), np.full(2 * span, by), wing, vis, **self.view)
        put(img, np.array((bx, bx)), np.array((by, by + self.px)), (0.12, 0.08, 0.06), vis, **self.view)
        return True

    # ---- frame ------------------------------------------------------------------
    def render(self, st: SceneState) -> np.ndarray:
        ph = loop_phase(st.t)
        P = {k: st.pick(k) for k in PALETTES}
        fr = self.far_r
        img = np.empty((self.gh, self.gw, 3), np.float32)
        self._backdrop(img, st, P, ph)
        tree, ta = self._tree(st, P, ph)
        a = ta[:fr, :, None]
        img[:fr] = img[:fr] * (1 - a) + tree[:fr] * a
        self._water(img, st, P, ph)
        self._ground(img, st, P, ph)
        self._mist(img, st, P, ph)
        self._beams(img, st, P, ph)
        a = ta[:, :, None]
        img = img * (1 - a) + tree * a
        self._swing(img, st, P, ph)
        jumping = self._fish(img, st)
        butterfly = self._butterfly(img, st, ph)
        self.beauty.ray_gain = float(st.w @ np.array((1.0, 0.45, 0.30, 0.8), np.float32)) * (1 - 0.7 * st.rain)
        img = self.beauty.apply(img, ph)
        if st.rain > 0.02:
            lum = (img @ np.array((0.3, 0.59, 0.11), np.float32))[..., None]
            img = lerp(img, lum * np.array((0.80, 0.90, 1.0), np.float32), 0.5 * st.rain) * (1 - 0.28 * st.rain)
            self.parts.lake_rain_ripples(img, st)
        self.parts.leaves(img, st, AUTUMN_LEAVES)
        self.parts.fireflies(img, st)
        self.parts.snow(img, st)
        self.parts.rain(img, st)
        self.events = [e for e, on in (
            ("sunbeam", st.sun > 0.25), ("snow", st.snowfall > 0.15), ("rain", st.rain > 0.15),
            ("leaves", st.leaf_litter > 0.2), ("fish", jumping), ("butterfly", butterfly)) if on]
        self.telemetry = (f"sparkles {self.sparkles}  leaves {st.leafage:.2f}  "
                          f"swing {math.degrees(self.theta):+.1f}\u00b0")
        return img


# ==== Scene B: custom image renderer ========================================
class ImageScene:
    name = "image"

    def __init__(self, lay: Layout, path: str, look: Look | None = None, seed=5):
        self.label = Path(path).name
        im = Image.open(path).convert("RGB")
        im = ImageOps.fit(im, (lay.gw, lay.gh), Image.Resampling.LANCZOS, centering=(0.5, 0.5))
        self._init_grid(lay, seed)
        self.set_base(np.asarray(im, np.float32) / 255.0)
        self._init_look(look)

    def _init_look(self, look: Look | None):
        look = look or Look()
        src = self.palette_sources()
        light = look.light or find_light(src)
        self.beauty = Beautifier(self.gw, self.gh, look, light, clip_stats(src))

    def _init_grid(self, lay: Layout, seed):
        self.gw, self.gh, self.ax = lay.gw, lay.gh, lay.ax
        self.D = max(1.0, self.ax)
        xs = (np.arange(self.gw, dtype=np.float32) + 0.5) / self.gh - self.ax / 2
        ys = (np.arange(self.gh, dtype=np.float32) + 0.5) / self.gh
        self.X, self.Y = np.meshgrid(xs, ys)
        self.sparkle = cell_noise(np.arange(self.gw)[None, :], np.arange(self.gh)[:, None], 61)
        self.parts = Particles(self.gw, self.gh, lake=None, seed=seed)
        self.events: list[str] = []
        self.telemetry = ""

    def set_base(self, base: np.ndarray):
        self.base = base
        self.lum = (base @ np.array((0.299, 0.587, 0.114), np.float32))[..., None]
        self.soft = box_blur(base, 2, 2)
        self.snow_mask = self._edge_mask(self.lum[..., 0])

    def palette_sources(self):
        return [self.base]

    @staticmethod
    def _edge_mask(L):
        """Vertical Sobel: snow rests on bright, horizontal top edges."""
        p = np.pad(L, 1, mode="edge")
        gy = (p[2:, :-2] + 2 * p[2:, 1:-1] + p[2:, 2:]) - (p[:-2, :-2] + 2 * p[:-2, 1:-1] + p[:-2, 2:])
        edge = smoothstep(0.10, 0.45, np.abs(gy) / 4 * 4)
        above = np.vstack((L[:1], L[:-1]))
        bright = smoothstep(0.25, 0.60, np.maximum(L, above))
        m = edge * bright
        return np.maximum(m, 0.6 * np.vstack((np.zeros_like(m[:1]), m[:-1])))

    # ---- seasonal grades ------------------------------------------------------
    def grade_season(self, k):
        B, L = self.base, self.lum
        if k == 0:
            out = L + (B - L) * 1.15
            out = out + (L * L) * np.array((0.12, 0.07, -0.03), np.float32)
        elif k == 1:
            out = B * np.array((1.12, 0.94, 0.74), np.float32) + np.array((0.04, 0.01, -0.02), np.float32)
            out = (out - 0.5) * 1.18 + 0.5
        elif k == 2:
            out = L + (B - L) * 0.50
            out = out * np.array((0.86, 0.96, 1.12), np.float32)
            out = out + (1 - L) * np.array((0.02, 0.03, 0.06), np.float32)
        else:
            out = B * np.array((0.96, 1.06, 0.98), np.float32)
            out = out + (1 - L) * np.array((-0.01, 0.04, 0.02), np.float32)
            out = lerp(out, self.soft * 1.08 + 0.04, 0.28)
            out = out + ((1 - self.Y) ** 2 * 0.07)[..., None] * np.array((1.0, 0.95, 0.80), np.float32)
        return np.clip(out, 0, 1)

    def render(self, st: SceneState, motion=True) -> np.ndarray:
        ph = loop_phase(st.t)
        out = self.base * max(0.0, 1.0 - float(st.w.sum()))
        for k in range(4):
            if st.w[k] > 0.002:
                out += st.w[k] * self.grade_season(k)
        if st.rain > 0.02:
            lum = (out @ np.array((0.3, 0.59, 0.11), np.float32))[..., None]
            out = lerp(out, lum * np.array((0.78, 0.88, 1.0), np.float32), 0.55 * st.rain)
            out = ((out - 0.5) * (1 - 0.15 * st.rain) + 0.5) * (1 - 0.22 * st.rain)
        if not motion:
            return self.beauty.apply(out, 0.0)
        n = int(round(8 * self.D))
        # winter frost on bright top edges
        if st.snow_cover > 0.02:
            tw = 0.75 + 0.25 * np.sin(TAU * (2 + np.floor(self.sparkle * 5)) * ph + self.sparkle * TAU)
            a = (self.snow_mask * st.snow_cover * tw)[..., None]
            out = lerp(out, SNOW_WHITE, np.clip(a, 0, 1))
        # wind shimmer + breathing
        sh = value_noise(n * (self.X / self.D + ph), self.Y * n * 0.9, 21, n)
        out = out * (1 + (sh - 0.5)[..., None] * 0.12 * (0.4 + st.wind) + 0.015 * math.sin(TAU * 2 * ph))
        # drifting mist
        m = fbm(n * (self.X / self.D - ph), self.Y * 7, 2, 33, n)
        band = np.exp(-(((self.Y - 0.64) / 0.30) ** 2))
        strength = (0.08 + 0.28 * float(st.w[1] + st.w[2] + st.w[3]) + 0.25 * st.rain) * min(1.0, float(st.w.sum()))
        out = lerp(out, np.array((0.84, 0.88, 0.93), np.float32), (np.clip((m - 0.38) * 2.2, 0, 1) * band * strength)[..., None])
        out = self.beauty.apply(out, ph)
        self.parts.leaves(out, st, AUTUMN_LEAVES)
        self.parts.snow(out, st)
        self.parts.rain(out, st)
        self.parts.fireflies(out, st)
        self.events = [e for e, on in (
            ("sunbeam", st.sun > 0.25), ("snow", st.snowfall > 0.15), ("rain", st.rain > 0.15),
            ("leaves", st.leaf_litter > 0.2),
            ("fireflies", (st.w[0] + st.w[3]) * (1 - st.rain) > 0.3)) if on]
        self.telemetry = f"wind {st.wind:.2f}"
        return out


def decode_video(path: str, gw: int, gh: int) -> np.ndarray:
    """Decode a clip to (n, gh, gw, 3) uint8 at FPS, centre-cropped to the grid (Lanczos)."""
    vf = f"fps={FPS},scale={gw}:{gh}:force_original_aspect_ratio=increase:flags=lanczos,crop={gw}:{gh}"
    cmd = ["ffmpeg", "-loglevel", "error", "-i", path, "-an", "-vf", vf, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    raw = subprocess.run(cmd, stdout=subprocess.PIPE, check=True).stdout
    n = len(raw) // (gw * gh * 3)
    if n < 2:
        raise SystemExit(f"could not decode frames from {path}")
    return np.frombuffer(raw, np.uint8, n * gw * gh * 3).reshape(n, gh, gw, 3)


class VideoScene(ImageScene):
    """A looping clip put through the same grading, particles and dot-matrix pipeline."""

    name = "video"

    def __init__(self, lay: Layout, path: str, look: Look | None = None, seed=5):
        self.label = Path(path).name
        self._init_grid(lay, seed)
        self.frames = decode_video(path, lay.gw, lay.gh)
        self.n = len(self.frames)
        self.duration = self.n / FPS
        self.idx = 0
        self.set_base(self.frames[0].astype(np.float32) / 255.0)
        self._init_look(look)

    def palette_sources(self):
        picks = np.linspace(0, self.n - 1, 5).astype(int)
        return [self.frames[i].astype(np.float32) / 255.0 for i in picks]

    def render(self, st: SceneState, motion=True) -> np.ndarray:
        idx = int((st.t % self.duration) * FPS) % self.n
        if idx != self.idx or not motion:
            self.idx = idx
            self.set_base(self.frames[idx].astype(np.float32) / 255.0)
        return super().render(st, motion)


# ==== Retro post-processing: dither, palette LUT, dot mask, bloom ===========
def _hex(h):
    return np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)], np.float32) / 255.0


RETRO_RAMPS = (
    ("#061f2a", "#0b4f5e", "#14909a", "#4cc7c8", "#c4f5ee"),  # turquoise water
    ("#04140a", "#0b3a14", "#1c6a1c", "#3d9a2a", "#8cc84a"),  # deep greens
    ("#1a2a08", "#4a6a10", "#8fb21c", "#c9dc3a", "#f4f59a"),  # lime
    ("#3a2a05", "#7a5a10", "#c19a1c", "#e8c53a", "#fff0a0"),  # ochre
    ("#3a1205", "#8a2f0a", "#d9561a", "#f58a2a", "#ffd08a"),  # orange
    ("#2a0808", "#6a1510", "#b0301c", "#e0603a", "#ffb090"),  # rust
    ("#1c0e08", "#3d2012", "#6a3d20", "#9a6a3c", "#d6aa7a"),  # bark
    ("#0e1a2a", "#2a4058", "#587890", "#98b4c8", "#e0ecf4"),  # winter slate
    ("#1a3a78", "#3a78c8", "#78b4ee", "#b8dcf8", "#f0faff"),  # sky
    ("#1a2a2a", "#3a5252", "#6a8886", "#a0b8b4", "#dcebe6"),  # mist
    ("#4a1a30", "#a04a70", "#e08ab0", "#f8c4d8", "#fff0f4"),  # blossom
    ("#1a1030", "#4a3a80", "#8a78c0", "#c0b4e8", "#f0ecff"),  # dusk
)


def retro_palette() -> np.ndarray:
    cols = []
    for ramp in RETRO_RAMPS:
        a = np.array([_hex(h) for h in ramp], np.float32)
        for x in np.linspace(0, len(a) - 1, 9):
            cols.append([np.interp(x, np.arange(len(a)), a[:, c]) for c in range(3)])
    cols += [np.full(3, v, np.float32) for v in np.linspace(0, 1, 9)] + [SNOW_WHITE]
    return np.array(cols, np.float32)


def _weather_list(weather):
    return list(SEASONS) if weather == "auto" else [weather]


def adaptive_palette(scene: ImageScene, weather="natural", per_look=40) -> np.ndarray:
    """Curated retro colours + median-cut colours of the *beautified* frames, so the
    palette follows whatever the look does to this particular footage."""
    pal = [retro_palette()]
    keep = scene.base
    for base in scene.palette_sources():
        scene.set_base(base)
        for w in _weather_list(weather):
            frame = scene.render(season_state(0.0, w), motion=False)
            pal.append(_quantize_colors(np.clip(frame, 0, 1), per_look))
    scene.set_base(keep)
    return np.concatenate(pal)


def lakeside_palette(scene: "LakesideScene", weather="auto", per_look=44) -> np.ndarray:
    pal = [retro_palette()]
    for w in _weather_list(weather):
        for frac in (0.12, 0.55):
            frame = scene.render(season_state(frac * LOOP_DURATION, w))
            pal.append(_quantize_colors(np.clip(frame, 0, 1), per_look))
    return np.concatenate(pal)


def _quantize_colors(img, n):
    q = Image.fromarray((img * 255 + 0.5).astype(np.uint8)).quantize(n, Image.Quantize.MEDIANCUT)
    return np.array(q.getpalette()[: 3 * n], np.float32).reshape(-1, 3) / 255.0


def bayer_matrix(n=8):
    m = np.array([[0, 2], [3, 1]], np.float32)
    while m.shape[0] < n:
        m = np.block([[4 * m, 4 * m + 2], [4 * m + 3, 4 * m + 1]])
    return (m + 0.5) / (n * n) - 0.5


LUT_BITS = 6


def build_nearest_lut(palette: np.ndarray) -> np.ndarray:
    """NEAREST[r, g, b] -> palette index, for a (2^bits)^3 colour cube."""
    n = 2**LUT_BITS
    g = np.arange(n, dtype=np.float32) / (n - 1)
    cube = np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3)
    wgt = np.sqrt(np.array((1.0, 1.3, 0.8), np.float32))
    pw, pn = palette * wgt, (palette * wgt) ** 2
    pn = pn.sum(1)
    out = np.empty(len(cube), np.uint16)
    for i in range(0, len(cube), 16384):
        c = cube[i:i + 16384] * wgt
        out[i:i + 16384] = ((c * c).sum(1)[:, None] - 2 * c @ pw.T + pn[None]).argmin(1)
    return out.reshape(n, n, n)


def build_dot_mask(lay: Layout) -> np.ndarray:
    """(scene_h, W, 3) uint8 LED mask: round dots with dark gaps, tiled once."""
    c = lay.cell
    p = (np.arange(c, dtype=np.float32) + 0.5) / c * 2 - 1
    r = np.hypot(p[None, :], p[:, None])
    tile = 0.10 + 0.90 * (1 - smoothstep(0.74, 1.0, r))
    reps = (math.ceil(lay.scene_h / c), math.ceil(lay.width / c))
    full = np.tile(tile, reps)[: lay.scene_h, : lay.width]
    return np.repeat((full * 255).astype(np.uint8)[..., None], 3, 2)


class PostFX:
    def __init__(self, lay: Layout, palette: np.ndarray, spread: float, haze_alpha: int = 64):
        self.lay, self.spread, self.haze_alpha = lay, spread, haze_alpha
        gw, gh, self.cell = lay.gw, lay.gh, lay.cell
        b = bayer_matrix(8)
        self.bayer = np.tile(b, (math.ceil(gh / 8), math.ceil(gw / 8)))[:gh, :gw, None].astype(np.float32)
        self.pal_u8 = (np.clip(palette, 0, 1) * 255 + 0.5).astype(np.uint8)
        self.NEAREST = build_nearest_lut(palette)
        self.full = (gw * self.cell, gh * self.cell)
        self.mid = (max(1, self.full[0] // 4), max(1, self.full[1] // 4))
        mk = pygame.Surface((lay.width, lay.scene_h), 0, 32)
        pygame.surfarray.blit_array(mk, build_dot_mask(lay).swapaxes(0, 1))
        self.mask = mk
        self.small = pygame.Surface((gw, gh), 0, 32)
        self.up = pygame.Surface(self.full, 0, 32)
        self.layers = {k: (pygame.Surface((gw, gh), 0, 32), pygame.Surface(self.mid, 0, 32),
                           pygame.Surface(self.full, 0, 32)) for k in ("bloom", "haze")}
        self.direct = self.full == (lay.width, lay.scene_h)

    def quantize(self, frame: np.ndarray) -> np.ndarray:
        d = np.clip(frame + self.bayer * self.spread, 0, 1)
        i = (d * (2**LUT_BITS - 1) + 0.5).astype(np.intp)
        return self.pal_u8[self.NEAREST[i[..., 0], i[..., 1], i[..., 2]]]

    def _soft_up(self, key, arr):
        small, mid, full = self.layers[key]
        pygame.surfarray.blit_array(small, arr.swapaxes(0, 1))
        pygame.transform.smoothscale(small, self.mid, mid)
        pygame.transform.scale(mid, self.full, full)
        return full

    def compose(self, target: pygame.Surface, frame: np.ndarray, q: np.ndarray):
        pygame.surfarray.blit_array(self.small, q.swapaxes(0, 1))
        dest = target if self.direct else self.up
        pygame.transform.scale(self.small, self.full, dest)
        dest.blit(self.mask, (0, 0), special_flags=pygame.BLEND_MULT)
        if not self.direct:
            target.blit(dest, (0, 0))
        qf = q.astype(np.float32) * (1 / 255)
        bright = np.clip(qf - 0.72, 0, None)
        bloom = 0.55 * box_blur(bright, 1, 2) + 0.45 * box_blur(bright, 3, 2) + 0.35 * box_blur(bright, 7, 2)
        bloom_u8 = np.clip(bloom * 255 * 2.4, 0, 255).astype(np.uint8)
        target.blit(self._soft_up("bloom", bloom_u8), (0, 0), special_flags=pygame.BLEND_ADD)
        haze = box_blur(np.clip(frame, 0, 1), 1, 2)
        haze_surf = self._soft_up("haze", (haze * 255).astype(np.uint8))
        haze_surf.set_alpha(self.haze_alpha)
        target.blit(haze_surf, (0, 0))


# ==== Fonts, HUD & syntax-highlighted code panel ============================
def load_font(px: int, bold=False) -> pygame.font.Font:
    path = pygame.font.match_font("dejavusansmono,liberationmono,menlo,consolas,couriernew,monospace", bold=bold)
    return pygame.font.Font(path, px) if path else pygame.font.Font(None, px)


class Hud:
    def __init__(self, lay: Layout, scene, badge: str, weather: str):
        s = lay.scale
        self.lay, self.scene, self.badge = lay, scene, badge
        self.font = load_font(max(10, int(34 * s)))
        self.pad, self.lh = int(40 * s), int(44 * s)
        self.cache: dict = {}
        self.weather = weather

    def text(self, s: str, color):
        key = (s, color)
        surf = self.cache.get(key)
        if surf is None:
            if len(self.cache) > 600:
                self.cache.clear()
            fg = self.font.render(s, True, color)
            sh = self.font.render(s, True, (0, 0, 0))
            off = max(1, int(3 * self.lay.scale))
            surf = pygame.Surface((fg.get_width() + 2 * off, fg.get_height() + 2 * off), pygame.SRCALPHA)
            sh.set_alpha(200)
            for dx, dy in ((0, 0), (2 * off, 0), (0, 2 * off), (2 * off, 2 * off), (off, 2 * off), (2 * off, off)):
                surf.blit(sh, (dx, dy))
            surf.blit(fg, (off, off))
            self.cache[key] = surf
        return surf

    def draw(self, canvas, st: SceneState, t: float):
        lay, pad = self.lay, self.pad
        dim = (214, 232, 224)
        for i, (s, col) in enumerate(((f"\u25cf t: {t:05.2f}s", dim), (f"{self.badge} \u2022 {FPS}fps", (150, 220, 255)))):
            img = self.text(s, col)
            canvas.blit(img, (lay.width - pad - img.get_width(), pad // 2 + i * self.lh))
        mode = self.scene.name if self.scene.name == "lakeside" else f"{self.scene.name}: {self.scene.label}"
        tint = SEASON_TINT[SEASONS[int(np.argmax(st.w))]] if st.w.sum() > 0.01 else (214, 232, 224)
        season = st.label.replace(">", " \u2192 ")
        lines = [
            (f"{mode}   {' '.join(self.scene.events) or '-'}", dim),
            (f"{season}   {self.scene.telemetry}", tint),
        ]
        y0 = lay.scene_h - pad // 2 - self.lh * len(lines)
        for i, (s, c) in enumerate(lines):
            canvas.blit(self.text(s, c), (pad, y0 + i * self.lh))


C_DEF, C_KW, C_FN = (208, 226, 216), (255, 123, 114), (210, 168, 255)
C_STR, C_NUM, C_COM = (150, 220, 200), (121, 192, 255), (112, 150, 132)
C_DECO, C_BUILTIN = (255, 166, 87), (255, 166, 87)
BUILTINS = {"print", "len", "range", "int", "float", "str", "min", "max", "abs", "sum", "zip", "enumerate",
            "isinstance", "list", "dict", "set", "tuple", "any", "all", "round", "sorted", "super", "bool",
            "self", "cls", "open", "map", "type"}
TQ = '"' * 3
TOKEN_RE = re.compile("|".join([
    r"(?P<comment>#.*)",
    r"(?P<tdoc>[rbfRBF]{0,2}" + TQ + r"(?:.*?" + TQ + r"|.*$))",
    r"(?P<string>[rbfRBF]{0,2}(?:\"(?:\\.|[^\"\\])*\"?|'(?:\\.|[^'\\])*'?))",
    r"(?P<deco>^\s*@\w+)",
    r"(?P<number>\b\d[\d_]*\.?\d*(?:e[+-]?\d+)?\b)",
    r"(?P<word>[A-Za-z_]\w*)",
]))


def highlight(lines: list[str]) -> list[list[tuple[str, tuple]]]:
    kws = set(keyword.kwlist)
    out, in_doc = [], False
    for line in lines:
        segs: list = []
        pos = 0
        if in_doc:
            j = line.find(TQ)
            if j < 0:
                out.append([(line, C_STR)])
                continue
            segs.append((line[: j + 3], C_STR))
            pos, in_doc = j + 3, False
        prev = ""
        for m in TOKEN_RE.finditer(line, pos):
            if m.start() > pos:
                segs.append((line[pos:m.start()], C_DEF))
            kind, s = m.lastgroup, m.group()
            if kind == "comment":
                color = C_COM
            elif kind == "tdoc":
                color = C_STR
                in_doc = s.count(TQ) == 1
            elif kind == "string":
                color = C_STR
            elif kind == "deco":
                color = C_DECO
            elif kind == "number":
                color = C_NUM
            elif s in ("True", "False", "None"):
                color = C_NUM
            elif s in kws:
                color = C_KW
            elif prev in ("def", "class"):
                color = C_BUILTIN if prev == "class" else C_FN
            elif s in BUILTINS:
                color = C_BUILTIN
            elif line[m.end():m.end() + 1] == "(":
                color = C_FN
            else:
                color = C_DEF
            segs.append((s, color))
            prev = s if kind == "word" else prev
            pos = m.end()
        if pos < len(line):
            segs.append((line[pos:], C_DEF))
        out.append(segs)
    return out


class CodePanel:
    BG, HEAD, RULE, ACTIVE = (9, 22, 20), (12, 30, 27), (36, 70, 60), (18, 44, 38)

    def __init__(self, lay: Layout, mode_label: str, badge: str):
        s = lay.scale
        self.lay = lay
        self.font = load_font(max(8, int(42 * s)))
        self.hfont = load_font(max(8, int(34 * s)))
        self.adv = self.font.size("M")[0]
        self.lh = int(self.font.get_linesize() * 1.18)
        self.top, self.h = lay.scene_h, lay.height - lay.scene_h
        self.head_h = int(84 * s)
        self.pad = int(30 * s)
        self.gutter = self.pad * 2 + self.adv * 4
        self.lines = Path(__file__).read_text(encoding="utf-8").splitlines()
        self.tokens = highlight(self.lines)
        self.cache: dict[int, pygame.Surface] = {}
        self.visible = max(1, (self.h - self.head_h - self.pad) // self.lh)
        starts = [max(0, i - 1) for i, ln in enumerate(self.lines) if ln.startswith("# ====")]
        self.starts = starts or [0]
        self.max_off = max(0, len(self.lines) - self.visible + 1)
        self.header = self._make_header(mode_label, badge)

    def _make_header(self, mode_label, badge):
        s, lay = self.lay.scale, self.lay
        surf = pygame.Surface((lay.width, self.head_h))
        surf.fill(self.HEAD)
        cy = self.head_h // 2
        name = self.hfont.render(Path(__file__).name, True, (222, 240, 232))
        surf.blit(name, (self.pad, cy - name.get_height() // 2))
        mode = self.hfont.render(f"mode: {mode_label}", True, (150, 220, 255))
        surf.blit(mode, ((lay.width - mode.get_width()) // 2 + int(120 * s), cy - mode.get_height() // 2))
        status = self.hfont.render(f"\u2022 running \u2022 {badge} {FPS}fps", True, (96, 230, 140))
        surf.blit(status, (lay.width - self.pad - status.get_width(), cy - status.get_height() // 2))
        pygame.draw.line(surf, self.RULE, (0, self.head_h - 1), (lay.width, self.head_h - 1), max(1, int(2 * s)))
        return surf

    def line_surface(self, i: int) -> pygame.Surface:
        surf = self.cache.get(i)
        if surf is None:
            surf = pygame.Surface((self.lay.width, self.lh), pygame.SRCALPHA)
            num = self.font.render(f"{i + 1:>4}", True, (88, 96, 108))
            surf.blit(num, (self.pad, 0))
            col = 0
            for text, color in self.tokens[i]:
                if text.strip():
                    surf.blit(self.font.render(text, True, color), (self.gutter + col * self.adv, 0))
                col += len(text)
            self.cache[i] = surf
        return surf

    def scroll_offset(self, t: float) -> float:
        dwell, move, drift = 3.4, 1.0, 4.0
        n, seg = len(self.starts), dwell + move
        tt = t % (seg * n)
        i, local = int(tt // seg), tt - int(tt // seg) * seg
        a, b = self.starts[i], self.starts[(i + 1) % n]
        a_end = min(a + drift, self.max_off)
        if local < dwell:
            off = lerp(a, a_end, local / dwell)
        else:
            off = lerp(a_end, b, float(smoothstep(0.0, 1.0, (local - dwell) / move)))
        return float(np.clip(off, 0, self.max_off))

    def draw(self, canvas: pygame.Surface, t: float):
        lay = self.lay
        canvas.fill(self.BG, (0, self.top, lay.width, self.h))
        canvas.blit(self.header, (0, self.top))
        area = pygame.Rect(0, self.top + self.head_h, lay.width, self.h - self.head_h)
        canvas.set_clip(area)
        off = self.scroll_offset(t)
        first = int(off)
        y = area.y + self.pad // 2 - int((off - first) * self.lh)
        hl = area.y + self.pad // 2 + int((int(off + self.visible * 0.34) - off) * self.lh)
        canvas.fill(self.ACTIVE, (0, hl, lay.width, self.lh))
        for i in range(first, min(len(self.lines), first + self.visible + 2)):
            canvas.blit(self.line_surface(i), (0, y))
            y += self.lh
        bar_h = max(8, int(area.h * self.visible / len(self.lines)))
        bar_y = area.y + int((area.h - bar_h) * off / max(1, self.max_off))
        w = max(3, int(8 * lay.scale))
        pygame.draw.rect(canvas, (48, 54, 61), (lay.width - w - 6, bar_y, w, bar_h), border_radius=w // 2)
        canvas.set_clip(None)


# ==== Renderer, CLI & export ===============================================
class Engine:
    def __init__(self, args):
        global LOOP_DURATION
        self.args = args
        self.lay = lay = Layout.build(args.res, args.aspect, args.dot_size, panel=args.panel)
        light = tuple(float(v) for v in args.light.split(",")) if args.light else None
        dream = args.dream if args.dream is not None else (1.0 if (args.image or args.video) else 0.0)
        look = Look(amount=args.beautify, light=light, focus=args.focus if args.focus is not None else 0.5, dream=dream)
        if args.video:
            self.scene = VideoScene(lay, args.video, look)
            LOOP_DURATION = args.loop or self.scene.duration
            palette, spread, label = adaptive_palette(self.scene, args.weather), 0.045, "video"
        elif args.image:
            self.scene = ImageScene(lay, args.image, look)
            if args.loop:
                LOOP_DURATION = args.loop
            palette, spread, label = adaptive_palette(self.scene, args.weather), 0.045, "image"
        else:
            if args.loop:
                LOOP_DURATION = args.loop
            self.scene = LakesideScene(lay, look)
            palette, spread, label = lakeside_palette(self.scene, args.weather), 0.045, "lakeside"
        badge = RES_BADGE[args.res]
        self.canvas = pygame.Surface((lay.width, lay.height), 0, 32)
        self.view = self.canvas.subsurface((0, 0, lay.width, lay.scene_h))
        self.fx = PostFX(lay, palette, spread, haze_alpha=int(64 + 40 * look.dream * look.amount * (0.25 + 0.75 * getattr(self.scene.beauty, 'stats', {'need': 1.0})['need'])))
        self.hud = Hud(lay, self.scene, badge, args.weather) if args.hud else None
        self.code = CodePanel(lay, getattr(self.scene, "label", label), badge) if args.panel else None

    def draw(self, t: float) -> pygame.Surface:
        st = season_state(t, self.args.weather)
        frame = self.scene.render(st)
        q = self.fx.quantize(frame)
        self.fx.compose(self.view, frame, q)
        if self.hud:
            self.hud.draw(self.canvas, st, t)
        if self.code:
            self.code.draw(self.canvas, t)
        return self.canvas


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Millidot retro dot-matrix animation engine")
    p.add_argument("--mode", choices=("lakeside", "image", "video"), default="lakeside")
    p.add_argument("--image", metavar="PATH", help="custom image mode (implies --mode image)")
    p.add_argument("--video", metavar="PATH", help="beautify a clip (implies --mode video)")
    p.add_argument("--loop", type=float, metavar="SEC", help="loop length in seconds (default 20; clip length for --video)")
    p.add_argument("--panel", action="store_true", help="add the split-screen live code viewer (35%% of the frame)")
    p.add_argument("--no-hud", dest="hud", action="store_false", help="hide the telemetry text")
    p.add_argument("--res", choices=tuple(RES_SHORT_SIDE), default="4k")
    p.add_argument("--aspect", choices=("9:16", "16:9"), default=None, help="9:16 vertical (default) or 16:9 horizontal")
    p.add_argument("--orientation", choices=("vertical", "horizontal"), default=None,
                   help="friendlier alias for --aspect (vertical=9:16, horizontal=16:9)")
    p.add_argument("--weather", choices=("auto", "natural", *SEASONS, "rain"), default=None,
                   help="season grade. Default: auto for lakeside, natural (colours kept) for --image/--video")
    p.add_argument("--beautify", type=float, default=1.0, metavar="0..1",
                   help="strength of the beautify look (0 = plain pixelise, 1 = full)")
    p.add_argument("--dream", type=float, metavar="0..1",
                   help="dreamy grade: exposure lift, matte blacks, luminous haze (default 1 for --image/--video, 0 for lakeside)")
    p.add_argument("--light", metavar="U,V", help="light-source position for god-rays, e.g. 0.5,0.1 (default: auto-detect)")
    p.add_argument("--focus", type=float, metavar="V", help="vertical position of the sharp band, 0=top 1=bottom (default 0.5)")
    p.add_argument("--dot-size", type=int, metavar="N", help="dot cell size in px at 4K (default 18 for 9:16, 12 for 16:9)")
    p.add_argument("--export", metavar="OUT.mp4", help="pipe native-res frames to ffmpeg")
    p.add_argument("--duration", type=float, help="seconds to render when exporting (default: one loop)")
    p.add_argument("--preset", default="medium", help="x264 preset for --export")
    p.add_argument("--headless", action="store_true", help="no preview window")
    p.add_argument("--screenshot", metavar="PNG", help="render one frame (at --at seconds) and exit")
    p.add_argument("--at", type=float, default=0.0, help="time for --screenshot")
    args = p.parse_args(argv)
    from_orientation = {"vertical": "9:16", "horizontal": "16:9", None: None}[args.orientation]
    if from_orientation and args.aspect and from_orientation != args.aspect:
        p.error("--orientation and --aspect disagree")
    args.aspect = from_orientation or args.aspect or "9:16"
    if args.weather is None:
        args.weather = "natural" if (args.image or args.video) else "auto"
    if args.mode == "image" and not args.image:
        p.error("--mode image needs --image PATH")
    if args.mode == "video" and not args.video:
        p.error("--mode video needs --video PATH")
    for path in (args.image, args.video):
        if path and not Path(path).is_file():
            p.error(f"file not found: {path}")
    if args.image and args.video:
        p.error("use only one of --image / --video")
    return args


def open_ffmpeg(args, lay: Layout):
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{lay.width}x{lay.height}", "-r", str(FPS), "-i", "-", "-an",
           "-c:v", "libx264", "-preset", args.preset, "-crf", "16", "-pix_fmt", "yuv420p",
           "-movflags", "+faststart", args.export]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE)


def make_preview(lay: Layout):
    dw, dh = pygame.display.get_desktop_sizes()[0]
    k = min(1.0, 0.90 * dh / lay.height, 0.96 * dw / lay.width)
    size = (max(1, int(lay.width * k)), max(1, int(lay.height * k)))
    screen = pygame.display.set_mode(size, pygame.RESIZABLE)
    pygame.display.set_caption("Millidot")
    return screen, pygame.Surface(size, 0, 32)


def main(argv=None) -> int:
    args = parse_args(argv)
    headless = args.headless or bool(args.screenshot)
    if headless:
        os.environ["SDL_VIDEODRIVER"] = "dummy"
    pygame.init()
    engine = Engine(args)
    lay = engine.lay

    if args.screenshot:
        pygame.image.save(engine.draw(args.at), args.screenshot)
        print(f"saved {args.screenshot} ({lay.width}x{lay.height})")
        return 0

    screen = preview = None
    if not headless:
        screen, preview = make_preview(lay)
    proc = open_ffmpeg(args, lay) if args.export else None
    total = int(round((args.duration or LOOP_DURATION) * FPS)) if proc else None
    clock, start, frame_no, paused, t_pause = pygame.time.Clock(), time.perf_counter(), 0, False, 0.0
    try:
        while total is None or frame_no < total:
            for ev in pygame.event.get():
                if ev.type == pygame.QUIT or (ev.type == pygame.KEYDOWN and ev.key in (pygame.K_ESCAPE, pygame.K_q)):
                    raise KeyboardInterrupt
                if ev.type == pygame.KEYDOWN and ev.key == pygame.K_SPACE and proc is None:
                    paused = not paused
                    t_pause = time.perf_counter() - start
                if ev.type == pygame.VIDEORESIZE:
                    preview = pygame.Surface(ev.size, 0, 32)
            if paused:
                clock.tick(FPS)
                continue
            t = frame_no / FPS if proc else time.perf_counter() - start
            canvas = engine.draw(t)
            if proc:
                proc.stdin.write(pygame.image.tobytes(canvas, "RGB"))
                if frame_no % FPS == 0:
                    print(f"\rframe {frame_no}/{total}", end="", flush=True)
            if screen is not None and (proc is None or frame_no % 3 == 0):
                pygame.transform.smoothscale(canvas, preview.get_size(), preview)
                screen.blit(preview, (0, 0))
                pygame.display.flip()
            frame_no += 1
            if proc is None:
                clock.tick(FPS)
    except (KeyboardInterrupt, BrokenPipeError):
        pass
    finally:
        if proc:
            proc.stdin.close()
            proc.wait()
            print(f"\nwrote {args.export}")
        pygame.quit()
    return 0


if __name__ == "__main__":
    sys.exit(main())
