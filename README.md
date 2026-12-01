# Millidot

A real-time, procedural **retro dot-matrix animation engine** in Python (`numpy` + `pygame` + `Pillow`, with `ffmpeg` for video in/out). It has two jobs:

1. **Draw** a procedural four-season lakeside willow scene that loops seamlessly.
2. **Beautify** any image or video: not just pixelise it, but re-light it into a dreamy, glowing LED dot-matrix look.

It runs at 30 FPS at 1080p, 2K or 4K, vertical (9:16) or horizontal (16:9).

## Examples

**Autumn lakeside**: the 15-second `--weather autumn` loop. The last frame leads straight back into the first.

[![Autumn lakeside loop](examples/autumn.gif)](examples/autumn.mp4)

<sub>Plays inline and loops. Click it for the full-quality [mp4](examples/autumn.mp4).</sub>

```bash
uv run retro_engine.py --res 1080p --headless --weather autumn --loop 15 --export examples/autumn.mp4
```

**Cherry blossoms**: a stock 16:9 clip beautified with the default dreamy grade, rendered horizontal.

[![Cherry blossom beautified](examples/cherry-blossom.gif)](examples/cherry-blossom.mp4)

<sub>Plays inline and loops. Click it for the full-quality [mp4](examples/cherry-blossom.mp4).</sub>

```bash
uv run retro_engine.py --res 1080p --headless --no-hud --orientation horizontal \
  --video white-cherry-blossom-trees.mp4 --export examples/cherry-blossom.mp4
```

The source clip is not included. Use any footage you like.

## Setup

Needs [uv](https://docs.astral.sh/uv/) and `ffmpeg` on your `PATH` (for `--export` and `--video`). Python 3.12 is pinned, because `pygame` ships wheels for it.

```bash
git clone https://github.com/adhadse/millidot && cd millidot
uv sync                      # creates .venv and installs numpy, pygame, Pillow
uv run retro_engine.py       # live preview of the lakeside scene
```

`requirements.txt` is also provided for plain `pip install -r requirements.txt`.

## Usage

```bash
# Live preview (scaled to 90% of your monitor height). Space = pause, Esc/Q = quit
uv run retro_engine.py
uv run retro_engine.py --res 1080p --orientation horizontal --weather rain

# The four 15 s season loops
for w in summer autumn winter spring; do
  uv run retro_engine.py --res 1080p --headless --weather $w --loop 15 --export $w.mp4
done

# Full 4K export of the default 20 s loop (native-res frames piped to ffmpeg, CRF 16)
uv run retro_engine.py --export lake_4k.mp4

# One still frame
uv run retro_engine.py --weather winter --at 6 --screenshot winter.png

# Beautify a video (dreamy by default, keeps its colours)
uv run retro_engine.py --video clip.mp4 --headless --export clip_retro.mp4

# ...in horizontal, 4K
uv run retro_engine.py --video clip.mp4 --orientation horizontal --res 4k --headless --export clip_4k.mp4

# ...with a season's grade and particles (snow, leaves, rain, fireflies) added
uv run retro_engine.py --video clip.mp4 --weather winter --headless --export clip_winter.mp4

# ...tuned by hand: softer dream, light rays from the top-left, sharp band near the top
uv run retro_engine.py --video clip.mp4 --dream 0.6 --light 0.2,0.1 --focus 0.3 --headless --export clip.mp4

# Plain pixelise only (no beautify)
uv run retro_engine.py --image photo.jpg --beautify 0 --dream 0 --screenshot plain.png

# A still image through the look
uv run retro_engine.py --image photo.jpg --weather autumn --screenshot photo_retro.png

# Bigger dots, and the split-screen live code viewer
uv run retro_engine.py --dot-size 24 --panel
```

## CLI reference

| Flag | Default | Description |
| --- | --- | --- |
| `--mode lakeside\|image\|video` | `lakeside` | Implied by `--image` / `--video`. |
| `--image PATH` | – | Beautify a still image. |
| `--video PATH` | – | Beautify a clip. The loop length defaults to the clip length. |
| `--res 4k\|2k\|1080p` | `4k` | `2160×3840`, `1440×2560`, `1080×1920` (9:16), or the horizontal equivalents. |
| `--orientation vertical\|horizontal` | `vertical` | Vertical (Reels/Shorts, 9:16) or horizontal (16:9). |
| `--aspect 9:16\|16:9` | `9:16` | Same as `--orientation`, in ratio form. If both are given they must agree. |
| `--weather auto\|natural\|summer\|autumn\|winter\|spring\|rain` | `auto` (lakeside), `natural` (image/video) | `auto` cycles the four seasons. A season locks that grade and its particles. `natural` keeps your own colours. |
| `--loop SEC` | `20` (lakeside) | Loop length. Every periodic effect repeats exactly once per loop. For `--video` it is the clip length. |
| `--beautify 0..1` | `1` | Strength of the beautify look. `0` is a plain pixelise. |
| `--dream 0..1` | `1` image/video, `0` lakeside | Dreamy grade: auto-exposure, lifted tinted blacks, luminous haze. It adapts to how bright the footage is, so bright and dark clips both glow without washing out. |
| `--light U,V` | auto-detected | Where the god-rays come from, as fractions of the frame (e.g. `0.5,0.1`). |
| `--focus V` | `0.5` | Vertical position of the sharp band (`0` top, `1` bottom). The rest falls off into bokeh. |
| `--dot-size N` | `18` (9:16), `12` (16:9) | Dot cell size in px at 4K, scaled proportionally for 2K and 1080p. |
| `--export OUT.mp4` | – | Write native-resolution frames to ffmpeg (`libx264`, `-crf 16`, `yuv420p`). |
| `--duration SEC` | one loop | Export length. |
| `--preset NAME` | `medium` | x264 preset for the export. |
| `--no-hud` | HUD on | Hide the small telemetry text. |
| `--panel` | off | Add the split-screen live code viewer (35% of the frame). |
| `--headless` | off | No preview window, for servers and batch exports. |
| `--screenshot PNG` | – | Render one frame and exit. |
| `--at SEC` | `0` | Time for `--screenshot`. |

## How it works

1. **Seamless time**: every animated quantity is a function of `loop_phase(t) = (t % LOOP) / LOOP`, using whole numbers of cycles per loop. That covers sine waves, drifting tileable noise, particle fall cycles, sparkle blinking and fish jumps. The season state machine provides `leafage`, `snowfall`, `snow_cover`, `leaf_litter`, `rain` and `wind`.
2. **Lakeside scene**: misty backdrop and far shore → clumped leaf canopy, Bézier boughs and wind-swayed fronds → wave-distorted reflection with a sun-path glitter → meadow with tree shadow, litter, snow and spring flowers → light shafts → trunk → pendulum swing → fish, butterfly, leaves, snow and rain. It lives in a fixed design window, so taller or wider frames extend it instead of squeezing it.
3. **Image / video scene**: Lanczos downsample into the logical grid → optional season grade → wind shimmer and mist → particles.
4. **Beautify**: depth of field → auto-exposure and dreamy haze measured once per clip (so there is no flicker) → tone and split-tone → god-rays from the brightest region → specular glitter → vignette.
5. **Post**: 8×8 Bayer dither → `NEAREST[r,g,b]` palette lookup (curated ramps plus colours learned from the beautified frames) → nearest-neighbour upscale → `BLEND_MULT` LED dot mask → multi-scale bloom (`BLEND_ADD`) → low-alpha haze.

Everything is computed on a small `float32` grid (for example 120 × 214 for 9:16) with vectorised NumPy. There are no per-pixel Python loops, and masks and text are cached. Font sizes, padding and dot cells scale from the 4K reference, so every resolution has the same composition.

## Limits

- Playback speed depends on your CPU. 4K takes about 40–60 ms per frame, so the live preview is around 17–24 FPS. Exports are not real-time-bound.
- `--video` only loops seamlessly if your clip does.
- A 16:9 clip rendered vertical is centre-cropped. Use `--orientation horizontal` to keep the whole frame.
