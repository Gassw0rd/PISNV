"""
Demonstration of the image -> state pipeline on a real game frame.

Runs the game with the own "pisnv" texture pack, grabs a full-size frame
(640x900), passes it through the pipeline and saves every intermediate
result for the report:

    00_frame.png        - original frame
    01_lighting.png     - after the own lighting (vignette) effect
    02_blur.png         - after the 3x3 Gaussian filter
    03_segmentation.png - colour segmentation (raw masks)
    04_morphology.png   - masks after opening + closing
    05_components.png   - connected components and extracted centroids
    06_state.txt        - features and quantised state
    stages.png          - 2x3 collage of the stages

Usage:
    python -m pisnv.vision.demo [--seed 1] [--steps 30] [--out experiments/vision]
"""

import argparse
import json
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from pisnv.env import DoodleEnv
from pisnv.vision.pipeline import VisionPipeline

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT_DIR = os.path.join(ROOT, "experiments", "vision")

PLATFORM_COLOR = (0, 190, 90)
PLAYER_COLOR = (255, 130, 30)
BG_COLOR = (28, 30, 36)
COMPONENT_PLATFORM = (90, 170, 255)
COMPONENT_PLAYER = (255, 70, 70)


def _font(size=18):
    for name in ("arial.ttf", "DejaVuSans.ttf", "segoeui.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except Exception:
            continue
    return ImageFont.load_default()


def _mask_to_rgb(platform_mask, player_mask):
    """Colour visualisation of the two masks."""
    h, w = platform_mask.shape
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[:] = BG_COLOR
    img[platform_mask] = PLATFORM_COLOR
    img[player_mask] = PLAYER_COLOR
    return img


def _draw_components(frame, analysis):
    """Draw component bounding boxes and centroids on the frame."""
    img = Image.fromarray(frame.copy())
    d = ImageDraw.Draw(img)

    for comp in analysis.platform_components:
        if (comp.cx, comp.cy) in analysis.platforms:
            d.rectangle([comp.x0, comp.y0, comp.x1, comp.y1],
                        outline=COMPONENT_PLATFORM, width=2)
            d.ellipse([comp.cx - 4, comp.cy - 4, comp.cx + 4, comp.cy + 4],
                      fill=COMPONENT_PLATFORM)

    if analysis.player_xy is not None:
        px, py = analysis.player_xy
        # find the component that produced the selected centroid
        best = min(analysis.player_components,
                   key=lambda c: (c.cx - px) ** 2 + (c.cy - py) ** 2)
        d.rectangle([best.x0, best.y0, best.x1, best.y1],
                    outline=COMPONENT_PLAYER, width=3)
        d.ellipse([px - 6, py - 6, px + 6, py + 6], outline=COMPONENT_PLAYER, width=2)
    return img


def _collage(images, labels, cols=3, thumb_w=420):
    """Build a labelled 2x3 collage (RGB images)."""
    thumbs = []
    for img, label in zip(images, labels):
        im = Image.fromarray(img) if isinstance(img, np.ndarray) else img
        ratio = thumb_w / im.width
        im = im.resize((thumb_w, int(im.height * ratio)), Image.LANCZOS)
        thumbs.append((im, label))

    cell_h = max(im.height for im, _ in thumbs) + 34
    rows = (len(thumbs) + cols - 1) // cols
    canvas = Image.new("RGB", (cols * thumb_w, rows * cell_h), (16, 18, 22))
    d = ImageDraw.Draw(canvas)
    font = _font(18)
    for i, (im, label) in enumerate(thumbs):
        r, c = divmod(i, cols)
        x, y = c * thumb_w, r * cell_h
        canvas.paste(im, (x, y + 28))
        d.text((x + 8, y + 4), label, fill=(235, 238, 242), font=font)
    return canvas


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--out", default=OUT_DIR)
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)

    env = DoodleEnv(
        obs_type="internal",
        headless=True,
        fast_render=False,
        texture="pisnv",
    )
    env.reset(seed=args.seed)
    for step in range(args.steps):
        # gentle left/right movement so the player is away from the start
        action = 2 if (step // 15) % 2 == 0 else 1
        _, _, done, _ = env.step(action)
        if done:
            env.reset(seed=args.seed + step)
    frame = env.render()
    env.close()

    pipeline = VisionPipeline()
    analysis = pipeline.analyze(frame)

    # raw masks (before morphology) for the report
    raw_green, raw_warm = analysis.raw_platform_mask, analysis.raw_player_mask

    def save(name, arr):
        Image.fromarray(arr).save(os.path.join(args.out, name))

    save("00_frame.png", frame)
    save("01_lighting.png", analysis.lit)
    save("02_blur.png", analysis.blurred)
    save("03_segmentation.png", _mask_to_rgb(raw_green, raw_warm))
    save("04_morphology.png", _mask_to_rgb(analysis.platform_mask, analysis.player_mask))
    comp_img = _draw_components(frame, analysis)
    comp_img.save(os.path.join(args.out, "05_components.png"))

    # quantised state, same layout as ImageStateEncoder
    state = None
    if analysis.player_xy is not None:
        from pisnv.env.state_encoders import ImageStateEncoder
        enc = ImageStateEncoder()
        state = list(enc.encode(frame))

    info = {
        "frame_size": [int(frame.shape[1]), int(frame.shape[0])],
        "player_xy": None if analysis.player_xy is None else
                     [round(float(v), 2) for v in analysis.player_xy],
        "platforms": [[round(float(x), 2), round(float(y), 2)]
                      for x, y in analysis.platforms],
        "state_bytes": state,
        "n_platform_components": len(analysis.platform_components),
        "n_player_components": len(analysis.player_components),
    }
    with open(os.path.join(args.out, "06_state.txt"), "w", encoding="utf-8") as fh:
        json.dump(info, fh, ensure_ascii=False, indent=2)

    collage = _collage(
        [frame, analysis.lit, analysis.blurred,
         _mask_to_rgb(raw_green, raw_warm),
         _mask_to_rgb(analysis.platform_mask, analysis.player_mask),
         np.array(comp_img)],
        ["0. Исходный кадр (640x900)",
         "1. Эффект освещённости (виньетка)",
         "2. Фильтр Гаусса 3x3",
         "3. Сегментация по цвету (HSV-пороги)",
         "4. Морфология: opening + closing",
         "5. Связные компоненты и центроиды"],
        cols=3,
    )
    collage.save(os.path.join(args.out, "stages.png"))

    print("Saved stages ->", args.out)
    print("player_xy:", info["player_xy"], "platforms:", len(info["platforms"]))
    print("state:", state)


if __name__ == "__main__":
    main()
