"""
Preview of the own image assets for the report.

Builds experiments/vision/00_assets.png: the player sprites, the sprite
sheet (platforms, enemies, bonuses) and the background, all in one figure.

Usage:
    python -m pisnv.vision.assets_preview
"""

import os

from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
IMG = os.path.join(ROOT, "vendor", "doodle_jump_model", "Assets", "Images")
OUT = os.path.join(ROOT, "experiments", "vision", "00_assets.png")

BG = (30, 32, 38)
TEXT = (235, 238, 242)
MUTED = (160, 166, 178)


def _font(size):
    for name in ("arial.ttf", "DejaVuSans.ttf", "segoeui.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except Exception:
            continue
    return ImageFont.load_default()


def main():
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    font = _font(18)

    body = os.path.join(IMG, "Player", "Pisnv", "Body")
    player_names = ["right.png", "right_jump.png", "left.png", "shoot.png"]
    players = [Image.open(os.path.join(body, n)).convert("RGBA") for n in player_names]

    sheet = Image.open(os.path.join(IMG, "Game_tiles", "pisnv.png")).convert("RGBA")
    bg = Image.open(os.path.join(IMG, "Backgrounds", "Backgrounds", "pisnv.png")).convert("RGB")

    W, H = 1400, 940
    canvas = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(canvas)

    d.text((20, 14), "Свои изображения (набор текстур pisnv)", fill=TEXT, font=_font(24))

    # --- player sprites (top-left)
    x, y = 20, 66
    d.text((x, y), "Спрайты игрока (62x60):", fill=TEXT, font=font)
    y += 34
    for i, im in enumerate(players):
        canvas.paste(im, (x + i * 78, y), im)
    d.text((x, y + 70), "right / right_jump / left / shoot", fill=MUTED, font=_font(14))

    # --- sprite sheet (top-right), shown at 0.8 scale
    sx, sy = 380, 66
    d.text((sx, sy), "Спрайт-лист платформ, врагов и бонусов (900x512):",
           fill=TEXT, font=font)
    sheet_view = sheet.resize((720, 410), Image.LANCZOS)
    canvas.paste(sheet_view, (sx, sy + 34), sheet_view)

    # --- background (bottom-left), shown at 1:2
    bx, by = 20, 470
    d.text((bx, by), "Фон 640x1024 (показан 1:2):", fill=TEXT, font=font)
    bg_small = bg.resize((320, 512), Image.LANCZOS)
    canvas.paste(bg_small, (bx, by + 34))

    # --- bottom strip and top strip (bottom-right)
    tx, ty = 380, 530
    d.text((tx, ty), "Верхняя полоса (Tops, 640x92):", fill=TEXT, font=font)
    top = Image.open(os.path.join(IMG, "Backgrounds", "Tops", "pisnv.png")).convert("RGBA")
    top_view = top.crop((0, 0, 640, 92)).resize((480, 69), Image.LANCZOS)
    canvas.paste(top_view, (tx, ty + 30), top_view)

    ty2 = ty + 130
    d.text((tx, ty2), "Нижняя полоса (Bottoms, 640x208):", fill=TEXT, font=font)
    bottom = Image.open(os.path.join(IMG, "Backgrounds", "Bottoms", "pisnv.png")).convert("RGBA")
    bottom_view = bottom.resize((480, 156), Image.LANCZOS)
    canvas.paste(bottom_view, (tx, ty2 + 30), bottom_view)

    canvas.save(OUT)
    print("Saved ->", OUT)


if __name__ == "__main__":
    main()
