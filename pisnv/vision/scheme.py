"""
Block diagram of the image -> state pipeline for the report.

Builds experiments/vision/01_scheme.png: a vertical flow chart of the
algorithm (frame -> lighting -> blur -> segmentation -> morphology ->
connected components -> features -> state) with the key parameters.

Usage:
    python -m pisnv.vision.scheme
"""

import os

from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT = os.path.join(ROOT, "experiments", "vision", "01_scheme.png")

BG = (250, 250, 252)
BOX = (232, 240, 252)
BOX_BORDER = (60, 90, 150)
TEXT = (25, 28, 34)
MUTED = (90, 96, 110)
ARROW = (60, 90, 150)
ACCENT = (44, 120, 80)


def _font(size, bold=False):
    name = "arialbd.ttf" if bold else "arial.ttf"
    try:
        return ImageFont.truetype(name, size)
    except Exception:
        return ImageFont.load_default()


STEPS = [
    ("Кадр игры (RGB, HxWx3)", "рендер 640x900 -> 128x180 (рабочий размер)"),
    ("Эффект освещённости (виньетка)", "I' = I * (1 - s * r2), s = 0.45"),
    ("Фильтр Гаусса 3x3", "ядро [1 2 1]/4, сепарабельная свёртка"),
    ("Цветовая сегментация", "зелёный канал: платформы; красный: игрок"),
    ("Математическая морфология", "платформы: 1x3 opening+closing; игрок: 3x3"),
    ("Связные компоненты (4-связность)", "разметка, площадь, bbox, центроид"),
    ("Извлечение признаков", "центроид игрока, центроиды платформ"),
    ("Дискретизация состояния", "(dx_up, dy_up, dx_down, dy_down, falling)"),
]

W = 1080
BOX_W = 560
BOX_H = 66
GAP = 34
TOP = 70
LEFT = 60
PARAM_X = LEFT + BOX_W + 50

H = TOP + len(STEPS) * (BOX_H + GAP) + 30

img = Image.new("RGB", (W, H), BG)
d = ImageDraw.Draw(img)

d.text((LEFT, 22), "Алгоритм преобразования изображения в состояние среды",
       fill=TEXT, font=_font(26, bold=True))

for i, (title, param) in enumerate(STEPS):
    y = TOP + i * (BOX_H + GAP)
    d.rounded_rectangle([LEFT, y, LEFT + BOX_W, y + BOX_H],
                        radius=12, fill=BOX, outline=BOX_BORDER, width=2)
    d.text((LEFT + 18, y + 9), title, fill=TEXT, font=_font(20, bold=True))
    d.text((LEFT + 18, y + 38), param, fill=MUTED, font=_font(15))
    # step number badge
    d.ellipse([LEFT + BOX_W - 40, y + 12, LEFT + BOX_W - 12, y + 40],
              fill=BOX_BORDER)
    num = str(i + 1)
    tw = d.textlength(num, font=_font(18, bold=True))
    d.text((LEFT + BOX_W - 26 - tw / 2, y + 15), num, fill=(255, 255, 255),
           font=_font(18, bold=True))
    # arrow to the next box
    if i + 1 < len(STEPS):
        cx = LEFT + BOX_W // 2
        y0 = y + BOX_H
        y1 = y0 + GAP
        d.line([cx, y0, cx, y1 - 8], fill=ARROW, width=4)
        d.polygon([(cx - 9, y1 - 12), (cx + 9, y1 - 12), (cx, y1)], fill=ARROW)

# side note: output
y_last = TOP + (len(STEPS) - 1) * (BOX_H + GAP)
d.text((PARAM_X, y_last + 14), "bytes из 5 байт", fill=ACCENT, font=_font(18, bold=True))
d.text((PARAM_X, y_last + 42), "(ключ Q-таблицы)", fill=ACCENT, font=_font(15))

img.save(OUT)
print("Saved ->", OUT)
