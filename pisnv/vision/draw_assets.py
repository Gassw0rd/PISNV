"""
Generate the custom ("own") image assets for the Doodle Jump game.

The "Intelligent Information Processing" course project requires own images
for drawing the game objects.  This script draws a complete texture pack
called "pisnv" and writes it into the game asset tree:

    Assets/Images/Player/Pisnv/Body/{left,right,left_jump,right_jump,shoot,shoot_jump}.png
    Assets/Images/Game_tiles/pisnv.png            (sprite sheet 900x512)
    Assets/Images/Backgrounds/Backgrounds/pisnv.png
    Assets/Images/Backgrounds/Tops/pisnv.png
    Assets/Images/Backgrounds/Bottoms/pisnv.png
    Assets/Images/Projectiles/pisnv.png
    Assets/Images/Animations/Jetpack/pisnv.png
    Assets/Images/Animations/Propeller/pisnv.png

The palette is chosen so that the objects are easy to separate by colour
segmentation:
    * background - light beige,
    * platforms  - green / teal,
    * player     - orange,
    * enemies    - purple / blue,
    * bonuses    - yellow.

Usage:
    python -m pisnv.vision.draw_assets
"""

from pathlib import Path
import math
import random

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
IMG_ROOT = ROOT / "vendor" / "doodle_jump_model" / "Assets" / "Images"

PACK_FOLDER = "Pisnv"   # Assets/Images/Player/<PACK_FOLDER>/Body
PACK_NAME = "pisnv"     # <PACK_NAME>.png in every sprite-sheet folder

# Palette ---------------------------------------------------------------------
BG = (245, 235, 220)
BG_CLOUD = (238, 227, 210)
BG_DOT = (250, 243, 232)

PLAYER_BODY = (255, 122, 40)
PLAYER_DARK = (168, 52, 14)
PLAYER_LIGHT = (255, 196, 138)
EYE_WHITE = (255, 255, 255)
EYE_DARK = (30, 30, 30)

TILE_BODY = (56, 168, 96)
TILE_DARK = (22, 100, 56)
TILE_LIGHT = (150, 228, 158)

MOVING_BODY = (44, 152, 142)
MOVING_DARK = (18, 92, 86)
MOVING_LIGHT = (140, 226, 216)

DISAPPEAR_BODY = (96, 186, 110)
DISAPPEAR_DARK = (30, 110, 60)

ENEMY_BODY = (146, 84, 208)
ENEMY_DARK = (78, 36, 128)
ENEMY_LIGHT = (206, 170, 244)

UFO_BODY = (104, 122, 208)
UFO_DARK = (48, 56, 128)
UFO_LIGHT = (170, 190, 246)
UFO_HIT_BODY = (210, 92, 110)
UFO_HIT_DARK = (110, 32, 48)

HOLE_BODY = (44, 24, 74)
HOLE_DARK = (20, 10, 36)
HOLE_ARC = (130, 90, 190)

BONUS_BODY = (250, 206, 60)
BONUS_DARK = (164, 120, 16)
BONUS_LIGHT = (255, 240, 160)

METAL_BODY = (150, 156, 170)
METAL_DARK = (70, 74, 86)
METAL_LIGHT = (196, 202, 214)


class _Painter:
    """RGBA canvas with supersampling: draw in logical pixels, finish() downsamples."""

    def __init__(self, size, scale=3):
        self.size = size
        self.scale = scale
        self.image = Image.new("RGBA", (size[0] * scale, size[1] * scale), (0, 0, 0, 0))
        self.draw = ImageDraw.Draw(self.image)

    def _box(self, box):
        k = self.scale
        return [int(round(v * k)) for v in box]

    def _pts(self, pts):
        k = self.scale
        return [(int(round(x * k)), int(round(y * k))) for x, y in pts]

    def rect(self, box, radius=0, fill=None, outline=None, width=1):
        self.draw.rounded_rectangle(
            self._box(box), radius=radius * self.scale,
            fill=fill, outline=outline, width=width * self.scale,
        )

    def ellipse(self, box, fill=None, outline=None, width=1):
        self.draw.ellipse(
            self._box(box), fill=fill, outline=outline, width=width * self.scale,
        )

    def polygon(self, pts, fill=None, outline=None):
        self.draw.polygon(self._pts(pts), fill=fill, outline=outline)

    def line(self, pts, fill=None, width=1):
        self.draw.line(self._pts(pts), fill=fill, width=width * self.scale)

    def arc(self, box, start, end, fill=None, width=1):
        self.draw.arc(
            self._box(box), start=start, end=end, fill=fill, width=width * self.scale,
        )

    def finish(self):
        return self.image.resize(self.size, Image.LANCZOS)


# ---------------------------------------------------------------------------
# Player (62x60, right-facing; the left-facing sprites are mirrored)
# ---------------------------------------------------------------------------
def _player(jumping=False, shoot=False):
    p = _Painter((62, 60))

    # feet
    p.ellipse((14, 46, 28, 57), fill=PLAYER_DARK)
    p.ellipse((34, 46, 48, 57), fill=PLAYER_DARK)

    if jumping:
        # raised arms
        p.ellipse((2, 12, 16, 26), fill=PLAYER_BODY, outline=PLAYER_DARK, width=2)
        p.ellipse((46, 12, 60, 26), fill=PLAYER_BODY, outline=PLAYER_DARK, width=2)
        body = (13, 8, 49, 50)
    else:
        # arms down
        p.ellipse((3, 30, 15, 44), fill=PLAYER_BODY, outline=PLAYER_DARK, width=2)
        p.ellipse((47, 30, 59, 44), fill=PLAYER_BODY, outline=PLAYER_DARK, width=2)
        body = (14, 12, 48, 52)

    p.ellipse(body, fill=PLAYER_BODY, outline=PLAYER_DARK, width=2)
    p.ellipse((21, 31, 41, 46), fill=PLAYER_LIGHT)

    # eyes (look right)
    p.ellipse((24, 20, 32, 30), fill=EYE_WHITE, outline=PLAYER_DARK, width=1)
    p.ellipse((34, 20, 42, 30), fill=EYE_WHITE, outline=PLAYER_DARK, width=1)
    p.ellipse((28, 23, 32, 28), fill=EYE_DARK)
    p.ellipse((38, 23, 42, 28), fill=EYE_DARK)

    # smile
    p.line([(27, 37), (32, 40), (37, 37)], fill=PLAYER_DARK, width=2)

    if shoot:
        # cannon
        p.rect((44, 28, 61, 36), radius=3, fill=METAL_BODY, outline=METAL_DARK, width=2)
        p.ellipse((56, 29, 61, 35), fill=BONUS_BODY, outline=BONUS_DARK, width=1)

    return p.finish()


def _flip(img):
    return img.transpose(Image.FLIP_LEFT_RIGHT)


# ---------------------------------------------------------------------------
# Platforms
# ---------------------------------------------------------------------------
def _tile(w, h, body=TILE_BODY, dark=TILE_DARK, light=TILE_LIGHT,
          radius=4, arrows=False, bolts=False, crack=False, stripes=False):
    p = _Painter((w, h))
    p.rect((0, 0, w - 1, h - 1), radius=radius, fill=body, outline=dark, width=2)
    p.rect((3, 2, w - 4, max(4, h // 2)), radius=max(1, radius - 2), fill=light)
    if arrows:
        cy = h // 2
        p.polygon([(8, cy), (13, cy - 4), (13, cy + 4)], fill=dark)
        p.polygon([(w - 9, cy), (w - 14, cy - 4), (w - 14, cy + 4)], fill=dark)
    if bolts:
        p.ellipse((5, h - 12, 11, h - 6), fill=dark)
        p.ellipse((w - 12, h - 12, w - 6, h - 6), fill=dark)
    if stripes:
        for x in range(7, w - 5, 7):
            p.rect((x, 4, x + 2, h - 5), fill=(255, 255, 255, 130))
    if crack:
        p.line([(w * 0.40, 2), (w * 0.50, h / 2), (w * 0.44, h - 3)], fill=dark, width=1)
    return p.finish()


def _broken_pieces(w, h, left_box, right_box):
    p = _Painter((w, h))
    p.rect(left_box, radius=3, fill=TILE_BODY, outline=TILE_DARK, width=2)
    p.rect(right_box, radius=3, fill=TILE_BODY, outline=TILE_DARK, width=2)
    return p.finish()


def _exploding_frame(w, h, stage):
    if stage == 0:
        return _tile(w, h)
    p = _Painter((w, h))
    if stage <= 2:
        p.rect((0, 0, w - 1, h - 1), radius=4, fill=TILE_BODY, outline=TILE_DARK, width=2)
        p.rect((3, 2, w - 4, 6), radius=2, fill=TILE_LIGHT)
        p.line([(w * 0.35, 2), (w * 0.45, h // 2), (w * 0.38, h - 3)], fill=TILE_DARK, width=1)
        p.line([(w * 0.62, 2), (w * 0.56, h // 2), (w * 0.66, h - 3)], fill=TILE_DARK, width=1)
        if stage == 2:
            p.ellipse((w * 0.14, 4, w * 0.26, 11), fill=TILE_LIGHT)
            p.ellipse((w * 0.74, 4, w * 0.86, 11), fill=TILE_LIGHT)
        return p.finish()
    if stage == 3:
        p.rect((0, 1, w * 0.30, h - 2), radius=3, fill=TILE_BODY, outline=TILE_DARK, width=1)
        p.rect((w * 0.36, 0, w * 0.64, h - 1), radius=3, fill=TILE_BODY, outline=TILE_DARK, width=1)
        p.rect((w * 0.70, 2, w - 1, h - 3), radius=3, fill=TILE_BODY, outline=TILE_DARK, width=1)
        return p.finish()
    if stage == 4:
        for box in ((0, 3, w * 0.22, h - 1),
                    (w * 0.28, 1, w * 0.50, h - 4),
                    (w * 0.55, 4, w * 0.76, h - 2),
                    (w * 0.80, 0, w - 1, h - 5)):
            p.rect(box, radius=2, fill=TILE_BODY, outline=TILE_DARK, width=1)
        return p.finish()
    # stages 5..7: flying particles
    rng = random.Random(1000 + stage)
    for _ in range(5 + stage):
        size = rng.uniform(3.0, 5.0)
        x = rng.uniform(1, max(2, w - size - 1))
        y = rng.uniform(1, max(2, h - size - 1))
        p.rect((x, y, x + size, y + size), radius=1,
               fill=TILE_BODY, outline=TILE_DARK, width=1)
    return p.finish()


# ---------------------------------------------------------------------------
# Enemies
# ---------------------------------------------------------------------------
def _monster_terrifier():
    p = _Painter((62, 91))
    p.polygon([(16, 16), (10, 2), (24, 10)], fill=ENEMY_DARK)
    p.polygon([(46, 16), (52, 2), (38, 10)], fill=ENEMY_DARK)
    p.rect((12, 10, 50, 88), radius=18, fill=ENEMY_BODY, outline=ENEMY_DARK, width=2)
    p.ellipse((22, 54, 40, 80), fill=ENEMY_LIGHT)
    p.ellipse((17, 24, 29, 38), fill=EYE_WHITE, outline=ENEMY_DARK, width=1)
    p.ellipse((33, 24, 45, 38), fill=EYE_WHITE, outline=ENEMY_DARK, width=1)
    p.ellipse((22, 29, 27, 35), fill=EYE_DARK)
    p.ellipse((35, 29, 40, 35), fill=EYE_DARK)
    p.rect((20, 44, 42, 52), radius=3, fill=ENEMY_DARK)
    for x in range(22, 41, 5):
        p.polygon([(x, 44), (x + 2, 49), (x + 4, 44)], fill=EYE_WHITE)
    return p.finish()


def _monster_fat():
    p = _Painter((84, 61))
    p.ellipse((2, 8, 82, 60), fill=ENEMY_BODY, outline=ENEMY_DARK, width=2)
    p.ellipse((14, 18, 38, 40), fill=EYE_WHITE, outline=ENEMY_DARK, width=1)
    p.ellipse((46, 18, 70, 40), fill=EYE_WHITE, outline=ENEMY_DARK, width=1)
    p.ellipse((24, 26, 33, 36), fill=EYE_DARK)
    p.ellipse((51, 26, 60, 36), fill=EYE_DARK)
    p.rect((28, 46, 56, 52), radius=3, fill=ENEMY_DARK)
    p.ellipse((10, 42, 22, 54), fill=ENEMY_LIGHT)
    p.ellipse((62, 42, 74, 54), fill=ENEMY_LIGHT)
    return p.finish()


def _monster_bat():
    p = _Painter((77, 45))
    p.polygon([(0, 8), (30, 18), (34, 22), (26, 40), (14, 30), (4, 36)], fill=ENEMY_DARK)
    p.polygon([(76, 8), (46, 18), (42, 22), (50, 40), (62, 30), (72, 36)], fill=ENEMY_DARK)
    p.ellipse((28, 14, 48, 36), fill=ENEMY_BODY, outline=ENEMY_DARK, width=2)
    p.polygon([(30, 16), (32, 6), (38, 14)], fill=ENEMY_BODY)
    p.polygon([(46, 16), (44, 6), (38, 14)], fill=ENEMY_BODY)
    p.ellipse((32, 21, 37, 27), fill=EYE_WHITE)
    p.ellipse((39, 21, 44, 27), fill=EYE_WHITE)
    p.ellipse((34, 23, 36, 26), fill=EYE_DARK)
    p.ellipse((41, 23, 43, 26), fill=EYE_DARK)
    return p.finish()


def _monster_double():
    p = _Painter((80, 53))
    p.ellipse((8, 22, 72, 52), fill=ENEMY_BODY, outline=ENEMY_DARK, width=2)
    p.ellipse((4, 6, 38, 36), fill=ENEMY_BODY, outline=ENEMY_DARK, width=2)
    p.ellipse((42, 6, 76, 36), fill=ENEMY_BODY, outline=ENEMY_DARK, width=2)
    for cx in (16, 54):
        p.ellipse((cx, 14, cx + 10, 24), fill=EYE_WHITE, outline=ENEMY_DARK, width=1)
        p.ellipse((cx + 3, 17, cx + 7, 22), fill=EYE_DARK)
    p.rect((14, 28, 28, 32), radius=2, fill=ENEMY_DARK)
    p.rect((52, 28, 66, 32), radius=2, fill=ENEMY_DARK)
    return p.finish()


def _monster_ball():
    p = _Painter((46, 39))
    p.ellipse((2, 2, 44, 38), fill=ENEMY_BODY, outline=ENEMY_DARK, width=2)
    p.ellipse((10, 12, 20, 24), fill=EYE_WHITE, outline=ENEMY_DARK, width=1)
    p.ellipse((26, 12, 36, 24), fill=EYE_WHITE, outline=ENEMY_DARK, width=1)
    p.ellipse((14, 16, 18, 22), fill=EYE_DARK)
    p.ellipse((28, 16, 32, 22), fill=EYE_DARK)
    p.line([(16, 31), (23, 34), (30, 31)], fill=ENEMY_DARK, width=2)
    return p.finish()


def _ufo(hit=False):
    body = UFO_HIT_BODY if hit else UFO_BODY
    dark = UFO_HIT_DARK if hit else UFO_DARK
    light = (255, 190, 190) if hit else UFO_LIGHT
    p = _Painter((84, 122))
    # beam
    p.polygon([(26, 92), (58, 92), (70, 121), (14, 121)], fill=(255, 240, 150, 90))
    # saucer
    p.ellipse((2, 62, 82, 96), fill=body, outline=dark, width=2)
    p.ellipse((10, 70, 74, 88), fill=light)
    # dome
    p.ellipse((22, 36, 62, 76), fill=light, outline=dark, width=2)
    # lights
    lamp = (255, 120, 120) if hit else BONUS_BODY
    for cx in (14, 28, 42, 56, 70):
        p.ellipse((cx - 3, 78, cx + 3, 84), fill=lamp)
    # antenna
    p.line([(42, 36), (42, 26)], fill=dark, width=2)
    p.ellipse((38, 20, 46, 28), fill=light, outline=dark, width=1)
    return p.finish()


def _blackhole():
    p = _Painter((67, 65))
    p.ellipse((2, 2, 64, 62), fill=HOLE_BODY, outline=HOLE_DARK, width=3)
    for r, start, end in ((24, 0, 120), (24, 180, 300), (16, 60, 180),
                          (16, 240, 360), (8, 0, 90)):
        p.arc((33 - r, 32 - r, 33 + r, 32 + r), start, end, fill=HOLE_ARC, width=2)
    return p.finish()


# ---------------------------------------------------------------------------
# Bonuses
# ---------------------------------------------------------------------------
def _spring(w, h, coils):
    p = _Painter((w, h))
    n = coils * 2
    pts = []
    for i in range(n + 1):
        t = i / n
        y = 4 + (h - 8) * t
        x = 4 if i % 2 == 0 else w - 5
        pts.append((x, y))
    p.line(pts, fill=BONUS_DARK, width=4)
    p.line(pts, fill=BONUS_BODY, width=2)
    p.rect((1, 0, w - 2, 4), radius=2, fill=BONUS_BODY, outline=BONUS_DARK, width=1)
    p.rect((1, h - 5, w - 2, h - 1), radius=2, fill=BONUS_BODY, outline=BONUS_DARK, width=1)
    return p.finish()


def _trampoline(w, h, sag):
    p = _Painter((w, h))
    p.line([(6, h - 7), (5, h - 1)], fill=BONUS_DARK, width=2)
    p.line([(w - 7, h - 7), (w - 6, h - 1)], fill=BONUS_DARK, width=2)
    p.ellipse((2, sag, w - 3, sag + 8), fill=BONUS_BODY, outline=BONUS_DARK, width=2)
    p.ellipse((7, sag + 2, w - 8, sag + 6), fill=BONUS_LIGHT)
    return p.finish()


def _spring_shoe(w, h, squash=0, shoot=False):
    p = _Painter((w, h))
    top = 3 + squash
    p.line([(10, top), (14, top - 2), (10, max(1, top - 4))], fill=BONUS_DARK, width=2)
    p.rect((7, top, 17, h - 5), radius=3, fill=BONUS_BODY, outline=BONUS_DARK, width=2)
    p.ellipse((4, h - 12, w - 3, h - 2), fill=BONUS_BODY, outline=BONUS_DARK, width=2)
    p.rect((5, h - 5, w - 4, h - 2), radius=1, fill=BONUS_DARK)
    if shoot:
        p.ellipse((17, 7, 25, 14), fill=BONUS_LIGHT)
    return p.finish()


def _projectile():
    p = _Painter((13, 11))
    p.ellipse((0, 0, 12, 10), fill=BONUS_BODY, outline=BONUS_DARK, width=1)
    p.ellipse((3, 2, 7, 5), fill=BONUS_LIGHT)
    return p.finish()


# ---------------------------------------------------------------------------
# Animations
# ---------------------------------------------------------------------------
def _rocket(flame_len, flame_shift=0):
    flame_len = min(flame_len, 22)
    p = _Painter((32, 62))
    if flame_len > 0:
        p.polygon([(12, 38), (20, 38), (16 + flame_shift, 38 + flame_len)],
                  fill=(255, 150, 30))
        p.polygon([(14, 38), (18, 38), (16 + flame_shift * 0.5, 38 + flame_len * 0.6)],
                  fill=(255, 236, 120))
    p.polygon([(10, 30), (4, 42), (10, 42)], fill=METAL_DARK)
    p.polygon([(22, 30), (28, 42), (22, 42)], fill=METAL_DARK)
    p.rect((10, 10, 22, 42), radius=4, fill=METAL_BODY, outline=METAL_DARK, width=2)
    p.polygon([(10, 12), (16, 2), (22, 12)], fill=METAL_LIGHT, outline=METAL_DARK)
    p.ellipse((13, 18, 19, 24), fill=(120, 200, 255), outline=(40, 90, 140), width=1)
    return p.finish()


def _jetpack_sheet():
    sheet = Image.new("RGBA", (128, 192), (0, 0, 0, 0))
    frames = [
        ((0, 0), 22, -2), ((32, 0), 18, 1), ((64, 0), 12, 2), ((96, 0), 20, 0),
        ((0, 64), 22, 2), ((32, 64), 16, -1), ((64, 64), 10, 1), ((96, 64), 20, -2),
        ((0, 128), 14, 1), ((32, 128), 6, 0),   # last frame = DEFAULT_ROCKET
    ]
    for (x, y), flame_len, shift in frames:
        sheet.paste(_rocket(flame_len, shift), (x, y))
    return sheet


def _rot_rect(cx, cy, length, width, angle_deg):
    a = math.radians(angle_deg)
    dx, dy = math.cos(a), math.sin(a)
    px, py = -dy, dx
    hl, hw = length / 2.0, width / 2.0
    return [
        (cx - dx * hl - px * hw, cy - dy * hl - py * hw),
        (cx + dx * hl - px * hw, cy + dy * hl - py * hw),
        (cx + dx * hl + px * hw, cy + dy * hl + py * hw),
        (cx - dx * hl + px * hw, cy - dy * hl + py * hw),
    ]


def _propeller(angle_deg):
    p = _Painter((32, 32))
    p.rect((15, 14, 17, 31), fill=(120, 90, 60), outline=(70, 50, 30), width=1)
    for a in (angle_deg, angle_deg + 90):
        p.polygon(_rot_rect(16, 14, 24, 5, a), fill=(90, 170, 230), outline=(40, 90, 140))
    p.ellipse((14, 12, 18, 16), fill=(40, 90, 140))
    return p.finish()


def _propeller_sheet():
    sheet = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    for i, (x, y) in enumerate(((0, 0), (32, 0), (0, 32), (32, 32))):
        sheet.paste(_propeller(i * 45), (x, y))
    return sheet


# ---------------------------------------------------------------------------
# Backgrounds
# ---------------------------------------------------------------------------
def _background(size=(640, 1024)):
    img = Image.new("RGB", size, BG)
    d = ImageDraw.Draw(img)
    rng = random.Random(7)
    for _ in range(22):
        cx = rng.randint(0, size[0])
        cy = rng.randint(0, size[1])
        rx = rng.randint(45, 95)
        ry = rng.randint(14, 26)
        d.ellipse((cx - rx, cy - ry, cx + rx, cy + ry), fill=BG_CLOUD)
    for _ in range(140):
        cx = rng.randint(0, size[0])
        cy = rng.randint(0, size[1])
        r = rng.randint(1, 3)
        d.ellipse((cx - r, cy - r, cx + r, cy + r), fill=BG_DOT)
    return img


def _top(size=(1024, 92)):
    w, h = size
    arr = np.zeros((h, w, 4), dtype=np.uint8)
    arr[..., 0] = 120
    arr[..., 1] = 104
    arr[..., 2] = 84
    alpha = (70 * (1.0 - np.linspace(0.0, 1.0, h)) ** 2).astype(np.uint8)
    arr[..., 3] = alpha[:, None]
    img = Image.fromarray(arr)
    d = ImageDraw.Draw(img)
    d.rectangle((0, 0, w, 5), fill=(120, 104, 84, 150))
    return img


def _bottom(size=(640, 208)):
    w, h = size
    img = Image.new("RGBA", size, (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    pts = [(0, h)]
    for x in range(0, w + 1, 16):
        y = 64 + int(10 * math.sin(x / 42.0)) + int(5 * math.sin(x / 17.0))
        pts.append((x, y))
    pts.append((w, h))
    d.polygon(pts, fill=(198, 172, 138, 255))
    rng = random.Random(11)
    for _ in range(30):
        cx = rng.randint(0, w)
        cy = rng.randint(90, h - 10)
        r = rng.randint(4, 12)
        d.ellipse((cx - r, cy - r // 2, cx + r, cy + r // 2), fill=(184, 158, 124, 255))
    return img


# ---------------------------------------------------------------------------
# Sprite sheet (900x512) - rectangles match the subsurface() calls in the game
# ---------------------------------------------------------------------------
SHEET_RECTS = {
    "default": (1, 1, 57, 15),
    "moving": (2, 19, 58, 17),
    "disappearing": (1, 55, 57, 15),
    "broken": (1, 73, 60, 15),
    "broken1": (0, 90, 62, 20),
    "broken2": (0, 116, 62, 27),
    "broken3": (0, 148, 62, 32),
    "shifting": (1, 184, 57, 15),
    "exploding": (1, 184, 57, 15),   # shared with "shifting", as in the original sheet
    "exploding1": (1, 202, 57, 15),
    "exploding2": (1, 220, 57, 15),
    "exploding3": (1, 238, 57, 15),
    "exploding4": (1, 256, 57, 15),
    "exploding5": (1, 274, 58, 18),
    "exploding6": (1, 293, 61, 27),
    "exploding7": (1, 321, 61, 28),
    "monster_terrifier": (0, 421, 62, 91),
    "monster_fat": (0, 357, 84, 61),
    "monster_bat": (148, 0, 77, 45),
    "monster_double": (63, 183, 80, 53),
    "monster_ball": (149, 263, 46, 39),
    "ufo": (428, 208, 84, 122),
    "ufo_hit": (428, 83, 84, 122),
    "blackhole": (233, 51, 67, 65),
    "spring": (404, 99, 17, 12),
    "spring_expanded": (404, 115, 17, 28),
    "trampoline1": (188, 98, 36, 14),
    "trampoline2": (474, 53, 36, 14),
    "trampoline3": (149, 94, 36, 18),
    "spring_shoes": (301, 205, 27, 21),
    "spring_shoes_compressed": (301, 237, 27, 21),
    "spring_shoes_shoot": (590, 214, 27, 20),
    "spring_shoes_shoot_compressed": (589, 241, 27, 21),
    "moveable": (150, 305, 80, 35),
}


def build_tile_sheet():
    sheet = Image.new("RGBA", (900, 512), (0, 0, 0, 0))
    shifting = _tile(57, 15, arrows=True)
    images = {
        "default": _tile(57, 15),
        "moving": _tile(58, 17, body=MOVING_BODY, dark=MOVING_DARK,
                        light=MOVING_LIGHT, radius=5, arrows=True),
        "disappearing": _tile(57, 15, body=DISAPPEAR_BODY,
                              dark=DISAPPEAR_DARK, stripes=True),
        "broken": _tile(60, 15, crack=True),
        "broken1": _broken_pieces(62, 20, (0, 1, 28, 19), (34, 1, 62, 19)),
        "broken2": _broken_pieces(62, 27, (0, 7, 25, 26), (37, 5, 62, 24)),
        "broken3": _broken_pieces(62, 32, (0, 13, 21, 31), (41, 15, 62, 31)),
        "shifting": shifting,
        "exploding": shifting,
        "exploding1": _exploding_frame(57, 15, 1),
        "exploding2": _exploding_frame(57, 15, 2),
        "exploding3": _exploding_frame(57, 15, 3),
        "exploding4": _exploding_frame(57, 15, 4),
        "exploding5": _exploding_frame(58, 18, 5),
        "exploding6": _exploding_frame(61, 27, 6),
        "exploding7": _exploding_frame(61, 28, 7),
        "monster_terrifier": _monster_terrifier(),
        "monster_fat": _monster_fat(),
        "monster_bat": _monster_bat(),
        "monster_double": _monster_double(),
        "monster_ball": _monster_ball(),
        "ufo": _ufo(False),
        "ufo_hit": _ufo(True),
        "blackhole": _blackhole(),
        "spring": _spring(17, 12, 1),
        "spring_expanded": _spring(17, 28, 4),
        "trampoline1": _trampoline(36, 14, 1),
        "trampoline2": _trampoline(36, 14, 0),
        "trampoline3": _trampoline(36, 18, 4),
        "spring_shoes": _spring_shoe(27, 21, 0, False),
        "spring_shoes_compressed": _spring_shoe(27, 21, 1, False),
        "spring_shoes_shoot": _spring_shoe(27, 20, 0, True),
        "spring_shoes_shoot_compressed": _spring_shoe(27, 21, 1, True),
        "moveable": _tile(80, 35, body=MOVING_BODY, dark=MOVING_DARK,
                          light=MOVING_LIGHT, radius=6, arrows=True, bolts=True),
    }
    for name, img in images.items():
        x, y, w, h = SHEET_RECTS[name]
        if img.size != (w, h):
            raise ValueError(f"{name}: expected {(w, h)}, got {img.size}")
        sheet.paste(img, (x, y))
    return sheet


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def generate(out_root=IMG_ROOT):
    out = Path(out_root)

    # Player sprites
    body_dir = out / "Player" / PACK_FOLDER / "Body"
    body_dir.mkdir(parents=True, exist_ok=True)
    right = _player(False, False)
    right_jump = _player(True, False)
    for name, img in {
        "right.png": right,
        "left.png": _flip(right),
        "right_jump.png": right_jump,
        "left_jump.png": _flip(right_jump),
        "shoot.png": _player(False, True),
        "shoot_jump.png": _player(True, True),
    }.items():
        img.save(body_dir / name)

    # Sprite sheet: tiles, enemies, bonuses
    sheet_path = out / "Game_tiles" / f"{PACK_NAME}.png"
    sheet_path.parent.mkdir(parents=True, exist_ok=True)
    build_tile_sheet().save(sheet_path)

    # Backgrounds
    for sub, img in (("Backgrounds", _background()), ("Tops", _top()),
                     ("Bottoms", _bottom())):
        d = out / "Backgrounds" / sub
        d.mkdir(parents=True, exist_ok=True)
        img.save(d / f"{PACK_NAME}.png")

    # Projectile and animations
    for sub, img in (("Projectiles", _projectile()),
                     ("Animations/Jetpack", _jetpack_sheet()),
                     ("Animations/Propeller", _propeller_sheet())):
        d = out / sub
        d.mkdir(parents=True, exist_ok=True)
        img.save(d / f"{PACK_NAME}.png")

    return out


def main():
    out = generate()
    print(f"Texture pack '{PACK_NAME}' written to {out}")


if __name__ == "__main__":
    main()
