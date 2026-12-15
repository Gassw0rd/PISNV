"""
State encoders used by the tabular Q-learning agents.

Two families of states are defined:

* InternalStateEncoder  - state from the game's internal variables
  (player position/velocity and the nearest platforms), manually discretised
  into bins. Used by agent #1 (tabular Q-learning on internal state).

* ImageStateEncoder     - state from a screenshot of the game. The real
  conversion method is described in the "Intelligent Information Processing"
  course project; the implementation below is a TEMPORARY PLACEHOLDER that
  keeps the interface (frame -> hashable state) so the method can be swapped
  in later without touching the agents or the training loop.

  Placeholder algorithm (segmentation by colour + connected components):
    1. background  - light beige pixels, everything else is foreground;
    2. platforms   - foreground components whose pixels are green-dominant;
    3. player      - the remaining foreground component (excluding the HUD
                     strip at the top of the frame);
    4. state       - player column + offsets to the two nearest platforms
                     above the player, quantised into bins.
"""

from collections import deque, namedtuple

import numpy as np

# Tile type classes grouped into 3 categories:
#   0 - stable (Tile)
#   1 - moving / shifting (MovingTile, ShiftingTile, MoveableTile)
#   2 - breakable / disappearing (BrokenTile, DisappearingTile, ExplodingTile)
_TILE_CLASSES = {
    "Tile": 0,
    "MovingTile": 1,
    "ShiftingTile": 1,
    "MoveableTile": 1,
    "BrokenTile": 2,
    "DisappearingTile": 2,
    "ExplodingTile": 2,
}

SCREEN_WIDTH = 640
SCREEN_HEIGHT = 900
CENTER_Y = SCREEN_HEIGHT // 2

InternalConfig = namedtuple(
    "InternalConfig",
    "n_platforms x_bins vy_bins dx_bins dy_bins vy_min vy_max dy_max",
)


def _clip_bin(value, lo, hi, n_bins):
    if hi <= lo:
        return 0
    idx = int((value - lo) / (hi - lo) * n_bins)
    if idx < 0:
        return 0
    if idx >= n_bins:
        return n_bins - 1
    return idx


class InternalStateEncoder:
    """
    Manual discretisation of the internal game variables into a small tuple.

    State tuple:
        (dx_up, dy_up, dx_down, dy_down, falling)

    `up`   - the nearest platform above the player (the jump target),
    `down` - the nearest platform below the player (the landing target while
             falling). Both are required: without the landing platform the
             agent cannot learn where to steer during a fall.

    dx is clipped to [-320, 320] px and dy to [0, dy_max] px.
    """

    def __init__(
        self,
        dx_bins=24,
        dy_bins=6,
        dy_max=500.0,
    ):
        self.dx_bins = int(dx_bins)
        self.dy_bins = int(dy_bins)
        self.dy_max = float(dy_max)

    def reset(self):
        pass

    def encode(self, game):
        player = game.player
        px = player.rect.centerx
        py = player.rect.centery
        falling = 1 if player.falling else 0

        above = [t for t in game.platforms if t.rect.centery < py]
        below = [t for t in game.platforms if t.rect.centery >= py]
        up = min(above, key=lambda t: py - t.rect.centery, default=None)
        down = min(below, key=lambda t: t.rect.centery - py, default=None)

        state = []
        for tile in (up, down):
            if tile is None:
                state.extend((self.dx_bins // 2, self.dy_bins - 1))
                continue
            dx = tile.rect.centerx - px
            dy = abs(tile.rect.centery - py)
            state.append(_clip_bin(dx, -SCREEN_WIDTH / 2, SCREEN_WIDTH / 2, self.dx_bins))
            state.append(_clip_bin(dy, 0.0, self.dy_max, self.dy_bins))

        state.append(falling)
        return tuple(state)


class ImageStateEncoder:
    """
    TEMPORARY PLACEHOLDER for the image -> state conversion.

    Input:  frame (H x W x 3, uint8) - a downscaled screenshot of the game.
    Output: bytes object (hashable, usable as a Q-table key).

    Placeholder algorithm (segmentation by colour + connected components):
      1. background  - light beige pixels, everything else is foreground;
      2. platforms   - foreground components whose pixels are green-dominant;
      3. player      - the remaining foreground component (excluding the HUD
                       strip at the top of the frame);
      4. state       - offsets to the nearest platform above and below the
                       player, quantised into bins (same layout as the
                       internal encoder, minus the `falling` flag).

    Replace this class with the method from the "Intelligent Information
    Processing" course project; the only requirement is that encode(frame)
    returns a hashable object.
    """

    def __init__(self, dx_bins=24, dy_bins=6):
        self.dx_bins = int(dx_bins)
        self.dy_bins = int(dy_bins)
        self._prev_y = None
        self._falling = 0

    def reset(self):
        self._prev_y = None
        self._falling = 0

    # ------------------------------------------------------------------
    # Segmentation helpers
    # ------------------------------------------------------------------
    def _segment(self, frame):
        """
        Vectorised colour segmentation (no Python-level pixel loops).

        Returns (player_xy, [platform_xy, ...]) in frame coordinates.

        The frame is split by colour:
          * light beige          -> background,
          * green-dominant       -> platforms,
          * yellow / dark        -> the player (HUD strip is excluded).
        Platforms are found by grouping green pixels into horizontal bars
        (consecutive rows with green pixels), which is much cheaper than a
        full connected-components pass and matches the shape of the tiles.
        """
        frame = frame.astype(np.int16)
        r, g, b = frame[..., 0], frame[..., 1], frame[..., 2]

        background = (r > 195) & (g > 190) & (b > 175)
        green = (~background) & (g > r + 10) & (g > b + 10)
        bluish = (b > r + 10)

        h, w = green.shape
        hud_height = max(2, h // 10)

        # Platforms: group rows that contain green pixels into bars.
        row_has_green = green.sum(axis=1) >= 2
        platforms = []
        y = hud_height
        while y < h:
            if not row_has_green[y]:
                y += 1
                continue
            y_start = y
            while y < h and row_has_green[y]:
                y += 1
            rows = slice(y_start, y)
            xs = np.flatnonzero(green[rows].any(axis=0))
            if xs.size:
                platforms.append((float(xs.mean()), float((y_start + y - 1) / 2.0)))

        # Player: non-background, non-green, non-bluish pixels below the HUD.
        player_mask = (~background) & (~green) & (~bluish)
        player_mask[:hud_height, :] = False
        ys, xs = np.nonzero(player_mask)
        if xs.size >= 4:
            player_xy = (float(xs.mean()), float(ys.mean()))
        else:
            player_xy = (w / 2.0, h / 2.0)
        return player_xy, platforms

    # ------------------------------------------------------------------
    # Encoder
    # ------------------------------------------------------------------
    def encode(self, frame):
        h, w = frame.shape[0], frame.shape[1]
        (px, py), platforms = self._segment(frame)

        # The frame has no velocity, so the movement direction is estimated
        # from the player's vertical displacement between consecutive frames.
        if self._prev_y is not None:
            self._falling = 1 if py > self._prev_y + 0.5 else 0
        self._prev_y = py

        above = [(x, y) for x, y in platforms if y < py]
        below = [(x, y) for x, y in platforms if y >= py]
        up = max(above, key=lambda p: p[1], default=None)
        down = min(below, key=lambda p: p[1], default=None)

        state = []
        for point in (up, down):
            if point is None:
                state.extend((self.dx_bins // 2, self.dy_bins - 1))
                continue
            x, y = point
            state.append(_clip_bin(x - px, -w / 2.0, w / 2.0, self.dx_bins))
            state.append(_clip_bin(abs(y - py), 0.0, float(h), self.dy_bins))

        state.append(self._falling)
        return bytes(state)
