"""
State encoders used by the tabular Q-learning agents.

Two families of states are defined:

* InternalStateEncoder  - state from the game's internal variables
  (player position/velocity and the nearest platforms), manually discretised
  into bins. Used by agent #1 (tabular Q-learning on internal state).

* ImageStateEncoder     - state from a screenshot of the game. The frame is
  converted into features by the image processing pipeline from the
  "Intelligent Information Processing" task (pisnv.vision.pipeline):
  lighting effect -> Gaussian blur -> HSV segmentation -> morphology ->
  connected components -> player/platform centroids -> quantised state.
"""

from collections import deque, namedtuple

import numpy as np

from pisnv.vision.pipeline import VisionPipeline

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
    Frame -> environment state using the image processing pipeline from the
    "Intelligent Information Processing" task (pisnv.vision.pipeline).

    Input:  frame (H x W x 3, uint8) - a screenshot of the game.
    Output: bytes object (hashable, usable as a Q-table key).

    Algorithm:
      1. lighting effect  - own vignette applied to the frame;
      2. Gaussian blur    - 3x3 separable filter;
      3. colour segm.     - dominant-channel thresholds (equivalent to HSV
                            hue/saturation thresholds);
      4. segmentation     - green/teal platforms, warm-coloured player;
      5. morphology       - opening (noise removal) + closing (hole filling):
                            1x3 for the thin platforms, 3x3 for the player;
      6. components       - 4-connected components, filtered by area/shape;
      7. features         - player centroid + platform centroids;
      8. state            - offsets to the nearest platform above and below
                            the player, quantised into bins (same layout as
                            the internal encoder, plus the `falling` flag).

    The `falling` flag is estimated from the vertical displacement of the
    player *relative to the platforms*: the camera follows the player, so its
    absolute position on the screen stays almost constant (the player is
    pinned near the middle of the frame).  When the player falls, the
    platforms move up on the screen, or the player moves down while the
    platforms stay - in both cases the player goes down relative to the
    platforms, which is what the sign of the relative displacement shows.
    """

    # Game screen height (640x900) the frame is a scaled copy of; dy_max and
    # the falling thresholds are defined in game pixels and rescaled to the
    # working frame size.
    GAME_HEIGHT = 900.0
    GAME_WIDTH = 640.0

    def __init__(self, dx_bins=24, dy_bins=6, dy_max=500.0, pipeline=None):
        self.dx_bins = int(dx_bins)
        self.dy_bins = int(dy_bins)
        self.dy_max = float(dy_max)
        self.pipeline = pipeline if pipeline is not None else VisionPipeline()
        self._prev_xy = None
        self._prev_py = None
        self._prev_platforms = None
        self._falling = 0

    def reset(self):
        self._prev_xy = None
        self._prev_py = None
        self._prev_platforms = None
        self._falling = 0

    def _estimate_falling(self, analysis, py):
        """1 if the player is going down relative to the platforms."""
        if self._prev_py is None:
            return 0
        py_shift = py - self._prev_py
        platform_shift = 0.0
        if self._prev_platforms and analysis.platforms:
            shifts = []
            for x0, y0 in self._prev_platforms:
                cand = [(x, y) for x, y in analysis.platforms if abs(x - x0) < 2.0]
                if not cand:
                    continue
                _, y1 = min(cand, key=lambda p: abs(p[1] - y0))
                if abs(y1 - y0) < 30.0:
                    shifts.append(y1 - y0)
            if shifts:
                platform_shift = float(np.median(shifts))
        relative = py_shift - platform_shift
        return 1 if relative > 0.02 else 0

    def encode(self, frame):
        h, w = frame.shape[0], frame.shape[1]
        analysis = self.pipeline.analyze(frame, prev_xy=self._prev_xy)

        if analysis.player_xy is None:
            # Lost the player for a frame: keep the previous state of the
            # motion estimate untouched and emit the neutral position.
            px, py = w / 2.0, h / 2.0
            self._falling = 0
        else:
            px, py = analysis.player_xy
            self._falling = self._estimate_falling(analysis, py)
            self._prev_xy = (px, py)
            self._prev_py = py
            self._prev_platforms = list(analysis.platforms)

        # The player's centroid fluctuates by +-0.5 px between frames, so a
        # platform the player is standing on may appear slightly "above" the
        # player.  A small dead zone keeps that platform on the landing side.
        above = [(x, y) for x, y in analysis.platforms if y < py - 1.0]
        below = [(x, y) for x, y in analysis.platforms if y >= py - 1.0]
        up = max(above, key=lambda p: p[1], default=None)
        down = min(below, key=lambda p: p[1], default=None)

        # Same ranges as InternalStateEncoder: dx in [-320, 320] game px,
        # dy in [0, 500] game px, converted to the frame scale.
        dy_frame_max = self.dy_max * h / self.GAME_HEIGHT

        state = []
        for point in (up, down):
            if point is None:
                state.extend((self.dx_bins // 2, self.dy_bins - 1))
                continue
            x, y = point
            state.append(_clip_bin(x - px, -w / 2.0, w / 2.0, self.dx_bins))
            state.append(_clip_bin(abs(y - py), 0.0, dy_frame_max, self.dy_bins))

        state.append(self._falling)
        return bytes(state)
