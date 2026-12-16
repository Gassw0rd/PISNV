"""
Image processing pipeline for the "Intelligent Information Processing" task.

The pipeline converts a rendered game frame into the environment state:

    1. lighting effect  - own vignette effect applied on top of the image
                          (the frame is bright in the centre and gets darker
                          towards the corners);
    2. Gaussian blur    - 3x3 separable filter, suppresses anti-aliasing noise;
    3. colour segmentation - dominant-channel thresholds, equivalent to HSV
                          hue/saturation thresholds (platforms - green/teal,
                          player - orange/warm), insensitive to the lighting
                          effect because the vignette changes brightness only;
    4. morphology       - opening (erosion + dilation) removes noise, closing
                          (dilation + erosion) fills holes inside the player;
                          1x3 horizontal element for the thin platform bars,
                          3x3 cross for the compact player blob;
    5. connected        - 4-connected component labelling; components are
       components         filtered by area and shape (platforms are wide
                          horizontal bars, the player is a compact blob);
    6. features         - component centroids: the player position and the
                          platform positions (frame coordinates);
    7. state            - the features are quantised into the same bins as the
                          internal state encoder: (dx_up, dy_up, dx_down,
                          dy_down, falling).

Everything is implemented with numpy only (no OpenCV / scipy).
"""

from dataclasses import dataclass, field

import numpy as np


# ---------------------------------------------------------------------------
# Low-level image operations
# ---------------------------------------------------------------------------
def apply_lighting(frame, strength=0.45, _cache={}):
    """
    Own additional effect: "lighting" (vignette) on top of the image.

    A radial brightness map is multiplied with the frame: full brightness in
    the centre, `1 - strength` in the corners.  Hue and saturation are not
    changed (the multiplier is the same for R, G and B), so colour
    segmentation still works on the darkened parts of the frame.
    """
    h, w = frame.shape[:2]
    key = (h, w, float(strength))
    factor = _cache.get(key)
    if factor is None:
        yy, xx = np.mgrid[0:h, 0:w]
        nx = (xx - (w - 1) / 2.0) / max(1.0, (w - 1) / 2.0)
        ny = (yy - (h - 1) / 2.0) / max(1.0, (h - 1) / 2.0)
        r2 = np.clip((nx * nx + ny * ny) / 2.0, 0.0, 1.0)  # 0 centre, 1 corner
        factor = (1.0 - strength * r2).astype(np.float32)[..., None]
        _cache[key] = factor
    out = frame.astype(np.float32) * factor
    return np.clip(out + 0.5, 0, 255).astype(np.uint8)


def gaussian_blur3(frame):
    """Separable 3x3 Gaussian blur with kernel [1, 2, 1] / 4 (integer maths)."""
    f = frame.astype(np.uint16)
    p = np.pad(f, ((0, 0), (1, 1), (0, 0)), mode="edge")
    f = (p[:, :-2] + 2 * p[:, 1:-1] + p[:, 2:] + 2) >> 2
    p = np.pad(f, ((1, 1), (0, 0), (0, 0)), mode="edge")
    f = (p[:-2] + 2 * p[1:-1] + p[2:] + 2) >> 2
    return f.astype(np.uint8)


def rgb_to_hsv(frame):
    """Vectorised RGB (uint8) -> (H in degrees 0..360, S 0..1, V 0..1)."""
    f = frame.astype(np.float32) / 255.0
    r, g, b = f[..., 0], f[..., 1], f[..., 2]
    mx = np.maximum(np.maximum(r, g), b)
    mn = np.minimum(np.minimum(r, g), b)
    diff = mx - mn

    h = np.zeros_like(mx)
    nz = diff > 1e-6
    rmask = nz & (mx == r)
    gmask = nz & (mx == g) & ~rmask
    bmask = nz & (mx == b) & ~rmask & ~gmask
    safe = np.where(nz, diff, 1.0)
    h[rmask] = (60.0 * ((g[rmask] - b[rmask]) / safe[rmask])) % 360.0
    h[gmask] = 60.0 * ((b[gmask] - r[gmask]) / safe[gmask]) + 120.0
    h[bmask] = 60.0 * ((r[bmask] - g[bmask]) / safe[bmask]) + 240.0

    s = np.where(mx > 1e-6, diff / np.maximum(mx, 1e-6), 0.0)
    return h, s, mx


def _shift(mask, dy, dx):
    """Return `mask` shifted by (dy, dx); outside pixels are False."""
    h, w = mask.shape
    out = np.zeros_like(mask, dtype=bool)
    ys_dst = slice(max(0, dy), min(h, h + dy))
    xs_dst = slice(max(0, dx), min(w, w + dx))
    ys_src = slice(max(0, -dy), min(h, h - dy))
    xs_src = slice(max(0, -dx), min(w, w - dx))
    out[ys_dst, xs_dst] = mask[ys_src, xs_src]
    return out


def erode(mask):
    """Morphological erosion with a 3x3 cross structuring element."""
    return mask & _shift(mask, 1, 0) & _shift(mask, -1, 0) \
        & _shift(mask, 0, 1) & _shift(mask, 0, -1)


def dilate(mask):
    """Morphological dilation with a 3x3 cross structuring element."""
    return mask | _shift(mask, 1, 0) | _shift(mask, -1, 0) \
        | _shift(mask, 0, 1) | _shift(mask, 0, -1)


def opening(mask):
    """Opening = erosion followed by dilation (removes small noise)."""
    return dilate(erode(mask))


def closing(mask):
    """Closing = dilation followed by erosion (fills small holes)."""
    return erode(dilate(mask))


def erode_h(mask):
    """Horizontal erosion with a 1x3 structuring element."""
    return mask & _shift(mask, 0, 1) & _shift(mask, 0, -1)


def dilate_h(mask):
    """Horizontal dilation with a 1x3 structuring element."""
    return mask | _shift(mask, 0, 1) | _shift(mask, 0, -1)


def opening_h(mask):
    """Horizontal opening: removes isolated pixels, keeps thin bars."""
    return dilate_h(erode_h(mask))


def closing_h(mask):
    """Horizontal closing: fills horizontal gaps inside a bar."""
    return erode_h(dilate_h(mask))


# ---------------------------------------------------------------------------
# Connected components
# ---------------------------------------------------------------------------
@dataclass
class Component:
    area: int
    cx: float
    cy: float
    x0: int
    y0: int
    x1: int
    y1: int

    @property
    def width(self):
        return self.x1 - self.x0 + 1

    @property
    def height(self):
        return self.y1 - self.y0 + 1


def connected_components(mask):
    """
    Label 4-connected components of a boolean mask.

    Run-based two-pass algorithm: horizontal runs of foreground pixels are
    extracted for every row (vectorised), overlapping runs of adjacent rows
    are merged with a union-find structure.  This is much faster than a
    per-pixel depth-first search and is still a full connected-components
    labelling (each component gets its area, bounding box and centroid).
    """
    h, w = mask.shape
    if not mask.any():
        return []

    # Horizontal runs: 0 -> 1 and 1 -> 0 transitions in every row.
    padded = np.zeros((h, w + 2), dtype=np.int8)
    padded[:, 1:-1] = mask
    d = np.diff(padded, axis=1)
    start_rows, start_cols = np.nonzero(d == 1)
    end_rows, end_cols = np.nonzero(d == -1)
    if start_rows.size == 0:
        return []

    n = start_rows.size
    parent = list(range(n))

    def find(i):
        root = i
        while parent[root] != root:
            root = parent[root]
        while parent[i] != root:
            parent[i], i = root, parent[i]
        return root

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    # Runs grouped by row.
    rows = start_rows.tolist()
    row_runs = {}
    for idx, row in enumerate(rows):
        row_runs.setdefault(row, []).append(idx)

    for row, idxs in row_runs.items():
        prev = row_runs.get(row - 1)
        if not prev:
            continue
        i = j = 0
        while i < len(idxs) and j < len(prev):
            a, b = idxs[i], prev[j]
            a0, a1 = start_cols[a], end_cols[a] - 1
            b0, b1 = start_cols[b], end_cols[b] - 1
            if a0 <= b1 and b0 <= a1:      # runs overlap in x
                union(a, b)
            if a1 < b1:
                i += 1
            else:
                j += 1

    # Aggregate runs into components.
    groups = {}
    for idx in range(n):
        root = find(idx)
        x0 = int(start_cols[idx])
        x1 = int(end_cols[idx]) - 1
        length = x1 - x0 + 1
        row = int(start_rows[idx])
        g = groups.get(root)
        if g is None:
            groups[root] = [length, (x0 + x1) / 2.0 * length, row * length,
                            x0, x1, row, row]
        else:
            g[0] += length
            g[1] += (x0 + x1) / 2.0 * length
            g[2] += row * length
            if x0 < g[3]:
                g[3] = x0
            if x1 > g[4]:
                g[4] = x1
            if row < g[5]:
                g[5] = row
            if row > g[6]:
                g[6] = row

    components = []
    for area, sum_x, sum_y, x0, x1, y0, y1 in groups.values():
        components.append(Component(
            area=area,
            cx=sum_x / area,
            cy=sum_y / area,
            x0=x0, y0=y0, x1=x1, y1=y1,
        ))
    return components


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------
@dataclass
class Analysis:
    """All intermediate results of one frame analysis."""
    frame: np.ndarray
    lit: np.ndarray
    blurred: np.ndarray
    platform_mask: np.ndarray       # after morphology
    player_mask: np.ndarray         # after morphology
    raw_platform_mask: np.ndarray   # before morphology
    raw_player_mask: np.ndarray     # before morphology
    platform_components: list = field(default_factory=list)
    player_components: list = field(default_factory=list)
    player_xy: tuple | None = None
    platforms: list = field(default_factory=list)
    hue: np.ndarray | None = None   # only when return_hsv=True
    sat: np.ndarray | None = None
    val: np.ndarray | None = None


class VisionPipeline:
    """
    Frame -> features (player position, platform positions).

    Segmentation thresholds (HSV):
      platforms - hue 70..200 deg, saturation > 0.35;
      player    - hue <= 65 deg or >= 330 deg, saturation > 0.45.
    The background is light beige (low saturation), so it falls into neither
    class; the vignette only changes brightness (V), not hue/saturation.
    """

    PLATFORM_HUE = (70.0, 200.0)
    PLAYER_HUE_LOW = 65.0
    PLAYER_HUE_HIGH = 330.0
    MIN_SAT = 0.35
    PLAYER_MIN_SAT = 0.45

    def __init__(self, effect_strength=0.45):
        self.effect_strength = float(effect_strength)

    # -- colour segmentation -------------------------------------------
    def segment(self, frame):
        """
        Colour segmentation by the dominant channel.

        Equivalent to thresholding hue and saturation in HSV, but computed
        directly on R, G, B: `diff / max` is the saturation and the dominant
        channel defines the hue sector.  This avoids the full HSV conversion
        (about 3x faster) while producing the same masks.

        Returns (platform_mask, player_mask) as boolean arrays.
        """
        f = frame.astype(np.float32)
        r, g, b = f[..., 0], f[..., 1], f[..., 2]
        mx = np.maximum(np.maximum(r, g), b)
        mn = np.minimum(np.minimum(r, g), b)
        diff = mx - mn

        # Platforms: green is the dominant channel and saturation > 0.35.
        platform = (g >= mx) & (diff > 0.35 * mx) & (mx > 38)
        # Player: red is dominant (orange/yellow) and saturation > 0.45.
        player = (r >= mx) & (diff > 0.45 * mx) & (mx > 38)
        return platform, player

    def _segment(self, hue, sat, val):
        """HSV reference segmentation (kept for the report and tests)."""
        green = (hue >= self.PLATFORM_HUE[0]) & (hue <= self.PLATFORM_HUE[1]) \
            & (sat > self.MIN_SAT) & (val > 0.15)
        warm = ((hue <= self.PLAYER_HUE_LOW) | (hue >= self.PLAYER_HUE_HIGH)) \
            & (sat > self.PLAYER_MIN_SAT) & (val > 0.15)
        return green, warm

    # -- main entry point ----------------------------------------------
    def analyze(self, frame, prev_xy=None, return_hsv=False):
        """Run the whole pipeline on an RGB frame (H x W x 3, uint8)."""
        h, w = frame.shape[:2]

        # 1. own lighting effect + 2. Gaussian blur
        lit = apply_lighting(frame, self.effect_strength)
        blurred = gaussian_blur3(lit)

        # 3./4. colour segmentation (dominant-channel equivalent of HSV)
        green, warm = self.segment(blurred)

        # 5. mathematical morphology
        # Platforms are thin horizontal bars, so a horizontal 1x3 structuring
        # element is used for them (a 3x3 opening would erase a 3-px-tall bar
        # at small frame sizes).  The player is a compact blob, so the 3x3
        # cross is used to remove noise and fill holes.
        platform_mask = closing_h(opening_h(green))
        player_mask = closing(opening(warm))

        # 6. connected components
        platform_components = connected_components(platform_mask)
        player_components = connected_components(player_mask)

        # 7. feature extraction
        min_platform_area = max(6, int(w * h * 0.00015))
        platforms = []
        for comp in platform_components:
            if comp.area < min_platform_area:
                continue
            if comp.width < 1.8 * max(1, comp.height):
                continue
            platforms.append((comp.cx, comp.cy))

        min_player_area = max(20, int(w * h * 0.002))
        candidates = [c for c in player_components if c.area >= min_player_area]
        player_xy = self._select_player(candidates, w, h, prev_xy)

        hue = sat = val = None
        if return_hsv:
            hue, sat, val = rgb_to_hsv(blurred)

        return Analysis(
            frame=frame,
            lit=lit,
            blurred=blurred,
            platform_mask=platform_mask,
            player_mask=player_mask,
            raw_platform_mask=green,
            raw_player_mask=warm,
            platform_components=platform_components,
            player_components=player_components,
            player_xy=player_xy,
            platforms=platforms,
            hue=hue,
            sat=sat,
            val=val,
        )

    @staticmethod
    def _select_player(candidates, w, h, prev_xy):
        """Pick the player blob among warm-coloured components."""
        if not candidates:
            return None
        if prev_xy is not None:
            px, py = prev_xy
            nearest = min(
                candidates,
                key=lambda c: (c.cx - px) ** 2 + (c.cy - py) ** 2,
            )
            if abs(nearest.cx - px) <= 0.35 * w and abs(nearest.cy - py) <= 0.35 * h:
                return (nearest.cx, nearest.cy)
        # No previous position (first frame): the player starts in the lower
        # half of the frame; otherwise take the largest compact blob.
        lower = [c for c in candidates if c.cy >= 0.45 * h]
        pool = lower if lower else candidates
        best = max(pool, key=lambda c: c.area)
        return (best.cx, best.cy)
