"""
Accuracy check of the image -> features conversion against the game state.

Runs several episodes, renders frames in the working size of the image agent
(128x180 by default, the same as DoodleEnv in pisnv.train.cli) and compares
the detected player and platform positions with the ground truth taken from
the game objects.  The result shows how accurate the pipeline is (mean/max
error in pixels of the working frame) and how often the nearest platform
above/below is detected correctly - that is exactly what the state encoder
uses.  In addition, the `falling` state flag produced by ImageStateEncoder is
compared with the game's own falling variable (frame_skip=2, the working mode
of the image agent).

Usage:
    python -m pisnv.vision.validate [--episodes 3] [--steps 200] [--size 128x180]
"""

import argparse

import numpy as np

from pisnv.env import DoodleEnv
from pisnv.env.state_encoders import ImageStateEncoder
from pisnv.vision.pipeline import VisionPipeline

FRAME_W, FRAME_H = 640, 900


def _check_falling(fw, fh, episodes, steps):
    """Accuracy of the `falling` state flag against the game variable."""
    env = DoodleEnv(
        obs_type="image",
        frame_size=(fw, fh),
        frame_skip=2,
        headless=True,
        fast_render=False,
        texture="pisnv",
        image_encoder=ImageStateEncoder(),
    )
    rng = np.random.default_rng(1)
    correct = total = 0
    for episode in range(episodes):
        obs = env.reset(seed=200 + episode)
        for _ in range(steps):
            gt = 1 if env.game.player.falling else 0
            correct += int(int(obs[-1]) == gt)
            total += 1
            obs, _, done, _ = env.step(int(rng.integers(0, 3)))
            if done:
                break
    env.close()
    return correct, total


def _nearest_platforms(platforms, px, py):
    above = [(x, y) for x, y in platforms if y < py]
    below = [(x, y) for x, y in platforms if y >= py]
    up = max(above, key=lambda p: p[1], default=None)
    down = min(below, key=lambda p: p[1], default=None)
    return up, down


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--size", default="128x180")
    args = parser.parse_args()

    fw, fh = (int(v) for v in args.size.lower().split("x"))
    sx, sy = fw / FRAME_W, fh / FRAME_H

    env = DoodleEnv(
        obs_type="internal",
        headless=True,
        fast_render=False,
        texture="pisnv",
    )
    pipeline = VisionPipeline()

    player_err = []
    up_hit = up_total = 0
    down_hit = down_total = 0
    up_dx_err = []
    up_dy_err = []
    missed_player = 0
    total = 0

    rng = np.random.default_rng(0)

    for episode in range(args.episodes):
        env.reset(seed=100 + episode)
        for step in range(args.steps):
            action = int(rng.integers(0, 3))
            _, _, done, _ = env.step(action)

            game = env.game
            player = game.player
            gt_px = float(player.rect.centerx) * sx
            gt_py = float(player.rect.centery) * sy

            gt_platforms = [
                (float(t.rect.centerx) * sx, float(t.rect.centery) * sy)
                for t in game.platforms
            ]

            frame = env.render(size=(fw, fh))
            analysis = pipeline.analyze(frame)
            total += 1

            if analysis.player_xy is None:
                missed_player += 1
            else:
                px, py = analysis.player_xy
                player_err.append(np.hypot(px - gt_px, py - gt_py))

                gt_up, gt_down = _nearest_platforms(gt_platforms, gt_px, gt_py)
                det_up, det_down = _nearest_platforms(analysis.platforms, px, py)

                for gt, det, counter in (
                    (gt_up, det_up, "up"),
                    (gt_down, det_down, "down"),
                ):
                    if gt is None:
                        continue
                    if counter == "up":
                        up_total += 1
                    else:
                        down_total += 1
                    if det is None:
                        continue
                    dx_err = abs((det[0] - px) - (gt[0] - gt_px))
                    dy_err = abs((det[1] - py) - (gt[1] - gt_py))
                    if dx_err < 0.06 * fw and dy_err < 0.045 * fh:
                        if counter == "up":
                            up_hit += 1
                            up_dx_err.append(dx_err)
                            up_dy_err.append(dy_err)
                        else:
                            down_hit += 1

            if done:
                break

    env.close()

    err = np.array(player_err) if player_err else np.array([np.nan])
    print(f"frame size: {fw}x{fh}, frames: {total}")
    print(f"player not found: {missed_player} ({100.0 * missed_player / max(1, total):.1f}%)")
    print(f"player position error: mean {err.mean():.2f} px, "
          f"median {np.median(err):.2f} px, p95 {np.percentile(err, 95):.2f} px, "
          f"max {err.max():.2f} px")
    print(f"platform above detected: {up_hit}/{up_total} "
          f"({100.0 * up_hit / max(1, up_total):.1f}%)")
    print(f"platform below detected: {down_hit}/{down_total} "
          f"({100.0 * down_hit / max(1, down_total):.1f}%)")
    if up_dx_err:
        print(f"relative offset error (up platform): "
              f"dx mean {np.mean(up_dx_err):.2f} px, dy mean {np.mean(up_dy_err):.2f} px")

    correct, total_f = _check_falling(fw, fh, args.episodes, args.steps)
    print(f"falling flag accuracy: {correct}/{total_f} "
          f"({100.0 * correct / max(1, total_f):.1f}%)")


if __name__ == "__main__":
    main()
