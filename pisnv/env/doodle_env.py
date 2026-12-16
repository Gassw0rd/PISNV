"""
Gym-like wrapper around the Doodle Jump game.

    env = DoodleEnv(obs_type="internal")
    obs = env.reset(seed=0)
    obs, reward, done, info = env.step(action)   # action in {0, 1, 2}

Actions:
    0 - do nothing
    1 - move left
    2 - move right

Observations:
    obs_type="internal"                 -> tuple (discretised internal state)
    obs_type="image", image_encoder=... -> hashable state produced by the
                                           encoder (tabular agent on images)
    obs_type="image", image_encoder=None -> numpy frame(s), (H, W, 3) uint8
                                           or (stack, H, W, 3) if frame_stack > 1

Reward:
    + height_scale * (new max score - previous max score)
    - step_penalty
    - death_penalty (once, on the step the player dies)

The game uses paths relative to its own folder (e.g. "Assets/Images/..."),
so the wrapper changes the current working directory to the game folder while
the environment is alive. Call env.close() to restore it.
"""

import os
import sys
from collections import deque

import numpy as np

from .state_encoders import ImageStateEncoder, InternalStateEncoder

GAME_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "vendor", "doodle_jump_model")
)

ACTION_NONE = 0
ACTION_LEFT = 1
ACTION_RIGHT = 2
NUM_ACTIONS = 3


def _load_game_module(headless):
    if headless:
        # Must be set before pygame initialises the video/audio subsystems.
        os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
        os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
    if GAME_DIR not in sys.path:
        sys.path.insert(0, GAME_DIR)
    import game as game_module  # noqa: WPS433 (import inside function is intentional)
    return game_module


class DoodleEnv:
    def __init__(
        self,
        obs_type="internal",
        frame_size=(84, 84),
        frame_skip=1,
        frame_stack=1,
        headless=True,
        image_encoder=None,
        internal_encoder=None,
        reward_step_penalty=0.01,
        reward_height_scale=0.01,
        reward_death_penalty=1.0,
        shaping_scale=0.0,
        reward_delta_height=False,
        simple=False,
        fast_render=True,
        max_steps=None,
        texture=None,
    ):
        if obs_type not in ("internal", "image"):
            raise ValueError("obs_type must be 'internal' or 'image'")
        self.obs_type = obs_type
        self.texture = texture
        self.frame_size = tuple(frame_size)
        self.frame_skip = int(frame_skip)
        self.frame_stack = int(frame_stack)
        self.reward_step_penalty = float(reward_step_penalty)
        self.reward_height_scale = float(reward_height_scale)
        self.reward_death_penalty = float(reward_death_penalty)
        self.shaping_scale = float(shaping_scale)
        self.reward_delta_height = bool(reward_delta_height)
        self.simple = bool(simple)
        self.max_steps = max_steps

        self._prev_cwd = os.getcwd()
        os.chdir(GAME_DIR)
        self._game_module = _load_game_module(headless)
        self.game = self._game_module.Game()
        self.game.external_control = True
        # The rendered frame is the observation for image agents; skipping the
        # decorative background and HUD makes rendering ~5x cheaper while
        # keeping every game object visible.
        self.game.fast_render = bool(fast_render) and obs_type == "image"

        if internal_encoder is None:
            internal_encoder = InternalStateEncoder()
        self.internal_encoder = internal_encoder

        if obs_type == "image" and image_encoder is None and frame_stack == 1:
            # A tabular agent on images needs a hashable state.
            image_encoder = ImageStateEncoder()
        self.image_encoder = image_encoder

        self._frames = deque(maxlen=self.frame_stack)
        self._max_score = 0.0
        self._steps = 0
        self._episode_over = True

    # ------------------------------------------------------------------
    # Core RL API
    # ------------------------------------------------------------------
    @property
    def _needs_frame(self):
        return self.obs_type == "image"

    def reset(self, seed=None):
        self.game.external_control = True
        self._apply_texture()
        self.game.reset(seed)
        if self.simple:
            self._apply_simple_config()
        self._max_score = 0.0
        self._steps = 0
        self._episode_over = False
        self._frames.clear()
        for encoder in (self.internal_encoder, self.image_encoder):
            if encoder is not None and hasattr(encoder, "reset"):
                encoder.reset()

        frame = self._capture_frame() if self._needs_frame else None
        return self._make_obs(frame)

    def step(self, action):
        if self._episode_over:
            raise RuntimeError("step() called on a finished episode; call reset()")

        action = int(action)
        if action < 0 or action >= NUM_ACTIONS:
            raise ValueError("action must be in {0, 1, 2}")

        potential_before = self._potential() if self.shaping_scale else 0.0
        height_before = -float(self.game.player.y)

        dead = False
        for _ in range(self.frame_skip):
            self.game.step(action)
            if self.game.player.dead:
                dead = True
                break

        score = float(self.game.player.score)
        new_max = max(self._max_score, score)
        delta = new_max - self._max_score
        self._max_score = new_max

        if self.reward_delta_height:
            # Potential-based shaping on the player's height: climbing gives a
            # positive reward, falling gives a negative one, so bouncing on the
            # same platform nets zero and only real progress is rewarded.
            delta = (-float(self.game.player.y)) - height_before

        done = dead
        if self.max_steps is not None and self._steps + 1 >= self.max_steps:
            done = True
        self._steps += 1

        reward = delta * self.reward_height_scale - self.reward_step_penalty
        if dead:
            reward -= self.reward_death_penalty
        if self.shaping_scale:
            # Potential-based shaping (Ng et al., 1999): the agent is rewarded
            # for moving towards the nearest platform above it. The potential
            # depends only on the state, so the optimal policy is unchanged.
            potential_after = self._potential()
            reward += self.shaping_scale * (potential_after - potential_before)

        self._episode_over = done

        frame = self._capture_frame() if self._needs_frame else None
        obs = self._make_obs(frame)
        info = {
            "score": score,
            "max_score": self._max_score,
            "steps": self._steps,
            "dead": dead,
        }
        return obs, float(reward), done, info

    def render(self, size=None):
        """Return the current frame as an HxWx3 uint8 numpy array."""
        return self.game.get_frame(size=size)

    def close(self):
        try:
            os.chdir(self._prev_cwd)
        except OSError:
            pass

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------
    def _capture_frame(self):
        return self.game.get_frame(size=self.frame_size)

    def _apply_texture(self):
        """
        Switch the game texture pack (the texture is passed to DoodleEnv).

        The game loads its sprites at import time, so the switch reloads the
        sprite sheets of the affected classes and reassigns the background
        images.  reset() then recreates all game objects with the new images.
        """
        if not self.texture:
            return
        import texture as texture_module

        if texture_module.file_name == self.texture:
            return
        import pygame

        texture_module.file_name = self.texture
        texture_module.folder_name = self.texture.title()

        gm = self._game_module
        gm.Game.update_top_images()
        gm.Game.update_bottom_images()
        gm.Game.PLAY_GAME_IMAGE = pygame.image.load(
            f"Assets/Images/Backgrounds/Backgrounds/{self.texture}.png"
        )
        gm.Tile.update_images()
        for power_up in gm.Tile.POWER_UPS:
            power_up.update_images()
        for enemy_cls in (gm.Monster, gm.Blackhole, gm.UFO):
            enemy_cls.update_images()
        # MoveableTile keeps its own sprite sheet (hard-coded to the default
        # pack in the original game), so it has to be reloaded explicitly.
        gm.MoveableTile.SPRITE_SHEET = pygame.image.load(
            f"Assets/Images/Game_tiles/{self.texture}.png"
        )
        gm.MoveableTile.MOVEABLE_TILE_IMAGE = gm.MoveableTile.SPRITE_SHEET.subsurface(
            pygame.Rect(150, 305, 80, 35)
        )
        self.game.BACKGROUND_IMAGE = gm.Game.PLAY_GAME_IMAGE
        self.game.player.update_image()

    def _apply_simple_config(self):
        """Static platforms only: no enemies, no special tile types."""
        self.game.max_enemy_number = 0
        self.game.enemy_weight = 0
        self.game.tile_weights = [1, 0, 0, 0, 0, 0, 0]

    def _potential(self):
        """Normalised distance to the nearest platform above the player."""
        player = self.game.player
        px = player.rect.centerx
        py = player.rect.centery
        best = None
        for tile in self.game.platforms:
            dy = py - tile.rect.centery
            if dy <= 0:
                continue
            if best is None or dy < best[0]:
                best = (dy, tile.rect.centerx)
        if best is None:
            return 0.0
        dy, tx = best
        dx = tx - px
        return -(abs(dx) / 320.0 + dy / 900.0)

    def _make_obs(self, frame):
        if self.obs_type == "internal":
            return self.internal_encoder.encode(self.game)

        if self.image_encoder is not None:
            # Tabular agent on images: the encoder returns a hashable state.
            return self.image_encoder.encode(frame)

        # Pixel observation for the neural agent (optionally stacked frames).
        self._frames.append(frame)
        while len(self._frames) < self.frame_stack:
            self._frames.appendleft(frame)
        if self.frame_stack > 1:
            return np.stack(self._frames, axis=0)
        return self._frames[-1]
