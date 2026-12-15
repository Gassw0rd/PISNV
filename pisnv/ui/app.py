"""
Single-window GUI for demonstrating and training the agents.

Left side  - the Doodle Jump game (640x900 scaled to fit).
Right side - controls: agent selection, mode (train / demo / stop),
             save / load model, status and a chart of episode scores.

Run from the repository root:

    python -m pisnv.ui.app
"""

import os
import time

import pygame

from pisnv.agents import DQNAgent, TabularQAgent
from pisnv.env import DoodleEnv
from pisnv.train.cli import build_agent, build_env

WINDOW_W, WINDOW_H = 1200, 760
GAME_VIEW = pygame.Rect(16, 20, 512, 720)  # 640x900 scaled to 512x720
PANEL_X = 548
PANEL_W = 636

MODELS_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "experiments", "models")
)

BG_COLOR = (24, 26, 32)
PANEL_COLOR = (34, 38, 46)
BUTTON_COLOR = (52, 58, 70)
BUTTON_ACTIVE = (70, 130, 180)
BUTTON_SELECTED = (60, 150, 90)
TEXT_COLOR = (230, 232, 236)
MUTED_COLOR = (150, 156, 168)

AGENT_LABELS = {
    "internal": "1. Q-table (internal state)",
    "image": "2. Q-table (image state)",
    "dqn": "3. DQN (image frames)",
}

TRAIN_BUDGET_SECONDS = 0.02  # env time per rendered GUI frame while training


def _make_font(size, bold=False):
    for name in ("arial", "dejavusans", "liberationsans", "segoeui"):
        try:
            return pygame.font.SysFont(name, size, bold=bold)
        except Exception:
            continue
    return pygame.font.Font(None, size)


class Button:
    def __init__(self, rect, label, action, color=BUTTON_COLOR):
        self.rect = pygame.Rect(rect)
        self.label = label
        self.action = action
        self.color = color
        self.active = False  # highlighted (selected agent / running mode)

    def draw(self, surface, font, hover):
        color = self.color
        if self.active:
            color = BUTTON_SELECTED
        elif hover:
            color = BUTTON_ACTIVE
        pygame.draw.rect(surface, color, self.rect, border_radius=8)
        pygame.draw.rect(surface, (90, 96, 110), self.rect, width=1, border_radius=8)
        text = font.render(self.label, True, TEXT_COLOR)
        surface.blit(text, text.get_rect(center=self.rect.center))

    def hit(self, pos):
        return self.rect.collidepoint(pos)


class App:
    def __init__(self):
        pygame.init()

        # Creating the first env imports the game module, which calls
        # pygame.display.set_mode(640x900) at class definition time. After
        # that we switch to our own window size.
        self.envs = {}
        self.agents = {}
        self.game_surfaces = {}

        self._create_env("internal")
        self.screen = pygame.display.set_mode((WINDOW_W, WINDOW_H))
        pygame.display.set_caption("PISNV — Doodle Jump RL")
        self.clock = pygame.time.Clock()

        self.font = _make_font(18)
        self.font_small = _make_font(15)
        self.font_title = _make_font(24, bold=True)
        self.font_bold = _make_font(18, bold=True)

        self.agent_name = "internal"
        self.mode = "idle"  # idle | train | demo

        self.episode = 0
        self.total_steps = 0
        self.best_score = 0
        self.history = []  # episode scores for the chart

        self.obs = None
        self.ep_return = 0.0
        self.ep_steps = 0
        self.ep_score = 0.0
        self.last_message = ""

        self.buttons = []
        self._build_buttons()

    # ------------------------------------------------------------------
    # Environment / agent management
    # ------------------------------------------------------------------
    def _create_env(self, name):
        # Same observation/reward configuration as in training, so saved
        # models can be loaded without a shape mismatch.
        env = build_env(name, headless=False)
        game = env.game
        game.external_control = True
        game.offscreen = True
        game.fast_render = False  # full picture for the GUI
        game.screen = pygame.Surface((game.SCREEN_WIDTH, game.SCREEN_HEIGHT))
        self.envs[name] = env
        self.game_surfaces[name] = game.screen
        return env

    def _get_env(self, name):
        if name not in self.envs:
            self._create_env(name)
        return self.envs[name]

    def _get_agent(self, name):
        if name not in self.agents:
            self.agents[name] = build_agent(name, seed=0)
        return self.agents[name]

    # ------------------------------------------------------------------
    # UI
    # ------------------------------------------------------------------
    def _build_buttons(self):
        self.buttons = []
        x = PANEL_X
        w = PANEL_W

        # Agent selection: 3 buttons
        bw = (w - 20) // 3
        for i, name in enumerate(("internal", "image", "dqn")):
            rect = pygame.Rect(x + i * (bw + 10), 70, bw, 46)
            self.buttons.append(Button(rect, AGENT_LABELS[name], ("agent", name)))

        # Mode buttons
        mw = (w - 20) // 3
        for i, (label, action) in enumerate(
            (("Обучение", ("mode", "train")), ("Демонстрация", ("mode", "demo")), ("Стоп", ("mode", "idle")))
        ):
            rect = pygame.Rect(x + i * (mw + 10), 150, mw, 44)
            self.buttons.append(Button(rect, label, action))

        # Save / load
        sw = (w - 10) // 2
        self.buttons.append(Button(pygame.Rect(x, 220, sw, 40), "Сохранить модель", ("save", None)))
        self.buttons.append(Button(pygame.Rect(x + sw + 10, 220, sw, 40), "Загрузить модель", ("load", None)))

    def _update_button_states(self):
        for b in self.buttons:
            kind, value = b.action
            if kind == "agent":
                b.active = value == self.agent_name
            elif kind == "mode":
                b.active = value == self.mode
            else:
                b.active = False

    def _handle_click(self, pos):
        for b in self.buttons:
            if b.hit(pos):
                kind, value = b.action
                if kind == "agent":
                    self._select_agent(value)
                elif kind == "mode":
                    self._set_mode(value)
                elif kind == "save":
                    self._save_model()
                elif kind == "load":
                    self._load_model()
                break

    def _select_agent(self, name):
        if name == self.agent_name:
            return
        self.mode = "idle"
        self.agent_name = name
        self.obs = None
        self.episode = 0
        self.history = []
        self.last_message = f"Выбран агент: {AGENT_LABELS[name]}"

    def _set_mode(self, mode):
        if mode == self.mode:
            return
        if mode == "idle":
            self.mode = "idle"
            self.last_message = "Остановлено"
            return

        env = self._get_env(self.agent_name)
        self._get_agent(self.agent_name)
        self.obs = env.reset(seed=self.episode)
        self.ep_return = 0.0
        self.ep_steps = 0
        self.ep_score = 0.0
        self.mode = mode
        self.last_message = "Обучение..." if mode == "train" else "Демонстрация (жадно)"

    def _model_path(self, name):
        ext = ".pt" if name == "dqn" else ".pkl"
        return os.path.join(MODELS_DIR, name + ext)

    def _save_model(self):
        agent = self._get_agent(self.agent_name)
        path = self._model_path(self.agent_name)
        try:
            os.makedirs(MODELS_DIR, exist_ok=True)
            agent.save(path)
            self.last_message = f"Сохранено: {os.path.basename(path)}"
        except Exception as exc:  # pragma: no cover - GUI feedback
            self.last_message = f"Ошибка сохранения: {exc}"

    def _load_model(self):
        path = self._model_path(self.agent_name)
        if not os.path.exists(path):
            self.last_message = f"Файл не найден: {os.path.basename(path)}"
            return
        try:
            if self.agent_name == "dqn":
                self.agents[self.agent_name] = DQNAgent.load(path, seed=0)
            else:
                self.agents[self.agent_name] = TabularQAgent.load(path, seed=0)
            self.last_message = f"Загружено: {os.path.basename(path)}"
        except Exception as exc:  # pragma: no cover
            self.last_message = f"Ошибка загрузки: {exc}"

    # ------------------------------------------------------------------
    # Simulation steps
    # ------------------------------------------------------------------
    def _finish_episode(self, score):
        self.episode += 1
        self.history.append(float(score))
        if score > self.best_score:
            self.best_score = score
        if len(self.history) > 500:
            self.history = self.history[-500:]

    def _step_train(self):
        env = self.envs[self.agent_name]
        agent = self.agents[self.agent_name]

        deadline = time.perf_counter() + TRAIN_BUDGET_SECONDS
        while time.perf_counter() < deadline:
            action = agent.act(self.obs)
            next_obs, reward, done, info = env.step(action)
            agent.observe(self.obs, action, reward, next_obs, done)
            self.ep_return += reward
            self.ep_steps += 1
            self.total_steps += 1
            self.obs = next_obs
            self.ep_score = info["max_score"]
            if done:
                self._finish_episode(info["max_score"])
                self.obs = env.reset(seed=self.episode)
                self.ep_return = 0.0
                self.ep_steps = 0
                self.ep_score = 0.0

    def _step_demo(self):
        env = self.envs[self.agent_name]
        agent = self.agents[self.agent_name]
        action = agent.act(self.obs, greedy=True)
        next_obs, reward, done, info = env.step(action)
        self.total_steps += 1
        self.ep_steps += 1
        self.obs = next_obs
        self.ep_score = info["max_score"]
        if done:
            self._finish_episode(info["max_score"])
            self.obs = env.reset(seed=100000 + self.episode)
            self.ep_steps = 0
            self.ep_score = 0.0

    # ------------------------------------------------------------------
    # Rendering
    # ------------------------------------------------------------------
    def _draw_game(self):
        env = self._get_env(self.agent_name)
        game = env.game
        game.draw()
        scaled = pygame.transform.smoothscale(game.screen, GAME_VIEW.size)
        self.screen.blit(scaled, GAME_VIEW.topleft)
        pygame.draw.rect(self.screen, (90, 96, 110), GAME_VIEW, width=1)

    def _draw_panel(self):
        pygame.draw.rect(self.screen, PANEL_COLOR, pygame.Rect(PANEL_X - 16, 12, PANEL_W + 32, WINDOW_H - 24), border_radius=12)

        title = self.font_title.render("PISNV — Doodle Jump RL", True, TEXT_COLOR)
        self.screen.blit(title, (PANEL_X, 24))

        mouse_pos = pygame.mouse.get_pos()
        self._update_button_states()
        for b in self.buttons:
            b.draw(self.screen, self.font, b.hit(mouse_pos))

        # Status block
        y = 285
        agent = self._get_agent(self.agent_name)
        lines = [
            f"Агент: {AGENT_LABELS[self.agent_name]}",
            f"Режим: {self.mode}",
            f"Эпизод: {self.episode}   Шаг эпизода: {self.ep_steps}   Всего шагов: {self.total_steps}",
            f"Счёт: {int(self.ep_score)}   Лучший: {int(self.best_score)}",
            f"Epsilon: {getattr(agent, 'epsilon', 0.0):.4f}",
        ]
        if isinstance(agent, TabularQAgent):
            lines.append(f"Размер Q-таблицы: {agent.table_size}")
        else:
            lines.append(f"Replay buffer: {len(agent.buffer)} / {agent.buffer.buffer.maxlen}")
        if self.last_message:
            lines.append(self.last_message)

        for line in lines:
            text = self.font_small.render(line, True, TEXT_COLOR if line is not lines[-1] else MUTED_COLOR)
            self.screen.blit(text, (PANEL_X, y))
            y += 26

        # Chart of episode scores
        chart = pygame.Rect(PANEL_X, 500, PANEL_W, 220)
        pygame.draw.rect(self.screen, (28, 32, 40), chart, border_radius=8)
        pygame.draw.rect(self.screen, (70, 76, 90), chart, width=1, border_radius=8)
        label = self.font_small.render("Счёт по эпизодам", True, MUTED_COLOR)
        self.screen.blit(label, (chart.x + 10, chart.y + 8))

        if len(self.history) >= 2:
            plot_rect = pygame.Rect(chart.x + 10, chart.y + 34, chart.width - 20, chart.height - 44)
            values = self.history[-300:]
            vmax = max(values) if max(values) > 0 else 1.0
            points = []
            for i, v in enumerate(values):
                px = plot_rect.x + int(plot_rect.width * i / (len(values) - 1))
                py = plot_rect.bottom - int(plot_rect.height * (v / vmax))
                points.append((px, py))
            if len(points) >= 2:
                pygame.draw.lines(self.screen, (90, 180, 250), False, points, 2)
            vtext = self.font_small.render(f"max = {int(vmax)}", True, MUTED_COLOR)
            self.screen.blit(vtext, (plot_rect.x, plot_rect.y))

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------
    def run(self):
        running = True
        while running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    self._handle_click(event.pos)

            if self.mode == "train":
                self._step_train()
            elif self.mode == "demo":
                self._step_demo()

            self.screen.fill(BG_COLOR)
            self._draw_game()
            self._draw_panel()
            pygame.display.flip()
            self.clock.tick(60)

        for env in self.envs.values():
            env.close()
        pygame.quit()


def main():
    App().run()


if __name__ == "__main__":
    main()
