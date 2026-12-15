"""
Entry point of the Doodle Jump game.

Command line flags (documented in README.md):

    python main.py                      # window, main menu
    python main.py --headless           # no window, dummy video/audio drivers
    python main.py --auto-start         # skip the menu, start playing at once
    python main.py --auto-restart       # restart automatically after death

    python main.py --headless --auto-start --auto-restart   # bot / training
"""

import argparse
import os


def parse_args():
    parser = argparse.ArgumentParser(description="Doodle Jump")
    parser.add_argument("--headless", action="store_true",
                        help="run without a window (dummy SDL drivers)")
    parser.add_argument("--auto-start", action="store_true",
                        help="skip the main menu and start the game immediately")
    parser.add_argument("--auto-restart", action="store_true",
                        help="automatically restart the game after game over")
    return parser.parse_args()


def main():
    args = parse_args()

    # Must be set before pygame is initialised (i.e. before importing game).
    if args.headless:
        os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
        os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

    from game import Game

    game = Game()
    if args.auto_start:
        game.start_game()
    game.run(auto_restart=args.auto_restart)


if __name__ == "__main__":
    main()