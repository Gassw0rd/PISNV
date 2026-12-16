"""
Bunny
Default
Doodlestein
Ghost
Ice
Jungle
Ooga
Snow
Soccer
Space
Underwater
Pisnv  - own texture pack drawn by pisnv/vision/draw_assets.py
"""
import os

# PISNV_TEXTURE selects the texture pack (default: "default").
# Run with PISNV_TEXTURE=pisnv to draw the game with the own images.
_pack = os.environ.get("PISNV_TEXTURE", "default").strip() or "default"

folder_name = _pack.title()
file_name = folder_name.lower()
