"""Where the player's own files (profiles and settings) are kept."""

import sys
from pathlib import Path

PLAYER_DATA_DIRECTORY = Path.home() / "Squiddler"


def player_data_path(filename: str) -> Path:
    """Keep a built game's saves in the home folder: writing inside the app breaks its macOS signature,
    and an update would replace them. A source checkout keeps its saves beside the code."""
    if getattr(sys, "frozen", False):
        return PLAYER_DATA_DIRECTORY / filename
    return Path(__file__).resolve().parent / filename
