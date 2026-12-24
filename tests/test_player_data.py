"""A built game never saves inside itself: that breaks the macOS signature, and updates would lose the saves."""
import os
import subprocess
import sys
from pathlib import Path

import pytest

import player_data
from tools import smoke_build

ROOT = Path(__file__).resolve().parent.parent


@pytest.mark.parametrize('filename', ['profiles.json', 'player_settings.json'])
def test_a_built_game_saves_in_the_home_folder(filename, monkeypatch):
    monkeypatch.setattr(sys, 'frozen', True, raising=False)
    assert player_data.player_data_path(filename) == Path.home() / 'Squiddler' / filename


def test_a_source_checkout_keeps_its_saves_beside_the_code(monkeypatch):
    monkeypatch.delattr(sys, 'frozen', raising=False)
    assert player_data.player_data_path('profiles.json') == ROOT / 'profiles.json'


def test_profiles_and_settings_both_use_the_player_data_path(tmp_path):
    script = ("import sys, sounds; sys.frozen = True; import profiles, user_settings; "
              "print(profiles.DEFAULT_PROFILES_PATH); print(user_settings.DEFAULT_SETTINGS_PATH)")
    env = dict(os.environ, HOME=str(tmp_path), USERPROFILE=str(tmp_path), PYGAME_HIDE_SUPPORT_PROMPT='1')
    result = subprocess.run([sys.executable, '-c', script], cwd=ROOT, env=env, capture_output=True, text=True, check=True)
    folder = tmp_path / 'Squiddler'
    assert result.stdout.splitlines() == [str(folder / 'profiles.json'), str(folder / 'player_settings.json')]


@pytest.mark.parametrize('filename', ['profiles.json', 'player_settings.json'])
def test_the_smoke_check_finds_player_files_left_in_a_build(filename, tmp_path):
    executable = tmp_path / 'Squiddler.app/Contents/MacOS/Squiddler'
    saved = tmp_path / 'Squiddler.app/Contents/Frameworks' / filename
    for path in (executable, saved):
        path.parent.mkdir(parents=True)
        path.touch()
    assert smoke_build.player_files(executable) == [saved]
    saved.unlink()
    assert smoke_build.player_files(executable) == []
