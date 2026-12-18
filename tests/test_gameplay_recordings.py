"""Exercise a real MP4 through the live game controls, with SDL's dummy audio device."""
# ruff: noqa: F811 -- pytest injects the imported game fixture by name.
import time

import av
import numpy as np
import pygame

import config
import gameplay_recordings as movies
from tests.test_fun_menu import to_fun
from tests.test_replay_loop import game, key  # noqa: F401


def library(game):
    to_fun(game)
    game.fun_menu.selected_index = next(i for i, e in enumerate(game.fun_menu.entries) if e.key == 'recordings')
    key(game, pygame.K_RETURN)
    game.draw()
    assert game.recordings.open


def test_record_and_watch(game, tmp_path, monkeypatch):
    monkeypatch.setattr(movies, 'DIRECTORY', tmp_path)
    library(game)
    key(game, pygame.K_RETURN)
    assert game.recordings.armed and game.state == config.STATE_MENU
    game.state = config.STATE_PLAYING
    game.start_level()
    game.draw()
    assert game.recordings.recorder
    tone = pygame.mixer.Sound(buffer=b'\x00\x20' * 16000)
    tone.play()
    for _ in range(12):
        game.update(1)
        game.draw()
        time.sleep(.015)
    key(game, pygame.K_F8)
    path, = tmp_path.glob('*.mp4')
    with av.open(str(path)) as movie:
        assert len(list(movie.decode(video=0))) >= 2
    with av.open(str(path)) as movie:
        assert any(np.abs(frame.to_ndarray()).max() > .01 for frame in movie.decode(audio=0))
    before = game.profile_manager.get_active_level(), game.scoring.total_score
    library(game)
    key(game, pygame.K_DOWN)
    key(game, pygame.K_RETURN)
    key(game, pygame.K_DOWN)
    key(game, pygame.K_RETURN)
    game.draw()
    player = game.recordings.player
    assert player.speed == .5 and player.image is not None
    key(game, pygame.K_SPACE)
    assert player.paused
    game.draw()
    key(game, pygame.K_SPACE)
    assert not player.paused
    key(game, pygame.K_ESCAPE)
    assert game.recordings.player is None and game.recordings.open
    assert before == (game.profile_manager.get_active_level(), game.scoring.total_score)


def test_automatic_save_and_muted_playback(game, tmp_path, monkeypatch):
    monkeypatch.setattr(movies, 'DIRECTORY', tmp_path)
    game.state = config.STATE_PLAYING
    game.start_level()
    key(game, pygame.K_F8)
    game.draw()
    game.state = config.STATE_QUIT_CONFIRM
    game.draw()
    assert game.recordings.recorder
    game.state = config.STATE_MENU
    game.draw()
    assert not game.recordings.recorder
    game.user_settings.sound = False
    library(game)
    for k in (pygame.K_DOWN, pygame.K_DOWN, pygame.K_RETURN):
        key(game, k)
    assert game.recordings.player.channel is None
    game.recordings.player.started -= 10
    game.draw()
    assert game.recordings.player is None


def test_damaged_movie_does_not_leave_library(game, tmp_path, monkeypatch):
    monkeypatch.setattr(movies, 'DIRECTORY', tmp_path)
    (tmp_path / 'broken.mp4').write_bytes(b'broken')
    library(game)
    for k in (pygame.K_DOWN, pygame.K_DOWN, pygame.K_RETURN):
        key(game, k)
    game.draw()
    assert game.recordings.open and not game.recordings.player
    assert 'Could not play' in game.recordings.notice
