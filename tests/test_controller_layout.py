"""Flying with a controller: every job has several buttons, found by SDL's names so they are right on any pad."""
from types import SimpleNamespace

import pygame
import pytest

import config
from entities.command_recorder import CommandType
from game_handlers.state_handlers import QuitConfirmStateHandler
from input.input_handler import _DPAD_HATS, InputHandler
from rendering.settings_menu import control_groups
from tests.test_replay_loop import game  # noqa: F401 - pytest fixture
from user_settings import UserSettings

LEFT, RIGHT, THRUST = CommandType.ROTATE_LEFT, CommandType.ROTATE_RIGHT, CommandType.APPLY_THRUST

# As SDL reports a PDP Faceoff Deluxe+ for Switch: the D-pad is buttons
SWITCH = {'a': 'b0', 'b': 'b1', 'x': 'b2', 'y': 'b3', 'back': 'b4', 'guide': 'b5', 'start': 'b6', 'leftstick': 'b7',
          'rightstick': 'b8', 'leftshoulder': 'b9', 'rightshoulder': 'b10', 'dpup': 'b11', 'dpdown': 'b12',
          'dpleft': 'b13', 'dpright': 'b14', 'leftx': 'a0', 'lefty': 'a1', 'rightx': 'a2', 'righty': 'a3',
          'lefttrigger': 'a4', 'righttrigger': 'a5'}
# An Xbox-style pad: the D-pad is a hat, and the left trigger comes before the right stick
XBOX = {'a': 'b0', 'b': 'b1', 'x': 'b2', 'y': 'b3', 'leftshoulder': 'b4', 'rightshoulder': 'b5', 'back': 'b6',
        'start': 'b7', 'guide': 'b8', 'dpup': 'h0.1', 'dpright': 'h0.2', 'dpdown': 'h0.4', 'dpleft': 'h0.8',
        'leftx': 'a0', 'lefty': 'a1', 'lefttrigger': 'a2', 'rightx': 'a3', 'righty': 'a4', 'righttrigger': 'a5'}
UNKNOWN = {}       # SDL can't describe it, so the common layout is assumed


class FakePad:
    """A joystick whose controls are pushed by SDL name; triggers rest at -1, as real ones do."""

    def __init__(self, mapping, instance_id=0):
        self.mapping, self.instance_id = mapping, instance_id
        self.release()

    def release(self):
        self.buttons, self.axes, self.hat = [0] * 20, [0.0] * 6, (0, 0)
        for name in ('lefttrigger', 'righttrigger'):
            if self.mapping.get(name, '')[1:].isdigit() and self.mapping[name][0] == 'a':
                self.axes[int(self.mapping[name][1:])] = -1.0

    def push(self, name, value=1.0):
        raw = self.mapping[name]
        if raw[0] == 'b':
            self.buttons[int(raw[1:])] = 1
        elif raw[0] == 'a':
            self.axes[int(raw[1:])] = value
        else:
            self.hat = _DPAD_HATS[name]

    def get_instance_id(self): return self.instance_id
    def get_numbuttons(self): return len(self.buttons)
    def get_button(self, index): return self.buttons[index]
    def get_numaxes(self): return len(self.axes)
    def get_axis(self, index): return self.axes[index]
    def get_numhats(self): return 1
    def get_hat(self, index): return self.hat


def plugged_in(mapping, left_handed=False):
    pygame.init()
    handler, pad = InputHandler(SimpleNamespace(left_handed_controller=left_handed)), FakePad(mapping)
    handler.controllers = [pad]
    handler._mapping_cache = {0: mapping}
    return handler, pad


def doing(handler):
    """Everything the ship is being told to do."""
    jobs = set(handler.process_controller_input())
    if handler.is_controller_fire_pressed():
        jobs.add('fire')
    if handler.is_controller_shield_pressed():
        jobs.add('next weapon')
    return jobs


SAME_FOR_BOTH_HANDS = {'dpleft': LEFT, 'dpright': RIGHT, 'a': 'fire', 'b': 'fire',
                       'x': 'next weapon', 'y': 'next weapon', 'dpdown': 'next weapon'}
STANDARD = {**SAME_FOR_BOTH_HANDS, 'leftshoulder': THRUST, 'lefttrigger': THRUST, 'dpup': THRUST,
            'rightshoulder': 'fire', 'righttrigger': 'fire'}
LEFT_HANDED = {**SAME_FOR_BOTH_HANDS, 'rightshoulder': THRUST, 'righttrigger': THRUST,
               'leftshoulder': 'fire', 'lefttrigger': 'fire', 'dpup': 'fire'}


@pytest.mark.parametrize('mapping', [SWITCH, XBOX], ids=['switch', 'xbox'])
@pytest.mark.parametrize('left_handed, layout', [(False, STANDARD), (True, LEFT_HANDED)], ids=['standard', 'left-handed'])
def test_each_button_does_its_one_job_on_every_pad(mapping, left_handed, layout):
    handler, pad = plugged_in(mapping, left_handed)
    assert doing(handler) == set()
    for name in mapping:
        if name in ('leftx', 'lefty', 'rightx', 'righty'):
            continue
        pad.release()
        pad.push(name)
        assert doing(handler) == ({layout[name]} if name in layout else set()), name


@pytest.mark.parametrize('mapping', [SWITCH, XBOX], ids=['switch', 'xbox'])
@pytest.mark.parametrize('stick', ['leftx', 'rightx'])
def test_either_stick_turns_but_a_nudge_does_not(mapping, stick):
    handler, pad = plugged_in(mapping)
    for value, expected in ((-0.6, {LEFT}), (0.6, {RIGHT}), (0.1, set()), (-0.1, set())):
        pad.release()
        pad.push(stick, value)
        assert doing(handler) == expected


def test_a_pad_sdl_does_not_know_still_flies():
    handler, pad = plugged_in(UNKNOWN)
    pad.buttons[4] = 1
    assert doing(handler) == {THRUST}
    pad.release()
    pad.buttons[5] = 1
    assert doing(handler) == {'fire'}
    pad.release()
    pad.hat = (-1, 0)
    assert doing(handler) == {LEFT}


@pytest.mark.parametrize('raw, value, pushed', [('+a4', 1, 1), ('-a4', -1, 1), ('a4~', -1, 1), ('a4~', 1, -1), ('b99', 1, 0)])
def test_half_inverted_and_missing_controls_read_correctly(raw, value, pushed):
    handler, pad = plugged_in({'lefttrigger': raw})
    pad.axes = [0, 0, 0, 0, value, 0]
    assert handler._control_value(pad, 'lefttrigger') == pushed


def test_a_fire_button_held_from_the_menu_fires_only_once_let_go():
    handler, pad = plugged_in(SWITCH)
    pad.push('a')
    handler.ignore_held_fire()
    assert not handler.is_controller_fire_pressed()
    pad.release()
    assert not handler.is_controller_fire_pressed()
    pad.push('a')
    assert handler.is_controller_fire_pressed()


def test_pause_and_restart_have_their_own_buttons():
    handler, _ = plugged_in(SWITCH)
    assert [n for n, raw in SWITCH.items() if raw[0] == 'b' and handler.is_controller_quit_pressed(int(raw[1:]))] == ['start']
    assert [n for n, raw in SWITCH.items() if raw[0] == 'b' and handler.is_controller_restart_pressed(int(raw[1:]))] == ['back']


def test_the_pause_button_pauses_and_then_resumes(game):  # noqa: F811
    game.input_handler, _ = plugged_in(SWITCH)
    game.state = config.STATE_PLAYING
    game.start_level()
    start = pygame.event.Event(pygame.JOYBUTTONDOWN, button=6, joy=0, instance_id=0)
    for state in (config.STATE_QUIT_CONFIRM, config.STATE_PLAYING):
        pygame.event.clear()
        pygame.event.post(start)
        game.handle_events()
        assert game.state == state


def test_a_still_confirms_quitting():
    handler, _ = plugged_in(SWITCH)
    calls = []
    fake = SimpleNamespace(input_handler=handler, quit_confirmation_selection=0, stop_autoplay=lambda: calls.append('stop'),
                           reset_scoring_to_profile_state=lambda: None, reset_quit_confirmation_selection=lambda: None)
    QuitConfirmStateHandler().handle_controller(pygame.event.Event(pygame.JOYBUTTONDOWN, button=0), fake)
    assert fake.state == config.STATE_MENU and calls == ['stop']


def test_the_left_handed_choice_is_saved_and_shown(tmp_path):
    path = tmp_path / 'player_settings.json'
    assert not UserSettings(path).left_handed_controller
    UserSettings(path).set_left_handed_controller(True)
    assert UserSettings(path).left_handed_controller
    standard, left = (dict((action, keys) for keys, action in dict(control_groups(hand))['CONTROLLER']) for hand in (False, True))
    assert (standard['Thrust'], standard['Fire']) == ('L / ZL / UP', 'R / ZR / A / B')
    assert (left['Thrust'], left['Fire']) == ('R / ZR', 'L / ZL / UP / A / B')
