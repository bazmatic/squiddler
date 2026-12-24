"""Input handler for processing keyboard and controller input.

This module provides the InputHandler class that processes keyboard and controller
input and maps them to game commands without side effects.
"""

import re

import pygame
from pygame._sdl2 import controller as sdl_controller
from typing import Dict, List, Optional, Tuple
from entities.command_recorder import CommandType
import config
from input.controller_layout import FIRE, NEXT_WEAPON, PAUSE, RESTART, THRUST, buttons_for

# SDL's D-pad names, as the hat values pygame reports (y is +1 for up)
_DPAD_HATS = {'dpup': (0, 1), 'dpdown': (0, -1), 'dpleft': (-1, 0), 'dpright': (1, 0)}
# Where SDL finds a control on a pad: button 'b3', axis 'a4' (perhaps half of it, '+a4', or inverted, 'a4~'), hat 'h0.1'
_RAW_CONTROL = re.compile(r'([+-]?)([abh])(\d+)(?:\.(\d+))?(~?)')
_HAT_BITS = dict(zip((1, 4, 8, 2), _DPAD_HATS.values()))     # SDL's bit for each hat direction

# The common raw layout, for pads SDL can't name
_FALLBACK_BUTTON_NAMES = {0: 'a', 1: 'b', 2: 'x', 3: 'y', 4: 'leftshoulder', 5: 'rightshoulder', 6: 'back', 7: 'start'}
_FALLBACK_MAPPING = {
    **{name: f'b{button}' for button, name in _FALLBACK_BUTTON_NAMES.items()},
    'leftx': 'a0', 'rightx': 'a2', 'lefttrigger': 'a4', 'righttrigger': 'a5',
    'dpup': 'h0.1', 'dpright': 'h0.2', 'dpdown': 'h0.4', 'dpleft': 'h0.8',
}


def menu_direction(event: 'pygame.event.Event') -> Tuple[int, int]:
    """Where a D-pad or stick event points, as (dx, dy) with dy positive downward; (0, 0) for a stick at rest
    or any other event."""
    if event.type == pygame.JOYHATMOTION:
        return event.value[0], -event.value[1]
    if event.type == pygame.JOYAXISMOTION and event.axis in (0, 1, 2, 3) and abs(event.value) > config.CONTROLLER_DEADZONE:
        step = 1 if event.value > 0 else -1
        return (step, 0) if event.axis in (0, 2) else (0, step)
    return 0, 0

class InputHandler:
    """Handles keyboard and controller input and maps them to commands.
    
    This class processes keyboard and controller input and returns a list of commands
    without executing any game logic, following the Single Responsibility Principle.
    
    Attributes:
        key_mappings: Dictionary mapping key combinations to command types.
        controllers: List of active pygame joystick objects.
    """
    
    def __init__(self, settings=None):
        """Initialize input handler with key mappings and controller support.

        Args:
            settings: The player's UserSettings, read for the left-handed controller layout; None for the standard one.
        """
        self.settings = settings
        # Map key combinations to command types
        # Each entry maps a tuple of key codes to a CommandType
        self.key_mappings = {
            (pygame.K_LEFT, pygame.K_a, pygame.K_j): CommandType.ROTATE_LEFT,
            (pygame.K_RIGHT, pygame.K_d, pygame.K_l): CommandType.ROTATE_RIGHT,
            (pygame.K_UP, pygame.K_w, pygame.K_i): CommandType.APPLY_THRUST,
            (pygame.K_DOWN, pygame.K_s): CommandType.ACTIVATE_SHIELD,
        }
        
        # Track active controllers
        self.controllers: List[pygame.joystick.Joystick] = []
        self._mapping_cache: Dict[int, Dict[str, str]] = {}
        self._fire_held: set = set()       # controllers whose fire button must be let go before it fires
        self._initialize_controllers()
    
    def _initialize_controllers(self) -> None:
        """Initialize all connected controllers."""
        self.controllers = []
        joystick_count = pygame.joystick.get_count()
        for i in range(joystick_count):
            joystick = pygame.joystick.Joystick(i)
            joystick.init()
            self.controllers.append(joystick)
    
    def _sdl_mapping(self, controller) -> Dict[str, str]:
        """SDL's name for each control ('a', 'dpup', 'lefttrigger', ...) -> where it is on this pad ('b0', 'h0.1', 'a4').

        Empty when SDL doesn't recognise the pad.
        """
        instance_id = controller.get_instance_id()
        if instance_id not in self._mapping_cache:
            mapping = {}
            try:
                if not sdl_controller.get_init():
                    sdl_controller.init()
                mapping = sdl_controller.Controller.from_joystick(controller).get_mapping()
            except (pygame.error, TypeError):
                pass  # not a pad SDL can describe
            self._mapping_cache[instance_id] = mapping
        return self._mapping_cache[instance_id]

    def _button_names(self) -> Dict[int, str]:
        """Raw button number -> SDL's standard name ('a', 'start', 'dpup', ...) for the first controller.

        Empty when SDL doesn't recognise the pad; callers then fall back to raw button numbers.
        """
        if not self.controllers:
            return {}
        return {int(raw[1:]): name for name, raw in self._sdl_mapping(self.controllers[0]).items()
                if raw.startswith('b') and raw[1:].isdigit()}

    def _control_value(self, controller, name: str) -> float:
        """How far a named control is pushed: 0 or 1 for a button, -1 to 1 for an axis, 0 if the pad hasn't got it."""
        mapping = self._sdl_mapping(controller) or _FALLBACK_MAPPING
        match = _RAW_CONTROL.fullmatch(mapping.get(name, ''))
        if match is None:
            return 0.0
        half, kind, index, hat_bit, inverted = match.groups()
        index = int(index)
        if kind == 'b':
            return float(index < controller.get_numbuttons() and bool(controller.get_button(index)))
        if kind == 'h':
            dx, dy = _HAT_BITS[int(hat_bit)]
            x, y = controller.get_hat(index) if index < controller.get_numhats() else (0, 0)
            return float(x * dx + y * dy > 0)
        value = controller.get_axis(index) if index < controller.get_numaxes() else 0.0
        return -value if bool(inverted) != (half == '-') else value

    def _is_doing(self, controller, job: str) -> bool:
        """Whether any of the buttons for a flight job is down."""
        left_handed = bool(self.settings and self.settings.left_handed_controller)
        return any(self._control_value(controller, name) > config.CONTROLLER_TRIGGER_THRESHOLD
                   for name in buttons_for(job, left_handed))

    def dpad_button_as_hat(self, event: 'pygame.event.Event') -> 'pygame.event.Event':
        """Turn a D-pad press from a pad that reports its D-pad as buttons into the hat event menus listen for."""
        if event.type != pygame.JOYBUTTONDOWN:
            return event
        hat = _DPAD_HATS.get(self._button_names().get(event.button))
        if hat is None:
            return event
        return pygame.event.Event(pygame.JOYHATMOTION, joy=event.joy, instance_id=event.instance_id, hat=0, value=hat)

    def controller_button_name(self, button: int) -> Optional[str]:
        """SDL's standard name for a raw button ('a', 'start', 'leftshoulder', ...), or None for an unknown button."""
        if not self.controllers:
            return None
        names = self._button_names()
        return names.get(button) if names else _FALLBACK_BUTTON_NAMES.get(button)

    def held_direction(self) -> Tuple[int, int]:
        """Where the first controller's D-pad or left stick is held right now, as (dx, dy) with dy positive downward."""
        if not self.controllers:
            return 0, 0
        controller = self.controllers[0]
        if controller.get_numhats():
            x, y = controller.get_hat(0)
            if x or y:
                return x, -y
        for raw, name in self._button_names().items():
            if name in _DPAD_HATS and raw < controller.get_numbuttons() and controller.get_button(raw):
                x, y = _DPAD_HATS[name]
                return x, -y
        if controller.get_numaxes() > 1:
            x, y = controller.get_axis(0), controller.get_axis(1)
            if max(abs(x), abs(y)) > config.CONTROLLER_DEADZONE:
                if abs(x) >= abs(y):
                    return (1 if x > 0 else -1), 0
                return 0, (1 if y > 0 else -1)
        return 0, 0

    def get_controllers(self) -> List[pygame.joystick.Joystick]:
        """Get list of active controllers.
        
        Returns:
            List of active pygame joystick objects.
        """
        return self.controllers
    
    def add_controller(self, joystick_id: int) -> None:
        """Add a newly connected controller.
        
        Args:
            joystick_id: The ID of the joystick to add.
        """
        if joystick_id < pygame.joystick.get_count():
            joystick = pygame.joystick.Joystick(joystick_id)
            joystick.init()
            if joystick not in self.controllers:
                self.controllers.append(joystick)
    
    def remove_controller(self, instance_id: int) -> None:
        """Remove a disconnected controller.

        Args:
            instance_id: The instance ID from the JOYDEVICEREMOVED event.
        """
        self.controllers = [
            ctrl for ctrl in self.controllers
            if ctrl.get_instance_id() != instance_id
        ]
    
    def _controller_at(self, index: int):
        """The controller driving a player's ship, or None when that player has none."""
        return self.controllers[index] if 0 <= index < len(self.controllers) else None

    def process_controller_input(self, index: int = 0) -> List[CommandType]:
        """Process controller input and return detected commands.
        
        Returns:
            List of CommandType values detected from controller input.
            Returns empty list when no controller input is detected.
        """
        commands = []
        
        controller = self._controller_at(index)
        if controller is None:
            return commands
        
        # Either stick turns the ship (the left one wins if both are pushed), and so does the D-pad
        turn = self._control_value(controller, 'dpright') - self._control_value(controller, 'dpleft')
        for stick in ('rightx', 'leftx'):
            value = self._control_value(controller, stick)
            if abs(value) > config.CONTROLLER_DEADZONE:
                turn = value
        if turn < 0:
            commands.append(CommandType.ROTATE_LEFT)
        elif turn > 0:
            commands.append(CommandType.ROTATE_RIGHT)

        if self._is_doing(controller, THRUST):
            commands.append(CommandType.APPLY_THRUST)
        
        return commands
    
    def process_input(self, keys: List[bool]) -> List[CommandType]:
        """Process keyboard and controller input and return detected commands.
        
        Args:
            keys: List of key states from pygame.key.get_pressed().
            
        Returns:
            List of CommandType values detected from current input.
            Returns empty list when no input is detected.
        """
        commands = []
        
        # Process keyboard input
        for key_codes, command_type in self.key_mappings.items():
            # Check if any of the mapped keys are pressed
            if any(keys[key_code] for key_code in key_codes):
                commands.append(command_type)
        
        # Process controller input and combine with keyboard
        controller_commands = self.process_controller_input()
        for cmd in controller_commands:
            if cmd not in commands:
                commands.append(cmd)
        
        return commands
    
    def is_controller_fire_pressed(self, index: int = 0) -> bool:
        """Whether any of a controller's fire buttons is down, and wasn't already down at ignore_held_fire()."""
        controller = self._controller_at(index)
        if controller is None:
            return False
        if not self._is_doing(controller, FIRE):
            self._fire_held.discard(controller.get_instance_id())
            return False
        return controller.get_instance_id() not in self._fire_held

    def ignore_held_fire(self) -> None:
        """Play is starting or resuming: a fire button still down from choosing a menu item must be let go first."""
        self._fire_held = {controller.get_instance_id() for controller in self.controllers
                           if self._is_doing(controller, FIRE)}
    
    def is_controller_shield_pressed(self, index: int = 0) -> bool:
        """Whether any of a controller's next-weapon buttons (the shield, in games without an inventory) is down."""
        controller = self._controller_at(index)
        return controller is not None and self._is_doing(controller, NEXT_WEAPON)
    
    def is_controller_menu_confirm_pressed(self, button: int) -> bool:
        """A or Start chooses the selected menu item."""
        return self.controller_button_name(button) in ('a', 'start')

    def is_controller_menu_cancel_pressed(self, button: int) -> bool:
        """B or Back leaves a menu."""
        return self.controller_button_name(button) in ('b', 'back')

    def is_controller_restart_pressed(self, button: int) -> bool:
        """Back (- on Nintendo pads) retries the current level."""
        return self.controller_button_name(button) in buttons_for(RESTART)

    def is_controller_quit_pressed(self, button: int) -> bool:
        """Start (+ on Nintendo pads) pauses play and asks whether to quit; pressed again, it resumes."""
        return self.controller_button_name(button) in buttons_for(PAUSE)
    
    def get_controller_menu_navigation(self) -> Optional[str]:
        """Get controller menu navigation direction.
        
        Checks d-pad buttons and analog stick Y-axis for up/down navigation.
        
        Returns:
            "up" if d-pad up or stick up is pressed, "down" if d-pad down or stick down is pressed,
            None otherwise.
        """
        if not self.controllers:
            return None
        
        controller = self.controllers[0]
        num_axes = controller.get_numaxes()
        num_buttons = controller.get_numbuttons()
        
        # D-pad as a hat
        for hat in range(controller.get_numhats()):
            hat_y = controller.get_hat(hat)[1]
            if hat_y:
                return "up" if hat_y > 0 else "down"

        # D-pad as buttons: SDL's layout when it knows the pad, else the common 11=up, 12=down
        buttons = {name: raw for raw, name in self._button_names().items()}
        up_button = buttons.get('dpup', 11)
        down_button = buttons.get('dpdown', 12)
        if up_button < num_buttons and controller.get_button(up_button):
            return "up"
        if down_button < num_buttons and controller.get_button(down_button):
            return "down"
        
        # Check analog stick Y-axis (axis 1 for left stick, axis 3 for right stick)
        # Negative Y = up, positive Y = down
        left_stick_y = controller.get_axis(1) if num_axes > 1 else 0.0
        right_stick_y = controller.get_axis(3) if num_axes > 3 else 0.0
        
        # Use whichever stick has input above deadzone (prioritize left stick)
        stick_y = 0.0
        if abs(left_stick_y) > config.CONTROLLER_DEADZONE:
            stick_y = left_stick_y
        elif abs(right_stick_y) > config.CONTROLLER_DEADZONE:
            stick_y = right_stick_y
        
        if abs(stick_y) > config.CONTROLLER_DEADZONE:
            if stick_y < 0:
                return "up"
            elif stick_y > 0:
                return "down"
        
        return None


