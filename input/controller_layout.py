"""Which controller buttons do what in flight. The input handler, the on-screen controls list and the restart hint
all read this one table. Buttons go by SDL's names, which mean the same on every pad."""
from typing import Tuple

THRUST, FIRE, NEXT_WEAPON, PAUSE, RESTART = 'Thrust', 'Fire', 'Next weapon', 'Pause / quit', 'Restart level'

# One hand flies and the other shoots. A/B and X/Y swap places between Xbox and Nintendo pads, so each pair shares a job.
_STANDARD = {
    THRUST: ('leftshoulder', 'lefttrigger', 'dpup'),
    FIRE: ('rightshoulder', 'righttrigger', 'a', 'b'),
    NEXT_WEAPON: ('x', 'y', 'dpdown'),
    PAUSE: ('start',),
    RESTART: ('back',),
}
_LEFT_HANDED = {     # the other hand flies and shoots
    **_STANDARD,
    THRUST: ('rightshoulder', 'righttrigger'),
    FIRE: ('leftshoulder', 'lefttrigger', 'dpup', 'a', 'b'),
}
JOBS = tuple(_STANDARD)

_LABELS = {'leftshoulder': 'L', 'lefttrigger': 'ZL', 'rightshoulder': 'R', 'righttrigger': 'ZR',
           'dpup': 'UP', 'dpdown': 'DOWN', 'start': 'START / +', 'back': 'BACK / -'}


def buttons_for(job: str, left_handed: bool = False) -> Tuple[str, ...]:
    """The buttons that do a job, by SDL's names."""
    return (_LEFT_HANDED if left_handed else _STANDARD)[job]


def buttons_label(job: str, left_handed: bool = False) -> str:
    """The buttons that do a job, as the player knows them: 'L / ZL / UP'."""
    return ' / '.join(_LABELS.get(name, name.upper()) for name in buttons_for(job, left_handed))
