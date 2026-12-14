"""The scripted flee teacher: how a scared Flocker should fly, for the flee network to copy before it learns by reward.

It owns movement only. A scared bird steers towards the best of a ring of escape headings, at full throttle: a heading
scores for pointing away from the nearest live hostile (fear.foes, as the flee reward) and for the room ahead of it,
weighted well above pointing away, so a bird keeps clear of walls and one with a wall at its back turns along it. Every other head is the policy's own."""
import math

from creatures.flocker_team import offset
from creatures.traits.rooted import wall_between

HEADINGS = 12               # candidate headings, every 30 degrees
REACH = 250.                # pixels of room looked for ahead of a heading
ROOM_STEPS = 10             # the room is measured in REACH/ROOM_STEPS pieces
ROOM_WEIGHT = 3.            # how much a heading's room counts against pointing straight away
FULL_TURN = 20.             # degrees of heading error from which the turn is saturated
SATURATED = 2.              # the pre-tanh activation of a full turn or full throttle (tanh 2 = 0.96)
MARGIN = 10.                # pixels kept from the screen edge, which the bird bounces off


def _nearest_foe(c, enc):
    from creatures.traits.fear import foes
    return min((f.get_pos() for f in foes(c, enc)), key=lambda p: math.dist(c.get_pos(), p), default=None)


def room(c, heading, maze, width, height):
    """The share of REACH a bird at `c` can fly along `heading` (degrees) before a wall, a gate or the screen edge,
    for the whole width of its body: its centre and both sides must get through."""
    a = math.radians(heading)
    x, y = c.get_pos()
    ux, uy = math.cos(a), math.sin(a)
    for step in range(1, ROOM_STEPS+1):
        reach = REACH*step/ROOM_STEPS
        for side in (0., c.radius, -c.radius):
            start = (x-uy*side, y+ux*side)
            end = (start[0]+ux*reach, start[1]+uy*reach)
            if (not MARGIN <= end[0] <= width-MARGIN or not MARGIN <= end[1] <= height-MARGIN
                    or (maze is not None and (wall_between((x, y), start, maze) or wall_between(start, end, maze)))):
                return (step-1)/ROOM_STEPS
    return 1.


def escape_heading(c, enc):
    """The heading (degrees) a scared bird `c` should flee along, or None when it has no live hostile."""
    import config
    foe = _nearest_foe(c, enc)
    if foe is None:
        return None
    away = math.atan2(c.y-foe[1], c.x-foe[0])
    maze = enc.world.maze
    best, chosen = -math.inf, None
    for k in range(HEADINGS):
        heading = 360.*k/HEADINGS
        score = (math.cos(math.radians(heading)-away)
                 + ROOM_WEIGHT*room(c, heading, maze, config.SCREEN_WIDTH, config.SCREEN_HEIGHT))
        if score > best:
            best, chosen = score, heading
    return chosen


def teach(c, enc, action):
    """`action` with a scared bird's turn and throttle set to flee; a calm or perched bird's is left as it is."""
    if not getattr(c, 'scared', False) or getattr(c, 'flocker_perched', False):
        return action
    heading = escape_heading(c, enc)
    if heading is None:
        return action
    error = offset(heading-c.angle)
    turn = SATURATED*max(-1., min(1., error/FULL_TURN))
    return (turn, SATURATED, *tuple(action)[2:])
