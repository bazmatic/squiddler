"""Fear: a creature that is frightened (its neighbour was shot) passes the fright on to those near it, and calms down
slowly, more slowly while it is still in danger."""
import math

from creatures.trait import Trait
from creatures.traits.rooted import wall_between
from learning.flocker_threat import danger, hostile_shots

SIGHT = 550.


def _fear_trait(c):
    return next((t for t in c.traits if isinstance(t, FeelsFear)), None)


def startle(c, enc) -> None:
    """`c` was hit: jolt every live creature of its kind that feels fear, within reach, more the nearer it is. One not
    yet spawned (launched this frame) has no fear yet and is left alone."""
    own = _fear_trait(c)
    if own is None:
        return
    for other in enc.creatures():
        if (other is c or not other.active or not other.has_spawned or other.type != c.type
                or _fear_trait(other) is None):
            continue
        d = math.dist(c.get_pos(), other.get_pos())
        if d <= own.radius:
            other.fear = min(1., max(other.fear, own.jolt * (1 - .5 * d / own.radius)))


def foes(c, enc) -> list:
    """Every live hostile of `c`: the player's ship, the hunter and the creatures of the other side."""
    found = [enc.world.ship, enc.world.hunter]
    found += [o for o in enc.creatures() if o.active and o.allegiance != c.allegiance]
    return [foe for foe in found if foe is not None and getattr(foe, 'active', True)]


def in_sight(c, enc) -> bool:
    """Whether the player's ship, the hunter or a creature of the other side is near and not behind a wall."""
    return any(math.dist(c.get_pos(), foe.get_pos()) <= SIGHT
               and not wall_between(c.get_pos(), foe.get_pos(), enc.world.maze) for foe in foes(c, enc))


def in_danger(c, enc) -> bool:
    """Whether a foe is in sight or a hostile shot is about to hit."""
    return in_sight(c, enc) or any(danger(c, shot) for shot in hostile_shots(enc))


class FeelsFear(Trait):
    """Fright (0 to 1) jolted by a neighbour's hit, spread to creatures near the frightened, and drained over
    `calmSeconds`, `dangerSlowdown` times as fast while in danger. Scared from `scaredAt`, calm again below `calmAt`."""
    NAME = 'feelsFear'
    CROWD = True

    def __init__(self, radius: float = 300., jolt: float = 1., spread: float = .6, calmSeconds: float = 3.75,
                 dangerSlowdown: float = .4, scaredAt: float = .5, calmAt: float = .2):
        self.radius, self.jolt, self.spread, self.calm_seconds = radius, jolt, spread, calmSeconds
        self.danger_slowdown, self.scared_at, self.calm_at = dangerSlowdown, scaredAt, calmAt

    def on_spawn(self, c, enc):
        c.fear = 0.
        c.scared = False

    def on_event(self, c, name, enc):
        if name == 'hit':
            startle(c, enc)

    def on_crowd(self, creatures, enc, dt):
        before = {id(c): c.fear for c in creatures}
        for source in creatures:
            if before[id(source)] <= self.scared_at:
                continue
            for c in creatures:
                if c is not source and math.dist(source.get_pos(), c.get_pos()) <= self.radius:
                    c.fear = max(c.fear, self.spread * before[id(source)])
        for c in creatures:
            rate = dt / (self.calm_seconds * 60.) * (self.danger_slowdown if in_danger(c, enc) else 1.)
            c.fear = min(1., max(0., c.fear - rate))
            if not c.scared and c.fear >= self.scared_at:
                c.scared = True
                c.emit('scared', enc)
            elif c.scared and c.fear < self.calm_at:
                c.scared = False
                c.emit('calmed', enc)
