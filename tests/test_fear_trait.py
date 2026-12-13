"""Fear: a shot Flocker frightens the birds near it, the fright spreads and drains away."""
import creatures
from creatures.traits.fear import FeelsFear
from entities.projectile import Projectile
from tests.creature_parts import encounter, target, world

FEAR = dict(radius=300., jolt=.8, spread=.6, calmSeconds=6., dangerSlowdown=.4, scaredAt=.5, calmAt=.2)


def bird(pos):
    c = creatures.build('flocker', pos)
    c.traits = tuple(t for t in c.traits if not isinstance(t, FeelsFear)) + (FeelsFear(**FEAR),)
    return c


def kill(enc, victim):
    assert enc.shoot(Projectile(victim.get_pos(), 0.))
    assert not victim.active


def test_killing_a_flocker_scares_near_neighbours_only():
    dead, near, far = bird((1000., 500.)), bird((1100., 500.)), bird((600., 500.))
    enc = encounter(dead, near, far)
    enc.step(1.)
    kill(enc, dead)
    enc.step(1.)
    assert near.scared is True
    assert far.fear == 0


def test_fear_spreads_to_birds_beyond_the_shot():
    dead, near, far = bird((1000., 500.)), bird((1200., 500.)), bird((1450., 500.))
    enc = encounter(dead, near, far)
    enc.step(1.)
    kill(enc, dead)
    enc.step(1.)
    enc.step(1.)
    assert 0 < far.fear < near.fear


def test_a_bird_out_of_danger_calms_within_ten_seconds():
    c = bird((1000., 500.))
    enc = encounter(c)
    enc.step(1.)
    seen = []
    c.body.on_event = lambda creature, name: seen.append(name)
    c.fear = 1.
    for _ in range(600):
        enc.step(1.)
    assert c.scared is False
    assert 'calmed' in seen


def test_a_chased_bird_still_calms():
    c = bird((1000., 500.))
    ship = target((1200., 500.))
    enc = encounter(c, world_=world(ship=ship))
    enc.step(1.)
    c.fear = 1.
    for _ in range(300):
        enc.step(1.)
    assert c.scared is True
    for _ in range(600):
        enc.step(1.)
    assert c.scared is False


def test_fear_stays_within_a_kind():
    dead = bird((1000., 500.))
    other = creatures.build('flocker', (1050., 500.))
    other.type = 'wolf'
    other.traits = (FeelsFear(**FEAR),)
    enc = encounter(dead, other)
    enc.step(1.)
    kill(enc, dead)
    enc.step(1.)
    assert other.fear == 0
