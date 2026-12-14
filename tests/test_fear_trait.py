"""Fear: a shot Flocker frightens the birds near it, the fright spreads and drains away."""
import creatures
import enemy_kinds
from creatures.traits.fear import FeelsFear
from entities.projectile import Projectile
from tests.creature_parts import encounter, target, world

FEAR = dict(enemy_kinds.kind('flocker').traits)['feelsFear']    # the shipped numbers


def bird(pos):
    return creatures.build('flocker', pos)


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
    dead, near, far = bird((1000., 500.)), bird((1080., 500.)), bird((1330., 500.))
    assert 330 > FEAR['radius']
    enc = encounter(dead, near, far)
    enc.step(1.)
    kill(enc, dead)
    enc.step(1.)
    assert far.scared is True


def test_a_bird_launched_this_frame_is_not_scared_until_it_has_spawned():
    dead = bird((1000., 500.))
    enc = encounter(dead)
    enc.step(1.)
    newcomer = bird((1050., 500.))      # on the roster, its spawn hooks not run yet
    enc.roster.add(newcomer)
    kill(enc, dead)
    assert not newcomer.has_spawned
    enc.step(1.)
    assert newcomer.scared is False


def test_a_bird_out_of_danger_calms_within_five_seconds():
    c = bird((1000., 500.))
    enc = encounter(c)
    enc.step(1.)
    seen = []
    c.body.on_event = lambda creature, name: seen.append(name)
    c.fear = 1.
    for _ in range(5*60):
        enc.step(1.)
    assert c.scared is False
    assert 'calmed' in seen


def test_a_chased_bird_still_calms():
    c = bird((1000., 500.))
    ship = target((1200., 500.))
    enc = encounter(c, world_=world(ship=ship))
    enc.step(1.)
    c.fear = 1.
    for _ in range(5*60):
        enc.step(1.)
    assert c.scared is True
    for _ in range(4*60):         # 9 s in all: about 7.5 s to calm in danger, and a margin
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
