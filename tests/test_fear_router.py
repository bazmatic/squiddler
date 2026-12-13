"""A scared Flocker is flown by the flee brain and holds its fire; a calm one hunts."""
from types import SimpleNamespace

import numpy as np
import pytest

from learning.adapters import flocker as adapter
from learning.fear_router import FearRoutedPolicy, FearState


class Stub:
    """A brain that always answers its own mark in the turn head, and records the masks it was given."""
    def __init__(self, mark, spec=adapter.SPEC):
        self.mark, self.spec, self.calls, self.masks = mark, spec, 0, None
        self.mean, self.scale = np.zeros(len(spec.features),np.float32), np.ones(len(spec.features),np.float32)

    def initial_state(self):
        return 0

    def choose(self, senses, state, masks=None, greedy=True, rng=None, temperature=1.0):
        self.calls += 1
        self.masks = None if masks is None else {k: v.copy() for k,v in masks.items()}
        return (self.mark,0,0,0,0,0,0), state+1


def masks():
    return {name: np.ones(size,bool) for name,size in adapter.HEADS}


def bird(agent_id, scared=False):
    return SimpleNamespace(agent_id=agent_id, scared=scared, flocker_perched=False)


class Team:
    def __init__(self, *birds):
        self.birds, self.intents = list(birds), None

    def members(self):
        return self.birds

    def commit(self, intents):
        self.intents = intents


@pytest.fixture(autouse=True)
def fake_senses(monkeypatch):
    monkeypatch.setattr(adapter,'observe',lambda team,c: (np.zeros(len(adapter.FEATURES),np.float32),masks(),()))


def test_a_scared_bird_flees_and_holds_fire():
    hunt, flee = Stub(1.), Stub(2.)
    router = FearRoutedPolicy(hunt,flee)
    state = router.initial_state()
    state.scared = True
    given = masks()
    action, _ = router.choose(np.zeros(3),state,given)
    assert action[0] == 2.
    assert flee.masks['fire'].tolist() == [True,False]
    assert given['fire'].tolist() == [True,True]


def test_a_calm_bird_hunts():
    hunt, flee = Stub(1.), Stub(2.)
    router = FearRoutedPolicy(hunt,flee)
    action, state = router.choose(np.zeros(3),router.initial_state(),masks())
    assert action[0] == 1.
    assert hunt.masks['fire'].tolist() == [True,True]
    assert hunt.calls == flee.calls == 1
    assert isinstance(state,FearState)


def test_mismatched_specs_are_refused():
    other = adapter.SPEC.__class__('other',adapter.SPEC.features,adapter.SPEC.heads,version=1,continuous=adapter.SPEC.continuous)
    with pytest.raises(ValueError):
        FearRoutedPolicy(Stub(1.),Stub(2.,other))


def test_dead_birds_drop_out_of_the_router():
    team = Team(bird(1),bird(2))
    driver = adapter.FlockerDriver(FearRoutedPolicy(Stub(1.),Stub(2.)))
    driver.decide(team)
    assert set(driver.states) == {1,2}
    team.birds = [team.birds[0]]
    driver.decide(team)
    assert set(driver.states) == {1}


def test_the_driver_flies_scared_birds_with_the_flee_brain():
    team = Team(bird(1,scared=True),bird(2))
    driver = adapter.FlockerDriver(FearRoutedPolicy(Stub(1.),Stub(2.)))
    driver.decide(team)
    assert team.intents[1].turn != team.intents[2].turn


def test_without_a_flee_brain_scared_birds_keep_hunting():
    hunt = Stub(1.)
    team = Team(bird(1,scared=True))
    adapter.FlockerDriver(hunt).decide(team)
    assert hunt.calls == 1
    assert hunt.masks['fire'].tolist() == [True,True]
