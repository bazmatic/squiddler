"""The flocker_flee task: scared birds are the learner's agents, calm ones fly the shipped hunt brain."""
import os
from types import SimpleNamespace

import numpy as np
import pytest

os.environ.setdefault('SDL_VIDEODRIVER', 'dummy')

from learning.adapters.flocker_scenario import FlockerEnvironment

HORIZON = 2.


@pytest.fixture
def flee():
    from learning.adapters.flocker_flee_scenario import FleeEnvironment
    env = FleeEnvironment(horizon=HORIZON)
    snapshot = env.reset(301, level=11, team_size=4)
    yield env, snapshot
    env.close()


def idle():
    return (0., 0., 0., 0, 0, 0, 0)


def learning(env, snapshot):
    """The birds whose decision the learner is scored on."""
    adapter = env.adapter
    return {i for i, x in snapshot.observations.items() if any(adapter.enabled(x, idle(), snapshot.masks[i]))}


def test_a_flee_episode_opens_with_a_scared_flock(flee):
    env, snapshot = flee
    live = {c.agent_id for c in env.team.members()}
    assert any(c.scared for c in env.team.members())
    calm = env.team.members()[0]
    calm.fear, calm.scared = 0., False
    snapshot = env.snapshot()
    assert set(snapshot.observations) == live        # every bird is seen, so its memory is warm when it is scared
    assert learning(env, snapshot) == {c.agent_id for c in env.team.members() if c.scared}


def test_scared_birds_may_not_fire(flee):
    env, snapshot = flee
    while True:
        for masks in snapshot.masks.values():
            assert list(masks['fire']) == [True, False]
        result = env.step({i: idle() for i in snapshot.observations})
        snapshot = result.snapshot
        if result.terminated or result.truncated:
            break


def test_the_opponent_survives_the_episode(flee):
    env, snapshot = flee
    while True:
        result = env.step({i: idle() for i in snapshot.observations})
        snapshot = result.snapshot
        if result.terminated or result.truncated:
            break
    assert result.truncated and not result.terminated
    assert all(ship.active for ship in env.ships)


def test_calm_birds_earn_nothing(flee):
    env, snapshot = flee
    calm = env.team.members()[-1]
    while True:
        calm.fear, calm.scared = 0., False      # its neighbours' fear would spread back to it
        scared = [c for c in env.team.members() if c.scared]
        result = env.step({i: idle() for i in snapshot.observations})
        snapshot = result.snapshot
        assert result.agent_rewards.get(calm.agent_id, 0) == 0
        if any(result.agent_rewards.get(c.agent_id, 0) != 0 for c in scared):
            break
        assert not (result.terminated or result.truncated), 'no scared bird was paid'


def test_only_a_death_while_scared_counts_against_fleeing(flee):
    env, snapshot = flee
    first, second = [c for c in env.team.members() if c.scared][:2]
    for c in env.team.members():
        c.fear, c.scared = 0., False
    second.fear, second.scared = .45, True        # still scared, too little fear to spread
    env.step({i: idle() for i in snapshot.observations})
    assert second.scared and not first.scared
    env.enc.kill(first)
    env.enc.kill(second)
    result = env.step({i: idle() for i in env.snapshot().observations})
    assert result.events['scared_deaths'] == 1


def test_the_baseline_flies_scared_birds_with_the_hunt_brain_holding_fire():
    from learning.adapters.flocker_flee_scenario import FIRE, FleeEnvironment
    env = FleeEnvironment(horizon=HORIZON, scripted=True)
    try:
        snapshot = env.reset(301, level=11, team_size=4)
        while True:
            scared = {i for i, m in snapshot.masks.items() if m['flees'][0]}
            result = env.step({})
            assert all(env.action_trace[-1][str(i)][FIRE] == 0 for i in scared)
            snapshot = result.snapshot
            if result.terminated or result.truncated:
                break
    finally:
        env.close()


def test_hunt_training_birds_feel_no_fear_and_its_record_says_so():
    from learning.adapters import flocker_flee_scenario, flocker_scenario
    env = FlockerEnvironment(horizon=HORIZON)
    try:
        env.reset(301, level=11, team_size=4)
        assert not any(t.NAME == 'feelsFear' for c in env.team.members() for t in c.traits)
    finally:
        env.close()
    recorded = lambda adapter: {n for n, _ in adapter.metadata(SimpleNamespace(horizon=HORIZON))['creature']['traits']}
    assert 'feelsFear' not in recorded(flocker_scenario)
    assert 'feelsFear' in recorded(flocker_flee_scenario)
