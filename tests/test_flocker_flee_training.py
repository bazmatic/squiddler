"""The flocker_flee task: scared birds are the learner's agents, calm ones fly the shipped hunt brain."""
import os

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


def test_a_flee_episode_opens_with_a_scared_flock(flee):
    env, snapshot = flee
    scared = {c.agent_id for c in env.team.members() if c.scared}
    assert scared
    assert set(snapshot.observations) == scared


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
    calm = env.team.members()[0]
    calm.fear, calm.scared = 0., False
    result = env.step({i: idle() for i in env.snapshot().observations})
    assert result.agent_rewards.get(calm.agent_id, 0) == 0


def test_hunt_training_birds_feel_no_fear():
    env = FlockerEnvironment(horizon=HORIZON)
    try:
        env.reset(301, level=11, team_size=4)
        assert not any(t.NAME == 'feelsFear' for c in env.team.members() for t in c.traits)
    finally:
        env.close()
