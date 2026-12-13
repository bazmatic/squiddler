"""The flocker_flee task: scared birds are the learner's agents, calm ones fly the shipped hunt brain."""
import math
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


def shoot_dead(env, victim):
    """The hunter's shot kills `victim`, as one of its rounds would."""
    from entities.projectile import Projectile
    assert env.enc.shoot(Projectile(victim.get_pos(), 0., source='hunter'))
    assert not victim.active


def scare(env, snapshot):
    """A bird is shot dead and the fear trait scares its neighbours; the snapshot after that."""
    shoot_dead(env, env.team.members()[0])
    result = env.step({i: idle() for i in snapshot.observations})
    assert any(c.scared for c in env.team.members())
    return result.snapshot


def test_a_flee_episode_opens_calm_until_the_hunter_kills_a_bird(flee):
    env, snapshot = flee
    live = {c.agent_id for c in env.team.members()}
    assert len(live) == 4 and not any(c.scared for c in env.team.members())
    assert set(snapshot.observations) == live        # every bird is seen, so its memory is warm when it is scared
    assert learning(env, snapshot) == set()
    snapshot = scare(env, snapshot)
    assert set(snapshot.observations) == {c.agent_id for c in env.team.members()}
    assert learning(env, snapshot) == {c.agent_id for c in env.team.members() if c.scared}


def _opening_paid(direction):
    """What a scared bird earns, on the opening reward alone, for one decision flown `direction` (+1 away from the
    hunter, -1 towards it) at 1.5 px a frame."""
    from learning.adapters.flocker_flee_scenario import FleeEnvironment
    from learning.flocker_flee_rewards import DEFAULTS
    env = FleeEnvironment(horizon=HORIZON, rewards={n: (v if n == 'opening_reward' else 0.) for n, v in DEFAULTS.items()})
    try:
        snapshot = env.reset(301, level=11, team_size=4)
        bird = env.team.members()[0]
        bird.fear, bird.scared = 1., True
        hunter = env.ships[0]
        dx, dy = bird.x-hunter.x, bird.y-hunter.y
        norm = math.hypot(dx, dy)
        step = direction*1.5/norm
        start, frame = bird.get_pos(), [0]
        original = env.enc.step

        def flown(dt):
            original(dt)
            frame[0] += 1
            bird.x, bird.y = start[0]+dx*step*frame[0], start[1]+dy*step*frame[0]
        env.enc.step = flown
        result = env.step({i: idle() for i in snapshot.observations})
        assert bird.active
        return result.agent_rewards.get(bird.agent_id, 0)
    finally:
        env.close()


def test_a_scared_bird_is_paid_for_getting_away_from_the_hunter():
    assert _opening_paid(+1) > 0
    assert _opening_paid(-1) < 0


def test_scared_birds_may_not_fire(flee):
    env, snapshot = flee
    snapshot = scare(env, snapshot)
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


@pytest.mark.parametrize('seed', (300, 302))
def test_the_opponent_flies_in_flee_trials(seed):
    """The hunter must not be frozen (an out-of-range health reading froze its pilot): it moves on most decisions."""
    from learning.adapters.crawler_scenario import TRAIN_LEVELS
    from learning.adapters.flocker import load_policy
    from learning.adapters.flocker_flee_scenario import FleeEnvironment, HUNT_BRAIN
    policy = load_policy(str(HUNT_BRAIN))
    env = FleeEnvironment(horizon=10.)
    try:
        snapshot = env.reset(seed, level=TRAIN_LEVELS[0], team_size=6)
        ship, last, states, still, total = env.ships[0], env.ships[0].get_pos(), {}, 0, 0
        done = False
        while not done:
            actions = {}
            for i, x in snapshot.observations.items():
                actions[i], states[i] = policy.choose(x, states.get(i, policy.initial_state()), snapshot.masks[i], True, None)
            result = env.step(actions)
            here = ship.get_pos()
            still += math.dist(here, last) < 1.
            last, total = here, total+1
            snapshot, done = result.snapshot, result.terminated or result.truncated
        assert total and still/total < .5
    finally:
        env.close()


def test_calm_birds_earn_nothing(flee):
    env, snapshot = flee
    snapshot = scare(env, snapshot)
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
    snapshot = scare(env, snapshot)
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
        snapshot = scare(env, env.reset(301, level=11, team_size=4))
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
