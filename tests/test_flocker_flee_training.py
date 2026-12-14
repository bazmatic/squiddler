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


# --- the scripted flee teacher ---

def _clear(maze, p, angle, reach):
    from creatures.traits.rooted import wall_between
    end = (p[0]+math.cos(angle)*reach, p[1]+math.sin(angle)*reach)
    return 20 < end[0] < 1332 and 20 < end[1] < 858 and not wall_between(p, end, maze)


def _fly_teacher(env, bird, decisions):
    """Fly `bird` on the teacher's turn and throttle alone, everything else held still (the hunter too)."""
    from physics.flocker_flight import advance
    from creatures.flocker_team import DECISION_FRAMES
    from learning.adapters.flocker import intention
    from learning.adapters.flocker_flee_scenario import teacher_action
    thrusters = next(t for t in bird.traits if t.NAME == 'thrusters')
    throttles = []
    for _ in range(decisions):
        intent = intention(teacher_action(env, bird.agent_id, idle()), bird.flocker_perched)
        throttles.append(intent.throttle)
        bird.controls.heading, bird.controls.turn, bird.controls.thrust = None, intent.turn, intent.throttle
        for _ in range(DECISION_FRAMES):
            advance(bird, thrusters, 1.)
    return throttles


def _scared_bird_facing_hunter(env, place):
    """The first bird, scared, at `place` (point, angle to the hunter), flying at the hunter 160 px ahead; the rest of
    the flock is out of the way."""
    (x, y), facing = place
    bird, hunter = env.team.members()[0], env.ships[0]
    for other in env.team.members()[1:]:
        env.enc.kill(other)
    bird.fear, bird.scared, bird.flocker_perched = 1., True, False
    bird.x, bird.y, bird.angle = x, y, math.degrees(facing)
    bird.vx, bird.vy = math.cos(facing)*1.5, math.sin(facing)*1.5
    hunter.x, hunter.y = x+math.cos(facing)*160, y+math.sin(facing)*160
    return bird, hunter


def test_the_flee_teacher_turns_a_scared_bird_away_and_opens_up(flee):
    """In open space, a scared bird flying at the hunter turns away at full throttle and gets further from it."""
    env, _ = flee
    maze = env.world.maze
    place = next(((p, a) for p in env.cells for a in np.linspace(0, math.tau, 12, endpoint=False)
                  if all(_clear(maze, p, b, 200) for b in np.linspace(0, math.tau, 24, endpoint=False))), None)
    assert place is not None, 'no open space on this level'
    bird, hunter = _scared_bird_facing_hunter(env, place)
    held, start = hunter.get_pos(), math.dist(bird.get_pos(), hunter.get_pos())
    throttles = _fly_teacher(env, bird, 20)
    assert min(throttles) > .9
    assert math.dist(bird.get_pos(), held) > start+30
    away = math.atan2(bird.y-held[1], bird.x-held[0])
    assert math.cos(math.radians(bird.angle)-away) > .7        # it ends up pointing away from the hunter


def test_the_flee_teacher_does_not_flee_into_a_wall(flee):
    """With the hunter ahead and a wall just behind, the bird turns along the wall rather than into it."""
    env, _ = flee
    maze = env.world.maze
    place = None
    for w in maze.walls:
        length = math.dist(w.start, w.end)
        if not w.active or length < 30:
            continue
        tx, ty = (w.end[0]-w.start[0])/length, (w.end[1]-w.start[1])/length
        mid = ((w.start[0]+w.end[0])/2, (w.start[1]+w.end[1])/2)
        for side in (1, -1):
            nx, ny = -ty*side, tx*side
            p = (mid[0]+nx*45, mid[1]+ny*45)
            facing = math.atan2(ny, nx)           # at the hunter, out from the wall
            if (maze.is_open(p, 15) and _clear(maze, p, facing, 200) and not _clear(maze, p, facing+math.pi, 150)
                    and (_clear(maze, p, facing+math.pi/2, 200) or _clear(maze, p, facing-math.pi/2, 200))):
                place = (p, facing)
                break
        if place:
            break
    assert place is not None, 'no wall with room around it on this level'
    bird, hunter = _scared_bird_facing_hunter(env, place)
    from learning.adapters.flocker_flee_teacher import escape_heading
    heading = escape_heading(bird, env.enc)
    assert _clear(maze, bird.get_pos(), math.radians(heading), 150)
    held, start = hunter.get_pos(), math.dist(bird.get_pos(), hunter.get_pos())
    _fly_teacher(env, bird, 15)
    assert math.dist(bird.get_pos(), held) > start


def test_the_flee_teacher_leaves_a_calm_bird_alone(flee):
    from learning.adapters.flocker_flee_scenario import teacher_action
    env, _ = flee
    bird = env.team.members()[0]
    assert not bird.scared
    action = (.3, -.4, .1, 0, 2, 5, 0)
    assert teacher_action(env, bird.agent_id, action) == action


def test_a_flee_run_starts_from_teacher_demonstrations_and_its_record_says_so():
    from learning.adapters import flocker_flee_scenario
    from learning.tasks import task
    assert task('flocker_flee').cli_defaults['bootstrap_episodes'] > 0
    record = flocker_flee_scenario.metadata(SimpleNamespace(horizon=HORIZON, bootstrap_episodes=48))
    assert record['teacher']['heads'] == ['turn', 'throttle']
