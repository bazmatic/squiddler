"""Flee training for Flockers: real-game teams against the full-strength neural hunter, where a scared bird is the
learner's and a calm one flies the shipped hunt brain.

An episode opens with one bird shot dead, so its neighbours are scared through the fear trait itself. The learner
decides only for scared birds, which may not fire; every calm bird is flown by the frozen hunt brain, whose memory
of every bird keeps up each decision so a bird handed back hunts with a warm memory. A calm bird is absent from the
learner's decisions and earns nothing, so a handover is never an ending. The hunter cannot die: episodes run to the
horizon, and survival has to come from fleeing. The policy keeps the hunt brain's SPEC, so it starts from it and the
game's fear router can swap between the two (learning.fear_router).

This module is also the task's replay hooks module (open_environment)."""
from collections import Counter, defaultdict
import hashlib
import math
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

from creatures.flocker_team import DECISION_FRAMES
from creatures.traits.fear import in_sight
from learning.adapters import flocker_scenario
from learning.adapters.crawler_scenario import TRAIN_LEVELS, HOLDOUT_LEVELS
from learning.adapters.flocker import (SPEC, CRITIC_SIZE, FlockerDriver, enabled, load_policy,
                                       load_transfer_policy)
from learning.adapters.flocker_scenario import FlockerEnvironment, SHIP_PILOT
from learning import flocker_flee_rewards, flocker_rewards
from learning.flocker_flee_rewards import TABLE

INITIAL_STAGE = 1
IMITATION_HEADS = ()
HUNT_BRAIN = Path(__file__).resolve().parents[2]/'assets/neural/flocker.npz'
HUNTER_HEALTH = 10**9      # the opponent cannot die
# The trained flee policy is compared with the hunt brain flying the scared birds too: fleeing against not fleeing.
EVALUATION_MODES = ('trained', 'scripted')
_EVENTS = tuple(dict.fromkeys(flocker_rewards.TABLE.events+TABLE.events))


class FleeEnvironment(FlockerEnvironment):
    adapter = sys.modules[__name__]

    def __init__(self, horizon=30., arenas=None, scripted=False, muted=False, rewards=None, opponent=None,
                 hunt=None, **rest):
        """`scripted` (the evaluation's baseline) lets the hunt brain fly the scared birds as well."""
        self.flee_rewards = flocker_flee_rewards.validate(rewards or {})
        # The hunt scenario counts the events; it need count only those the flee table pays on.
        counting = dict(aim_progress_reward=0., threat_penalty=self.flee_rewards['threat_penalty'],
                        wall_collision_penalty=self.flee_rewards['wall_collision_penalty'])
        super().__init__(horizon=horizon, arenas=arenas, muted=muted, rewards=counting, opponent=opponent, fear=True,
                         **rest)
        self.baseline = scripted
        self.hunt = str(hunt or HUNT_BRAIN)
        self.hunt_policy = load_policy(self.hunt)

    def reset(self, seed, level=11, team_size=4, **rest):
        rest = dict(rest, stage=6, hunter_health=HUNTER_HEALTH)
        rest.setdefault('compact_group', True)      # a flock starts together, so the shot scares its neighbours
        super().reset(seed, level=level, team_size=team_size, **rest)
        self.driver = FlockerDriver(self.hunt_policy)
        self.ever_scared, self.spells, self.broken, self.break_times = set(), {}, set(), []
        self.acting = set()
        victim = self.rng.choice(self.team.members())
        victim.emit('hit', self.enc)
        self.enc.kill(victim)
        live = self.team.members()
        # The fear trait turns the jolt into scared birds now, with no time passing.
        fear = next(t for t in live[0].traits if t.NAME == 'feelsFear')
        fear.on_crowd(live, self.enc, 0.)
        self.living = {c.agent_id for c in live}
        self.track_fear()
        return self.snapshot()

    def snapshot(self):
        whole = super().snapshot()
        scared = {c.agent_id for c in self.team.members() if c.scared}
        masks = {}
        for i in scared:
            masks[i] = dict(whole.masks[i])
            masks[i]['fire'] = np.array([True, False])
        return type(whole)({i: whole.observations[i] for i in scared}, masks, whole.critic,
                           {i: whole.agent_critics[i] for i in scared})

    def step(self, actions):
        if self.finished:
            raise RuntimeError('step after episode ended')
        self.acting = {c.agent_id for c in self.team.members() if c.scared}
        joint = self.driver.actions(self.team)        # every bird's hunt memory keeps up
        if not self.baseline:
            for i in self.acting:
                joint.pop(i)
                if i in actions:
                    joint[i] = actions[i]
        return super().step(joint)

    def track_fear(self):
        """Note who is scared, when each spell of fear began, and when a scared bird first got out of sight."""
        members = self.team.members()
        live = {c.agent_id for c in members}
        for i in list(self.spells):
            if i not in live:
                self.end_spell(i)
        for c in members:
            i = c.agent_id
            if c.scared and i not in self.spells:
                self.spells[i] = self.frames
                self.ever_scared.add(i)
            elif not c.scared and i in self.spells:
                self.end_spell(i)

    def end_spell(self, i):
        # A spell that never broke sight counts for as long as it lasted.
        if i not in self.broken:
            self.break_times.append((self.frames-self.spells[i])/60)
        self.broken.discard(i)
        del self.spells[i]

    def sample_motion(self, events, approaches=None):
        super().sample_motion(events, approaches)
        self.track_fear()
        for c in self.team.members():
            i = c.agent_id
            if c.scared and not in_sight(c, self.enc):
                events[i]['unseen_decisions'] += 1/DECISION_FRAMES
                if i not in self.broken:
                    self.broken.add(i)
                    self.break_times.append((self.frames-self.spells[i])/60)

    @staticmethod
    def event_rows(birds=()):
        row = lambda: dict.fromkeys(_EVENTS, 0)
        return defaultdict(row, {i: row() for i in birds})

    def paid(self, events, approaches=None):
        """{scared bird: what its decision's events pay on the flee table}; a calm bird is paid nothing."""
        ids = [i for i in events if i in self.acting]
        paid = TABLE.pay([{e: events[i][e] for e in TABLE.events} for i in ids], self.flee_rewards)
        return Counter(dict(zip(ids, map(float, paid))))

    def events(self):
        live = {c.agent_id for c in self.team.members()}
        open_spells = [(self.frames-start)/60 for i, start in self.spells.items() if i not in self.broken]
        return dict(super().events(), ever_scared=len(self.ever_scared), scared_alive=len(self.ever_scared & live),
                    break_sight_times=self.break_times+open_spells)


def environment(**options):
    return FleeEnvironment(**options)


def environment_options(manifest):
    return dict(rewards=flocker_flee_rewards.from_manifest(manifest))


def metadata(args):
    rules = flocker_scenario.metadata(args)
    for practice in ('aiming_practice', 'combat_ramp'):
        del rules[practice]
    return dict(rules, flee_scenario_version=1, rewards=flocker_flee_rewards.from_args(args),
                hunter_health=HUNTER_HEALTH,
                hunt_sha256=hashlib.sha256(HUNT_BRAIN.read_bytes()).hexdigest())


def training_cases(iteration, count, stage, bootstrap=False, curriculum=None):
    return [dict(level=TRAIN_LEVELS[i%len(TRAIN_LEVELS)], seed=300+i, team_size=(4,6,8)[i%3])
            for i in range(iteration*count, (iteration+1)*count)]


def validation_cases():
    return [dict(level=n, seed=900+j, team_size=(4,6,8)[j%3]) for j, n in enumerate(HOLDOUT_LEVELS)]


def evaluation_cases(stage=None):
    return [dict(level=n, seed=seed, team_size=size)
            for n in HOLDOUT_LEVELS for seed in (1000, 1001) for size in (4, 6, 8)]


def _survival(row):
    return row.get('scared_alive', 0)/max(1, row.get('ever_scared', 0))


def _break_seconds(row):
    times = row.get('break_sight_times', [])
    return float(np.mean(times)) if times else 0.


def metrics(rows):
    times = [t for r in rows for t in r.get('break_sight_times', [])]
    return dict(episodes=len(rows), seconds=sum(r.get('seconds', 0) for r in rows),
                scared_survival=sum(r.get('scared_alive', 0) for r in rows)/max(1, sum(r.get('ever_scared', 0) for r in rows)),
                seconds_to_break_sight=float(np.mean(times)) if times else 0.,
                survival_fraction=float(np.mean([r.get('survival_fraction', 0) for r in rows])) if rows else 0.)


def selection_score(summary):
    return summary['scared_survival']-.02*summary['seconds_to_break_sight']


def promote(stage, summary):
    return stage


def compare(a, b):
    result = {}
    for key, measure in (('scared_survival', _survival), ('seconds_to_break_sight', _break_seconds)):
        values = np.array([measure(x)-measure(y) for x, y in zip(a['episodes'], b['episodes'])])
        samples = (np.random.default_rng(0).choice(values, (2000, len(values)), replace=True).mean(axis=1)
                   if len(values) else np.zeros(1))
        result[key] = dict(mean=float(values.mean()) if len(values) else 0.,
                           lower_95=float(np.quantile(samples, .025)), upper_95=float(np.quantile(samples, .975)))
    return result


# --- replay hooks (learning.replay) ---

def metadata_args(path, manifest):
    return SimpleNamespace(horizon=manifest['horizon'], opponent=path/'opponent.npz',
                           **flocker_flee_rewards.recovered_settings({'manifest': manifest}))


def open_environment(path, manifest):
    from learning.replay import check_rules
    check_rules(path, manifest, metadata, metadata_args=metadata_args)
    return environment(horizon=manifest['horizon'], arenas=manifest['arenas'], opponent=path/'opponent.npz',
                       **environment_options(manifest))


def status(env, job):
    e = env.events()
    return [f'FLOCKERS FLEEING — level {env.level} — {e["seconds"]:.1f}s',
            f'Alive {e["alive"]}/{env.team_size}   Scared now {sum(c.scared for c in env.team.members())}'
            f'   Ever scared {e["ever_scared"]}, alive {e["scared_alive"]}']
