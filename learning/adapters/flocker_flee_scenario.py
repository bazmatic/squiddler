"""Flee training for Flockers: real-game teams against the full-strength neural hunter, where a scared bird is the
learner's and a calm one flies the shipped hunt brain.

An episode opens with a calm flock hunting: fear comes only from the hunter's own shots, through the fear trait, as it
does mid-fight in the game. The learner sees every live bird from the start and keeps a memory of each, as the game's fear router runs the flee brain on
every bird every decision, so a bird is scared with a warm memory. Its action is used only for scared birds, which
may not fire; every calm bird is flown by the frozen hunt brain, whose memory of every bird keeps up each decision so
a bird handed back hunts with a warm memory. A calm bird's row is present but has every head disabled (its masks
carry `flees` False), so PPO scores nothing there and it earns nothing; a handover is never an ending. The hunter
is indestructible: episodes run to the horizon, and survival has to come from fleeing. The policy keeps the hunt brain's
SPEC, so it starts from it and the game's fear router can swap between the two (learning.fear_router).

A scared bird is paid for opening distance from the nearest live hostile (fear.foes, seen or not) by its own flight
in each decision: the hostile is held where it was when the decision began, as the hunt task's closing_pixels holds
its target.

Flee measures: scared_survival is 1 - (birds that died while scared / birds ever scared), so a death after calming is
not the flee policy's; opening_speed is the pixels a second scared birds opened from the nearest hostile by their own
flight over each spell's first 3 seconds (or all of it, if shorter), pooled over the time measured; seconds_to_break_sight is,
over spells of fear that did not end in death, how long a scared bird took to get out of every hostile's sight (the
whole spell, if it never did).

This module is also the task's replay hooks module (open_environment)."""
from collections import Counter, defaultdict
from dataclasses import asdict
import hashlib
import math
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

from creatures.flocker_team import DECISION_FRAMES
from creatures.traits.fear import foes, in_sight
from learning.adapters import flocker_scenario
from learning.adapters.crawler_scenario import TRAIN_LEVELS, HOLDOUT_LEVELS
from learning.adapters import flocker, flocker_flee_teacher
from learning.adapters.flocker import SPEC, CRITIC_SIZE, FlockerDriver, load_policy, load_transfer_policy
from learning.adapters.flocker_scenario import FlockerEnvironment, SHIP_PILOT
from learning import flocker_flee_rewards, flocker_rewards
from learning.flocker_flee_rewards import TABLE

INITIAL_STAGE = 1
# The scripted flee teacher (learning.adapters.flocker_flee_teacher) owns movement: its demonstrations are cloned onto
# the turn and throttle heads over the hunt brain's (the flee network only flies scared birds, so overwriting them is
# wanted), then rehearsed during PPO so the copy is not forgotten at once. Every other head stays the hunt brain's.
IMITATION_HEADS = ('turn', 'throttle')
IMITATION_EPOCHS = 4
IMITATION_REHEARSAL_WEIGHT = .1
HUNT_BRAIN = Path(__file__).resolve().parents[2]/'assets/neural/flocker.npz'
# The trained flee policy is compared with the hunt brain flying the scared birds too: fleeing against not fleeing.
EVALUATION_MODES = ('trained', 'scripted')
_EVENTS = tuple(dict.fromkeys(flocker_rewards.TABLE.events+TABLE.events))
FIRE = [name for name, _ in flocker.HEADS].index('fire')
OPENING_CLAMP = 20.        # pixels a decision, either way, as the hunt task's closing_pixels
OPENING_FRAMES = 180       # a spell's opening speed is measured over its first 3 seconds


def nearest_foe(c, enc):
    """Where the nearest live hostile of `c` is, or None."""
    return min((f.get_pos() for f in foes(c, enc)), key=lambda p: math.dist(c.get_pos(), p), default=None)


def opened(c, start, foe):
    """How far `c` has got from `foe` (held where it was) since it was at `start`; negative if it closed in."""
    return math.dist(c.get_pos(), foe)-math.dist(start, foe)


def enabled(x, action, masks):
    """A scared bird's heads as a hunting bird's; a calm bird (masks `flees` False) has none: its action is not used."""
    if not masks.get('flees', np.ones(1, bool))[0]:
        return [False]*len(flocker.HEADS)
    return flocker.enabled(x, action, masks)


class FleeEnvironment(FlockerEnvironment):
    adapter = sys.modules[__name__]

    def __init__(self, horizon=45., arenas=None, scripted=False, muted=False, rewards=None, opponent=None,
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
        rest = dict(rest, stage=6)
        rest.setdefault('compact_group', True)      # a flock starts together, so the shot scares its neighbours
        super().reset(seed, level=level, team_size=team_size, **rest)
        # The opponent cannot die, through the energy trait's own invulnerability; its health stays as the hunt task's,
        # because its pilot reads it (an out-of-range value freezes the ship).
        for ship in self.ships:
            ship.indestructible = True
        self.driver = FlockerDriver(self.hunt_policy)
        # spells: {scared bird: Spell}; opening: (pixels opened, frames measured) of the spells that have ended
        self.ever_scared, self.scared_deaths, self.spells, self.break_times = set(), set(), {}, []
        self.opening = (0., 0)
        self.acting, self.opening_from = set(), {}
        return self.snapshot()

    def snapshot(self):
        """Every live bird, as in the game; the flee brain never fires, and only a scared bird's decision counts."""
        whole = super().snapshot()
        scared = {c.agent_id for c in self.team.members() if c.scared}
        masks = {}
        for i, given in whole.masks.items():
            masks[i] = dict(given, fire=np.array([True, False]), flees=np.array([i in scared]))
        return type(whole)(whole.observations, masks, whole.critic, whole.agent_critics)

    def step(self, actions):
        if self.finished:
            raise RuntimeError('step after episode ended')
        self.acting = {c.agent_id for c in self.team.members() if c.scared}
        # Each scared bird's start and its nearest hostile's, held for the decision (see paid).
        self.opening_from = {}
        for c in self.team.members():
            foe = nearest_foe(c, self.enc) if c.agent_id in self.acting else None
            if foe is not None:
                self.opening_from[c.agent_id] = (c.get_pos(), foe)
        joint = self.driver.actions(self.team)        # every bird's hunt memory keeps up
        for i in self.acting:
            if self.baseline:
                # The baseline is the hunt brain with its fire masked off, as the game would fly it without a flee brain.
                joint[i] = tuple(0 if j == FIRE else a for j, a in enumerate(joint[i]))
            else:
                joint.pop(i)
                if i in actions:
                    joint[i] = actions[i]
        return super().step(joint)

    def track_fear(self):
        """Note who is scared, when each spell of fear began, and who died while scared."""
        members = self.team.members()
        live = {c.agent_id for c in members}
        for i in list(self.spells):
            if i not in live:
                # Died while scared: a flee failure, and its spell has no time to break sight.
                self.scared_deaths.add(i)
                self.end_spell(i)
        for c in members:
            i = c.agent_id
            if c.scared and i not in self.spells:
                self.spells[i] = Spell(self.frames)
                self.ever_scared.add(i)
            elif not c.scared and i in self.spells:
                self.break_times.append(self.spell_seconds(i))
                self.end_spell(i)

    def end_spell(self, i):
        spell = self.spells.pop(i)
        self.opening = (self.opening[0]+spell.opened, self.opening[1]+spell.frames)

    def spell_seconds(self, i):
        """How long spell `i` took to break sight; one that never did counts for as long as it has lasted."""
        spell = self.spells[i]
        return (self.frames-spell.start)/60 if spell.broke is None else spell.broke

    def sample_motion(self, events, approaches=None):
        super().sample_motion(events, approaches)
        self.track_fear()
        for c in self.team.members():
            i = c.agent_id
            if i in self.spells:
                self.spells[i].measure(c, self.enc)
            if c.scared and not in_sight(c, self.enc):
                events[i]['unseen_decisions'] += 1/DECISION_FRAMES
                spell = self.spells[i]
                if spell.broke is None:
                    spell.broke = (self.frames-spell.start)/60

    @staticmethod
    def event_rows(birds=()):
        row = lambda: dict.fromkeys(_EVENTS, 0)
        return defaultdict(row, {i: row() for i in birds})

    def paid(self, events, approaches=None):
        """{scared bird: what its decision's events pay on the flee table}; a calm bird is paid nothing. Called as the
        decision ends, it first counts how far each scared bird got from the hostile held where it was."""
        live = {c.agent_id: c for c in self.team.members()}
        for i, (start, foe) in self.opening_from.items():
            if i in live:
                events[i]['opening_pixels'] += max(-OPENING_CLAMP, min(OPENING_CLAMP, opened(live[i], start, foe)))
        self.opening_from = {}
        ids = [i for i in events if i in self.acting]
        paid = TABLE.pay([{e: events[i][e] for e in TABLE.events} for i in ids], self.flee_rewards)
        return Counter(dict(zip(ids, map(float, paid))))

    def events(self):
        return dict(super().events(), ever_scared=len(self.ever_scared), scared_deaths=len(self.scared_deaths),
                    break_sight_times=self.break_times+[self.spell_seconds(i) for i in self.spells],
                    opening_pixels=self.opening[0]+sum(s.opened for s in self.spells.values()),
                    opening_seconds=(self.opening[1]+sum(s.frames for s in self.spells.values()))/60)


class Spell:
    """One bird's spell of fear: when it began, when (seconds in) it first broke sight, and the pixels it opened from
    the nearest hostile by its own flight, frame by frame, over its first OPENING_FRAMES."""

    def __init__(self, start):
        self.start, self.broke = start, None
        self.opened, self.frames, self.last = 0., 0, None

    def measure(self, c, enc):
        if self.frames >= OPENING_FRAMES:
            return
        if self.last is not None:
            self.opened += opened(c, *self.last)
            self.frames += 1
        foe = nearest_foe(c, enc)
        self.last = None if foe is None else (c.get_pos(), foe)


def teacher_action(env, agent, action):
    """The scripted flee teacher's action for bird `agent` (learning.adapters.flocker_flee_teacher): a scared bird's
    turn and throttle flee; a calm bird's action is returned as it is."""
    c = next((c for c in env.team.members() if c.agent_id == agent), None)
    return action if c is None else flocker_flee_teacher.teach(c, env.enc, action)


def environment(**options):
    return FleeEnvironment(**options)


def environment_options(manifest):
    return dict(rewards=flocker_flee_rewards.from_manifest(manifest))


def metadata(args):
    # The hunt task refuses imitation; flee training starts from the teacher's demonstrations (IMITATION_HEADS).
    rules = flocker_scenario.metadata(SimpleNamespace(**dict(vars(args), bootstrap_episodes=0)))
    for practice in ('aiming_practice', 'combat_ramp'):
        del rules[practice]
    import enemy_kinds
    # Flee training builds the whole kind, fear and all.
    teacher = flocker_flee_teacher
    return dict(rules, flee_scenario_version=6, creature=asdict(enemy_kinds.kind('flocker')),
                teacher=dict(kind='scripted_flee', heads=list(IMITATION_HEADS), epochs=IMITATION_EPOCHS,
                             rehearsal_weight=IMITATION_REHEARSAL_WEIGHT, headings=teacher.HEADINGS,
                             reach=teacher.REACH, room_weight=teacher.ROOM_WEIGHT, full_turn=teacher.FULL_TURN,
                             saturated=teacher.SATURATED),
                rewards=flocker_flee_rewards.from_args(args),
                opponent_indestructible=True,
                hunt_sha256=hashlib.sha256(HUNT_BRAIN.read_bytes()).hexdigest())


def training_cases(iteration, count, stage, bootstrap=False, curriculum=None):
    return [dict(level=TRAIN_LEVELS[i%len(TRAIN_LEVELS)], seed=300+i, team_size=(4,6,8)[i%3])
            for i in range(iteration*count, (iteration+1)*count)]


def validation_cases():
    """24 trials, so a checkpoint is chosen on enough scared birds; seeds apart from the evaluation's."""
    return [dict(level=n, seed=seed, team_size=size)
            for n in HOLDOUT_LEVELS for seed in range(900, 904) for size in (6, 8)]


def evaluation_cases(stage=None):
    return [dict(level=n, seed=seed, team_size=size)
            for n in HOLDOUT_LEVELS for seed in (1000, 1001) for size in (4, 6, 8)]


def _survival(row):
    return 1-row.get('scared_deaths', 0)/max(1, row.get('ever_scared', 0))


def _break_seconds(row):
    times = row.get('break_sight_times', [])
    return float(np.mean(times)) if times else 0.


def _opening_speed(*rows):
    """Pixels a second opened, pooled over every spell's measured time, so a long spell counts more than a short one."""
    seconds = sum(r.get('opening_seconds', 0.) for r in rows)
    return sum(r.get('opening_pixels', 0.) for r in rows)/seconds if seconds else 0.


def metrics(rows):
    times = [t for r in rows for t in r.get('break_sight_times', [])]
    return dict(episodes=len(rows), seconds=sum(r.get('seconds', 0) for r in rows),
                scared_survival=1-sum(r.get('scared_deaths', 0) for r in rows)/max(1, sum(r.get('ever_scared', 0) for r in rows)),
                opening_speed=_opening_speed(*rows),
                seconds_to_break_sight=float(np.mean(times)) if times else 0.,
                survival_fraction=float(np.mean([r.get('survival_fraction', 0) for r in rows])) if rows else 0.)


def selection_score(summary):
    """Escaping, not outlasting the clock: surviving fear, and how fast a scared bird gets away."""
    return summary['scared_survival']+.01*summary['opening_speed']


def promote(stage, summary):
    return stage


def compare(a, b):
    result = {}
    for key, measure in (('scared_survival', _survival), ('opening_speed', _opening_speed),
                         ('seconds_to_break_sight', _break_seconds)):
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
            f'   Ever scared {e["ever_scared"]}, died scared {e["scared_deaths"]}']
