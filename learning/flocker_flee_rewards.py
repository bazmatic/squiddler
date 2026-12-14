"""The Flocker flee task's reward settings, declared once (see learning.reward_table); shared by CLI, replay and dashboard.

Each paying term pays on one event that learning.adapters.flocker_flee_scenario counts per scared bird per decision;
a calm bird earns nothing. There is no hit, kill, aim or volley reward: a scared bird is paid for getting away, and charged for closing in. A
Flocker's penalties are sizes, subtracted from its reward. The table's order is the order a run's manifest records them in.
"""
import math

from learning.reward_table import RewardKind, RewardTable, RewardTerm

REWARD, PENALTY = RewardKind.REWARD, RewardKind.PENALTY
_COEFFICIENT = 'Run-scoped Flocker flee reward coefficient.'

TABLE = RewardTable((
    RewardTerm('escape_reward', REWARD, .05, 'Escape reward',
               'Per decision a scared bird spends out of every hostile’s sight (sixths of a decision, per frame).',
               'unseen_decisions'),
    RewardTerm('opening_reward', REWARD, .01, 'Opening reward',
               'Per pixel a scared bird opens from the nearest hostile in a decision by its own flight (the hostile '
               'held where it was; at most 20 either way); closing in costs the same.', 'opening_pixels'),
    RewardTerm('threat_penalty', PENALTY, .2, 'Threat penalty',
               'Per decision a scared bird is in the line of fire: a hostile shot will pass within hitting distance in '
               'the next second.', 'threatened_decisions'),
    RewardTerm('death_penalty', PENALTY, 5., 'Death penalty',
               'Charged to a bird that dies while scared; a death after it has calmed does not count.', 'deaths'),
    RewardTerm('wall_collision_penalty', PENALTY, .5, 'Wall collision penalty',
               'Cost per actual wall impact of a scared bird; gentle perching costs nothing.', 'wall_impacts'),
    # Sixths of a decision: closing on a teammate (-1 to 1) or keeping in line with near ones (0 to 1), per frame.
    RewardTerm('cohesion_reward', REWARD, .02, 'Cohesion reward', _COEFFICIENT, 'cohesion'),
    RewardTerm('stuck_penalty', PENALTY, .05, 'Stuck penalty', _COEFFICIENT, 'stuck_decisions'),
), prefix='flee_', help_prefix='Flocker flee: ', signed=False)

DEFAULTS = TABLE.defaults
SETTINGS = TABLE.settings


def validate(values):
    result = dict(DEFAULTS, **values)
    if any(not math.isfinite(v) or v < 0 for v in result.values()):
        raise ValueError('Flocker flee reward settings must be finite and nonnegative')
    return result


def from_args(args):
    return validate({n:getattr(args,'flee_'+n,v) for n,v in DEFAULTS.items()})


def from_manifest(manifest):
    return validate(manifest.get('rewards',{}))


def recovered_settings(config):
    return {'flee_'+n:v for n,v in from_manifest(config.get('manifest',{})).items()}
