"""A rule that lets a hunt checkpoint fly a calm Flocker and a flee checkpoint fly a scared one.

`FearRoutedPolicy` looks like a `RecurrentPolicy` to everything that drives one (the game's `FlockerDriver`). Both
brains see every observation and keep their own memory in step with the world; the driver says whether the bird is
scared, and that alone chooses whose action is used. A scared bird holds its fire."""
from dataclasses import dataclass


@dataclass
class FearState:
    hunt: object
    flee: object
    scared: bool = False


class FearRoutedPolicy:
    def __init__(self, hunt, flee):
        if hunt.spec != flee.spec:
            raise ValueError('fear router brains must share one observation and action layout')
        self.hunt, self.flee = hunt, flee
        self.spec, self.mean, self.scale = hunt.spec, hunt.mean, hunt.scale

    def initial_state(self):
        return FearState(self.hunt.initial_state(),self.flee.initial_state())

    def choose(self, senses, state, masks=None, greedy=True, rng=None, temperature=1.0):
        hunted, state.hunt = self.hunt.choose(senses,state.hunt,masks,greedy,rng,temperature)
        flee_masks = None
        if masks is not None:
            flee_masks = dict(masks)
            flee_masks['fire'] = flee_masks['fire'].copy()
            flee_masks['fire'][1:] = False
        fled, state.flee = self.flee.choose(senses,state.flee,flee_masks,greedy,rng,temperature)
        return (fled if state.scared else hunted), state
