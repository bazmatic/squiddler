# Creature fear: Flockers flee together

## Intent
When a Flocker is shot, the birds near it get scared, and a scared flock flees together. This makes clearing a level
harder: the player can't just pick birds off one at a time. Every creature can hold an emotional state, which for now is
only fear. When a creature is scared, a different policy model drives it, one that flees instead of hunting. Flockers are
the first creature with a flee policy.

## Goals
- Shooting a Flocker scares the birds near it, and the fear spreads, so the nearby flock turns and runs as a group.
- Scared birds are driven by a trained flee policy. They dodge shots and break line of sight, and they keep the flight
  skills they already have (wall avoidance, perching).
- Fear fades once a bird is out of danger. After about 5-10 s it is calm, the hunt policy drives it again, and the
  regrouped flock attacks. A level always stays clearable.
- The player can see that a bird is scared.

## Non-goals
- Emotions other than fear. Flee policies for creatures other than Flockers. Any change to the hunt policy
  (`assets/neural/flocker.npz` stays as it is). A learned rule for when to be scared.

## Anti-goals
- Birds that flee forever, or hide so well that the level can't be finished.
- A flock that flickers between fleeing and hunting.
- Fear that only the birds right next to the shot react to, leaving the rest of the flock unaffected.

## Approaches considered
1. **Trained flee policy switched in by fear**, like the Inchworm's walker/leaper router. **Chosen** (you picked it).
2. Scripted flee brain behind the same switch: no training, but it isn't a policy model and would look stiff.
3. One network with fear as an input: not a separate policy, and the Inchworm showed one network forgets one of
   two jobs. Dropped.

## Design

### Fear, a generic trait (`creatures/traits/fear.py`, registered as `feelsFear` in `creatures/registry.py`)
- The trait keeps per-creature state on the creature: `c.fear` in 0..1, set to 0 on spawn. Any creature kind can
  carry it in `config/enemies.json`. Only `flocker` gets it now.
- **Jolt**: when a creature carrying the trait is hit or killed by hostile fire, every creature of the same kind that
  carries the trait and is within `radius` gets fear raised by `jolt`, scaled down with distance (full at the hit,
  half at the edge). `radius` defaults to 300 px, the Flocker radio range. A Flocker dies in one hit, so in practice
  the trigger is a death, but the trait listens for hits too.
- **Contagion**: each frame, a bird scared above `threshold` lifts the fear of same-kind neighbours within `radius`
  toward a fraction (`spread`) of its own. Fear only ever spreads downhill, so it can't feed itself into a loop.
- **Fading**: fear always drains, so a bird is never scared indefinitely. Out of danger, it drains to 0 over
  `calm_seconds` (3.75 s, halved from 7.5 at shipping), so a fully scared bird is calm again in about 3 s. In danger, which means a hostile can see it or a hostile shot is on course to pass close
  (`learning/flocker_threat.danger`), it drains more slowly (`danger_slowdown`), so even under a determined chase a
  bird calms within about 7.5 s and turns to fight. A new jolt (another kill nearby) tops it up again. (You chose this.)
- **Scared** is a flag with two thresholds (hysteresis), so a bird hovering near one threshold doesn't flicker
  between states. A bird becomes scared at fear ≥ 0.5 and calms when fear falls below 0.2. The trait sets
  `c.scared` and emits `scared` / `calmed` events.
- The trait's settings come from `enemies.json`: `radius`, `jolt`, `spread`, `calm_seconds`,
  `danger_slowdown`, `scared_at`, `calm_at`.
- **The Body draws it**: `FlockerBody` hears `scared`/`calmed` and draws a visible tell while scared (pose or colour,
  the builder's call).

### Policy switch (`learning/fear_router.py`)
- `FearRoutedPolicy(hunt, flee)` has the `RecurrentPolicy` interface, like `learning/router.py`. Both policies must
  share one `PolicySpec`. Both run every decision, so each keeps its memory in step with the world, and the switch only
  chooses whose action is used.
- Unlike the Inchworm router, the switch doesn't read the observation. It reads the bird's `scared` flag, which the
  driver passes in. Fear is world state (other birds' deaths), not something in a single bird's senses. The Flocker
  observation and SPEC stay unchanged, so the shipped hunt brain needs no retraining.
- `FlockerDriver.decide` uses the flee policy's action for scared birds and the hunt policy's action for the rest.
  **Scared birds don't fire** (my call: "flee rather than hunt"). The driver masks `fire` off for them.
- In the game, `game.py` loads `assets/neural/flocker_flee.npz` (overridable with `FLOCKER_FLEE_POLICY`) beside
  `flocker.npz`. If the flee brain is missing, there is no switch: birds still get scared and show it, but they keep
  hunting.

### Training the flee policy
- It starts from the shipped `flocker.npz` (same SPEC), so the flight skills carry over.
- There is a new task key, `flocker_flee`, in `learning/tasks.py`, which reuses `FlockerEnvironment` in flee mode with
  its own metrics, selection score and lessons (my call: a separate task keeps the hunt curriculum and its dashboard
  untouched).
- **Episodes**: real-game Flocker teams against the existing stage-6 neural hunter opponent. An episode starts with
  the flock calm and hunting; fear comes only from the hunter's own shots, through the fear trait, as it arrives
  mid-fight in the game (an earlier version opened with a bird killed, which started a scared, hidden flock and taught
  it to stay still). The flee policy drives every scared bird. Calm birds are driven by the frozen shipped hunt policy, so the flee policy learns inside the real
  switching.
- **Rewards** (in the flee task's own reward table): `opening_reward` (0.01 per pixel) for the distance a scared bird
  opens from the nearest live hostile, seen or not, by its own flight in a decision (the hostile held where it was;
  clamped to ±20 px; closing in pays negative), `escape_reward` for each decision a scared bird spends unseen by
  any hostile, `threat_penalty` and `damage_penalty` turned up, `death_penalty` and `wall_collision_penalty` kept,
  and no hit, kill, aim or volley reward. Cohesion is kept so the flock flees together.
- **Who the learner is** (my call): a bird's decision is the learner's only while it is scared. Every live bird is in
  the learner's decisions from the start, with its real observation, so its memory is warm when it is first scared,
  as in the game, where the fear router runs the flee brain on every bird every decision. While a bird is calm its row
  is present but every head is disabled: its action is discarded (the frozen hunt brain flies it), PPO scores nothing
  there and it earns nothing, so a handover is never treated as an ending. Deaths after calming don't count against
  the flee policy. A bird that is scared again later continues as the same agent.
- **The opponent can't die** in flee episodes (my call), so episodes run to a fixed 45 s horizon (long enough that the hunter's shots scare
  the flock in nearly every episode). Otherwise survival could
  come from the flock killing the hunter instead of from fleeing.
- **Selection score**: scared birds' survival rate while scared (1 − deaths while scared ÷ birds ever scared), plus
  0.01 × opening speed (pixels a second opened from the nearest hostile over the first 3 s of each spell of fear, or
  the whole spell if it ends sooner), pooled over the time measured, on 24 validation trials (the three held-out
  levels × 4 seeds × teams of 6 and 8). Time to break line of sight is reported but not scored: against an indestructible
  hunter it rewarded dawdling until the clock ran out. Held-out
  arenas are used for the evaluation, as with the hunt task.
- **A scripted flee teacher** (`learning/adapters/flocker_flee_teacher.py`), added after a run on rewards alone sat
  at 3-5% scared survival with scared birds still flying at the hunter: nothing in the task had ever shown fleeing.
  For a scared, unperched bird it picks the best of 12 headings (every 30°), scoring each by how directly it points
  away from the nearest live hostile (`fear.foes`, as the reward) plus 3 × the share of 250 px of room, as wide as the bird,
  ahead before a wall, gate or the screen edge, so a bird with a wall at its back turns along it; it steers there (turn saturated
  from 20° of error) at full throttle. It owns turn and throttle only; head, target, message and perch stay the
  policy's, and calm birds are left alone. A new run first flies 48 teacher episodes (`--bootstrap-episodes`, default
  48), clones them onto the turn and throttle heads over the hunt brain's (calm rows are disabled, so only scared
  decisions are copied), then trains by PPO with the demonstrations rehearsed at weight 0.1. On the 24 validation
  trials the teacher keeps 44% of scared birds alive and opens +97 px/s, against the hunt brain's 9% and −49 px/s.
  An earlier teacher (1.5 × 150 px along a single
  line) hit walls about every two seconds and the network copied it, so the wall-hit penalty was also raised from
  0.1 to 0.5.
  `--expert-share` can also let the teacher lead training episodes; it is off by default.
- Fear is off in the existing `flocker_team` hunt training, so that curriculum is unchanged.
- `tools/promote_flocker.py` (or a sibling) promotes a chosen checkpoint to `assets/neural/flocker_flee.npz`.

### Tests (features, not internals)
- Killing a Flocker scares its near neighbours, and birds beyond the radius stay calm.
- Fear spreads: a bird outside the jolt radius, but near a scared bird, becomes scared.
- A scared bird out of danger is calm again within about 5 s, and one kept in sight within about 9 s, and is
  hunting again.
- A scared bird is driven by the flee policy and doesn't fire, and a calm bird is driven by the hunt policy (use stub
  policies).

### Docs
- `docs/neural-flockers.md`: fear, the switch and the flee task. `docs/gameplay.md`: flocks scatter when shot.

## Left to the builder (my calls, marked so they can be changed)
- Exact numbers for jolt, spread, thresholds and calm time, tuned by watching a level. The initial values are above.
- How a scared Flocker looks.
- Whether the episode starts with a bird killed or with fear set directly, and how long episodes run.
- Reward sizes for the flee task.
- Running both networks for every bird doubles Flocker inference. Measure it on a Flocker-heavy level, and if it
  matters, only run the flee network for birds that are scared or close to it, accepting a cold memory at handover.

## Success
- In the game, shooting into a flock visibly scatters the birds near it, and within about 10 s of being out of sight
  they regroup and attack again.
- On held-out flee episodes, the trained flee policy keeps more scared birds alive than the hunt policy with fire
  masked off does in the same situations (my call: a fair baseline, since scared birds don't fire).
- Levels with Flockers can still be cleared.
