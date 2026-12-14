# Creature Fear Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Give creatures a fear level. When a Flocker is shot, its neighbours get scared, the fear spreads, and scared
birds are driven by a trained flee network until they calm down.

**Architecture:** A generic `feelsFear` trait keeps `c.fear` and `c.scared` on the creature. It raises fear when a
neighbour of the same kind is hit, spreads it once a frame, and lets it drain. `FearRoutedPolicy(hunt, flee)` looks
like a `RecurrentPolicy` and picks whose action a bird uses from its `scared` flag. The game wraps the shipped hunt
brain with it when `flocker_flee.npz` exists. A new `flocker_flee` training task reuses `FlockerEnvironment` in flee
mode: the learner drives only scared birds, the frozen hunt brain drives calm ones, and the opponent can't die.

**Tech Stack:** Python, pygame, NumPy actor, PyTorch PPO (`learning/run.py`). Tests use pytest via
`venv/bin/python -m pytest`.

**Spec:** `docs/superpowers/specs/2026-12-13-creature-fear-design.md`

## Global Constraints
- Use `venv/bin/python` (system python lacks pygame).
- The Flocker `SPEC` (`learning/adapters/flocker.py`, version 5) and `assets/neural/flocker.npz` stay unchanged. The
  flee policy shares that exact `SPEC`, including `task='flocker_team'`.
- Fear starts at these settings, set in `config/enemies.json` and tuned later by watching: radius 300, jolt 0.8,
  spread 0.6, calmSeconds 6, dangerSlowdown 0.4 (drains at 40 % of the normal rate in danger, so about 15 s),
  scaredAt 0.5, calmAt 0.2.
- Scared birds never fire when a flee policy drives them.
- Fear is off in `flocker_team` (hunt) training.
- Tests cover features, not internals: a few behaviour tests, no implementation-detail tests.
- No compatibility shims for old runs or recordings.

## Review Focus
- **A bird that dies:** a dead bird must not keep spreading fear, and the driver must forget its router state.
  *(Task 3: `test_dead_birds_drop_out_of_the_router`. Task 1's spread runs only over live creatures.)*
- **Other kinds near a Flocker kill:** a creature of another kind next to a shot Flocker stays calm, because fear
  spreads only within a kind. *(Task 1: `test_fear_stays_within_a_kind`.)*
- **No flee brain shipped:** the game still runs, and scared birds show it but keep hunting and firing. *(Task 3:
  `test_without_a_flee_brain_scared_birds_keep_hunting`.)*
- **Hunt training untouched:** a `flocker_team` episode has no fear trait on its birds. *(Task 4:
  `test_hunt_training_birds_feel_no_fear`.)*
- **Being chased never pins fear:** a bird kept in a hostile's sight still calms within about 15 s. *(Task 1:
  `test_a_chased_bird_still_calms`.)*

---

### Task 1: The `feelsFear` trait

**Files:**
- Create: `creatures/traits/fear.py`
- Modify: `creatures/registry.py` (import, add `fear.FeelsFear` to `TRAITS`)
- Modify: `config/enemies.json` (`flocker.traits`: add `"feelsFear": {...}` with the Global Constraints values)
- Test: `tests/test_fear_trait.py`

**Interfaces:**
- Produces:
  - `class FeelsFear(Trait)` with `NAME='feelsFear'`, `CROWD=True`, and
    `__init__(radius=300., jolt=.8, spread=.6, calmSeconds=6., dangerSlowdown=.4, scaredAt=.5, calmAt=.2)`.
  - Per creature: `c.fear: float` in [0, 1] and `c.scared: bool`, both set in `on_spawn`. Events `'scared'` and
    `'calmed'` are emitted through `c.emit` when the flag flips.
  - `startle(c, enc) -> None` (module function): jolts the live same-kind creatures that carry the trait within
    `radius` of `c`, by `jolt * (1 - .5*d/radius)`, clamped to 1. The frightened creature itself is excluded.
    `on_event(c, 'hit', enc)` calls it. `TakesHits.on_shot` already emits `'hit'` before it kills.
  - `in_danger(c, enc) -> bool`: True when `in_sight(c, enc)`, or when any `learning.flocker_threat.hostile_shots(enc)`
    shot satisfies `danger(c, shot)`.
  - `in_sight(c, enc) -> bool`: True when the player ship, the hunter, or any live creature of opposite allegiance is
    within 550 px with no wall between (`creatures.traits.rooted.wall_between`).
- Behaviour, all in `on_crowd(creatures, enc, dt)` (dt is in frames, 60 a second):
  1. **Spread:** for each creature scared above `scaredAt`, each same-crowd neighbour within `radius` has its fear
     raised to at least `spread * fear_of_source`. Raise from a snapshot of fear taken at the start of the frame, so
     order doesn't matter.
  2. **Drain:** `fear -= dt / (calmSeconds*60) * (dangerSlowdown if in_danger else 1)`, floored at 0.
  3. **Hysteresis:** become scared at `fear >= scaredAt` (emit `'scared'`), calm at `fear < calmAt` (emit `'calmed'`).

- [ ] **Step 1: Write failing tests** in `tests/test_fear_trait.py`. Build a real encounter with Flockers placed in an
  open arena. Follow the encounter setup in `tests/test_flocker_creature.py`, and add the trait's settings explicitly
  so the tests don't depend on the catalogue values.
  - `test_killing_a_flocker_scares_near_neighbours_only`: birds at 100 px and 400 px from a bird killed by a
    player shot (`enc.shoot`). After one frame, the near bird has `scared is True` and the far bird has `fear == 0`.
  - `test_fear_spreads_to_birds_beyond_the_shot`: birds at 200 px and 450 px from the killed bird, 250 px apart. After
    2 frames, the far bird has `0 < fear < ` the near bird's fear.
  - `test_a_bird_out_of_danger_calms_within_ten_seconds`: set `c.fear = 1.` with no hostile present. Step 600
    frames. Assert `scared is False` and that a `'calmed'` event was seen.
  - `test_a_chased_bird_still_calms`: set fear to 1 with a hostile ship in clear sight, kept in sight every frame.
    After 300 frames it is still scared. After 900 frames (15 s) it is not scared.
  - `test_fear_stays_within_a_kind`: a creature of another kind that also carries `feelsFear` is 50 px from a
    killed Flocker and stays at fear 0.
- [ ] **Step 2: Run them and see them fail.** `venv/bin/python -m pytest tests/test_fear_trait.py -v`. Expected:
  ImportError on `creatures.traits.fear`.
- [ ] **Step 3: Implement `creatures/traits/fear.py`, register it, and add `feelsFear` to the flocker entry in
  `config/enemies.json`.**
- [ ] **Step 4: Run the tests and see them pass.** Also run `venv/bin/python -m pytest tests/test_flocker_creature.py
  tests/test_traits_combat.py -q`. Expected: all pass, which shows the catalogue still validates.
- [ ] **Step 5: Commit:** `git add creatures/traits/fear.py creatures/registry.py config/enemies.json
  tests/test_fear_trait.py && git commit -m "Creatures: a fear trait; a shot Flocker scares its neighbours"`

### Task 2: A scared Flocker looks scared

**Files:**
- Modify: `entities/flocker.py` (`FlockerBody`)

**Interfaces:**
- Consumes: `creature.scared` (Task 1).
- Produces: `FlockerBody.fright_blend: float` (0 to 1), which eases toward `creature.scared` in `update`, like
  `perch_blend`.

- [ ] **Step 1: Draw the tell.** Blend the body colour toward a pale, washed-out version of the tuning colour, scaled by
  `fright_blend`, and fold the fins tighter (reuse the `fold` pose at up to 0.5). The builder picks the exact look.
- [ ] **Step 2: Verify by eye on the real display, not the dummy SDL driver.** Run the game on a Flocker level, scare a
  flock, and take a screenshot at 1352x878. Confirm that scared birds are distinguishable and that calm birds look
  unchanged.
- [ ] **Step 3: Commit:** `git commit -am "Flockers: a scared bird pales and folds its fins"`

### Task 3: Fear-routed policy in the game

**Files:**
- Create: `learning/fear_router.py`
- Modify: `learning/adapters/flocker.py` (`FlockerDriver.decide`)
- Modify: `game.py:245-252` (load the flee brain)
- Test: `tests/test_fear_router.py`

**Interfaces:**
- Consumes: `c.scared` (Task 1), `RecurrentPolicy` (`initial_state()`,
  `choose(senses, state, masks, greedy, rng, temperature=1.0) -> (action, state)`, and `spec`, `mean`, `scale`).
- Produces:
  - `@dataclass FearState(hunt, flee, scared: bool = False)`.
  - `class FearRoutedPolicy(hunt, flee)`. It raises `ValueError` when `hunt.spec != flee.spec`, and copies `spec`,
    `mean` and `scale` from hunt. `initial_state() -> FearState`.
    `choose(...)` runs **both** policies every call. When `state.scared` is set, it returns flee's action, chosen under
    masks where `fire` allows only index 0. Otherwise it returns hunt's action with the masks unchanged.
  - `FlockerDriver.decide` sets `state.scared = c.scared` before `choose` when the state is a `FearState`.
  - `game.py` loads `neural_policy_path('FLOCKER_FLEE_POLICY', 'flocker_flee.npz')`. When the flee brain loads,
    `self.flocker_policy = FearRoutedPolicy(hunt, flee)`. When it is missing or fails to load, it logs a warning and
    keeps the plain hunt policy.

- [ ] **Step 1: Write failing tests** in `tests/test_fear_router.py`. Use stub policies with a matching `spec` whose
  `choose` returns a recognisable action and records the masks it got.
  - `test_a_scared_bird_flees_and_holds_fire`: with `state.scared=True`, the action is flee's, and flee saw
    `masks['fire'] == [True, False]`.
  - `test_a_calm_bird_hunts`: with `state.scared=False`, the action is hunt's, and both stubs were called (their
    memory stays current).
  - `test_mismatched_specs_are_refused`: raises `ValueError`.
  - `test_dead_birds_drop_out_of_the_router`: a `FlockerDriver(FearRoutedPolicy(...))` over a stub team. Its `states`
    has no entry for a bird after the bird leaves `team.members()`.
  - `test_without_a_flee_brain_scared_birds_keep_hunting`: a `FlockerDriver` over the plain hunt stub, with a bird
    whose `scared=True`. The hunt stub drives it and its fire mask is untouched.
- [ ] **Step 2: Run them and see them fail.** `venv/bin/python -m pytest tests/test_fear_router.py -v`. Expected:
  ModuleNotFoundError `learning.fear_router`.
- [ ] **Step 3: Implement** `learning/fear_router.py`, the `FlockerDriver.decide` change, and the `game.py` loading.
- [ ] **Step 4: Run the tests and see them pass.** Also run `venv/bin/python -m pytest tests/test_neural_flocker.py -q`.
- [ ] **Step 5: Commit** the three files and the test: `git commit -m "Flockers: a scared bird is flown by a flee brain
  when one ships"`

### Task 4: The `flocker_flee` training task

**Files:**
- Create: `learning/flocker_flee_rewards.py`
- Create: `learning/adapters/flocker_flee_scenario.py`
- Modify: `learning/adapters/flocker_scenario.py` (add a `fear=False` constructor flag, and `build_flocker` strips
  `feelsFear` unless `self.fear`)
- Modify: `learning/tasks.py` (register `flocker_flee`)
- Test: `tests/test_flocker_flee_training.py`

**Interfaces:**
- Consumes: `FlockerEnvironment` and its hooks, `in_sight` (Task 1), `RecurrentPolicy.load`, and `FlockerDriver`
  (Task 3).
- Produces:
  - `learning/flocker_flee_rewards.TABLE = RewardTable((...), prefix='flee_', help_prefix='Flocker flee: ',
    signed=False)` with these terms:
    - `escape_reward` (REWARD 0.05, counts `unseen_decisions`: a scared bird not `in_sight`).
    - `threat_penalty` (PENALTY 0.2, counts `threatened_decisions`).
    - `death_penalty` (PENALTY 5, counts `deaths`, only for a bird scared when it died).
    - `wall_collision_penalty` (PENALTY 0.1, counts `wall_impacts`).
    - `cohesion_reward` (REWARD 0.02, counts `cohesion`).
    - `stuck_penalty` (PENALTY 0.05, counts `stuck_decisions`).
    - Plus `validate`, `from_args`, `from_manifest`, `recovered_settings`, mirroring `learning/flocker_rewards.py`.
  - `class FleeEnvironment(FlockerEnvironment)` with `__init__(..., hunt=None)`, where `hunt` is the path to the
    frozen hunt brain (default `assets/neural/flocker.npz`). It always constructs with `fear=True`.
    - `reset(seed, level, team_size, **rest)` always uses stage 6 (full hunter) with the hunter indestructible (normal health), so the
      opponent can't die and episodes run to the horizon. After building, it kills one random bird through the hit
      path (`c.emit('hit', enc)`, then `enc.kill(c)`), so the flock is scared through the trait itself.
    - `snapshot()` lists only **scared** birds, and their masks have `fire` = `[True, False]`.
    - `step(actions)`: scared birds take the learner's actions. Calm birds are driven by an internal
      `FlockerDriver(hunt)` each decision. Rewards are paid from `TABLE` to scared birds only, and a calm bird's row
      pays 0.
  - Module hooks: `SPEC`, `CRITIC_SIZE`, `INITIAL_STAGE=1`, `IMITATION_HEADS=()`, `environment(**options)`,
    `environment_options(manifest)`, `metadata(args)` (records the `flocker_team` spec, `flee_scenario_version=1`,
    rewards, and the hunt brain's sha256), `training_cases(iteration, count, stage, bootstrap=False, curriculum=None)`
    (TRAIN_LEVELS, team sizes 4/6/8, seeds from 300), `validation_cases()`, `evaluation_cases(stage=None)`
    (HOLDOUT_LEVELS, seeds 1000/1001, sizes 4/6/8), `metrics(rows)`, `selection_score(summary)`,
    `promote(stage, summary)`, `compare(a, b)`, `load_transfer_policy` (re-exported from `learning.adapters.flocker`).
    - `metrics` reports `scared_survival` (scared birds alive at the end ÷ birds ever scared),
      `seconds_to_break_sight` (mean time from becoming scared to first unseen decision), and `episodes`.
    - `selection_score = scared_survival - .02*seconds_to_break_sight`.
  - `tasks.py`: `'flocker_flee': Task('flocker_flee', 'learning.adapters.flocker_flee_scenario', 'Flocker flee',
    dict(horizon=30., workers=4, iterations=2000, bootstrap_episodes=0), ('budget_seconds','seed'), 'learning.replay',
    'learning.adapters.flocker_flee_scenario', start='assets/neural/flocker.npz', rewards='learning.flocker_flee_rewards',
    cli_defaults=dict(horizon=30., bootstrap_episodes=0))`. The flee scenario module also provides
    `open_environment(path, manifest)`, which builds a `FleeEnvironment` for replay.

- [ ] **Step 1: Write failing tests** in `tests/test_flocker_flee_training.py`. Use a short horizon and a 4-bird team
  on a training level. The tests use the real `assets/neural/flocker.npz` as the hunt brain.
  - `test_a_flee_episode_opens_with_a_scared_flock`: after `reset`, at least one bird is scared, and
    `snapshot.observations` keys are exactly the scared birds.
  - `test_scared_birds_may_not_fire`: every snapshot mask has `fire == [True, False]`.
  - `test_the_opponent_survives_the_episode`: stepping with zero actions to the horizon ends `truncated`, not
    `terminated`, and the ship is active.
  - `test_calm_birds_earn_nothing`: force a bird calm (`fear=0`, `scared=False`) and step. Its
    `agent_rewards.get(i, 0) == 0`.
  - `test_hunt_training_birds_feel_no_fear`: a plain `FlockerEnvironment().reset(...)` has no bird with a `feelsFear`
    trait.
- [ ] **Step 2: Run them and see them fail.** `venv/bin/python -m pytest tests/test_flocker_flee_training.py -v`.
- [ ] **Step 3: Implement** the reward table, the `fear` flag in `build_flocker`, the scenario module and the task
  registration.
- [ ] **Step 4: Run the tests and see them pass.** Also run `venv/bin/python -m pytest tests/test_neural_flocker.py
  tests/test_flocker_collision_rewards.py -q`.
- [ ] **Step 5: Smoke-run the trainer** for two iterations with one worker. Use the smoke command shape in
  `docs/modular-training.md` under "Operating the trainer", with `--task flocker_flee`. Expected: two iterations
  complete, and the run folder has `iter0001.npz` and `evaluation.json`.
- [ ] **Step 6: Commit** the new modules, the scenario change, `tasks.py` and the test:
  `git commit -m "Training: a flocker_flee task; scared birds learn to escape"`

### Task 5: Promotion, docs, and the cost check

**Files:**
- Modify: `tools/promote_flocker.py` (`--flee`: default out `assets/neural/flocker_flee.npz`, and skip the hunt-only
  deployment gate and body-size check for flee runs, which promote on their checkpoint hash alone)
- Modify: `docs/neural-flockers.md` (a "Fear and fleeing" section: the trait, the switch, the `flocker_flee` task and
  its rewards, how to promote)
- Modify: `docs/gameplay.md` (one paragraph: shooting a Flocker scatters its flock for a few seconds)

- [ ] **Step 1: Make the edits.**
- [ ] **Step 2: Measure the cost.** With a flee brain in place (any `iter*.npz` from Task 4's smoke run, via
  `FLOCKER_FLEE_POLICY`), time a Flocker-heavy level's frame with and without it. Report ms per frame. If the router
  adds more than about 1 ms a frame, note it in `docs/neural-flockers.md` for a follow-up. Don't optimise in this plan.
- [ ] **Step 3: Commit:** `git commit -m "Flockers: promote a flee brain; docs on fear"`

### Task 6: Train and ship the flee brain (with the user)

- [ ] **Step 1: Ask the user before starting a run.** Then start `flocker_flee` through the `astrovoid-trainer` MCP
  `start_run`.
- [ ] **Step 2: Evaluate the result.** On held-out evaluation cases, compare the best checkpoint's `scared_survival`
  with the hunt brain driving the scared birds instead (the same `FleeEnvironment`, with the learner's actions taken
  from the hunt policy, fire masked off). Use the module's `compare`. Success means the flee brain is higher, with a
  95 % interval above 0.
- [ ] **Step 3: Promote.** `venv/bin/python -m tools.promote_flocker RUN --flee`. Record a short Demo-mode video on a
  Flocker level for the user to watch: `venv/bin/python -m tools.record_demo demo-out/flocker-fear.mp4 60`.
- [ ] **Step 4: Commit** `assets/neural/flocker_flee.npz` with the run number and the measured survival gain in the
  message.
