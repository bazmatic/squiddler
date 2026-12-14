# The Flocker

<p align="center"><img src="images/flocker-team.gif" width="480" alt="A flock of Flockers flying through the cave"></p>

Flockers are small birds that hunt in flocks of up to eight. They fly like real birds, swivel their heads to aim, perch on the cave walls to rest, and call to each other in a language they made up themselves.

## Flying like a bird

A Flocker can't stop dead or fly backwards. It flies forward and turns in arcs: the faster it goes, the wider it has to turn, and at low speed it can barely steer at all. Ease off the throttle and it glides. Hit a wall hard and it flaps wildly for a moment.

Its head turns separately from its body, up to 90° either way, and its shots come out of its mouth wherever the head is pointing. So a Flocker can fly one way and shoot another.

When there's nothing to hunt, a Flocker can glide gently up to a wall, fold its wings and perch there, breathing quietly until something comes into view.

## A language of their own

Each Flocker can make one of eight calls, or stay silent. Nobody told them what the calls mean. Their meaning, if any, is whatever turned out to be useful during training. Birds hear calls from up to 300 pixels away.

A Flocker that spots you can also raise the alarm: nearby birds learn roughly where you were, and perched birds take off.

## Flight school

Flockers trained in six stages:

1. **Stick together.** Fly as a group and regroup when scattered. Birds are rewarded for flying the same way as their neighbours, so flocking isn't hard-coded; it pays.
2. **Search and rest.** Prey comes and goes. Hunt when it's there and perch when it's not.
3. **Aim.** Hit targets moving at different speeds with that swivelling head.
4. **Volleys.** Several birds firing at the same target at the same moment, with a bonus if the volley lands.
5. **Fight a real opponent.** A ship flown by the game's neural hunter pilot, with its bullets weakened.
6. **Fight it for real.** Full-strength bullets.

The brain in the game passed most of its exams but not all of them. Its flocking and volleys still fall short of the targets set for it, and it was put in the game anyway. The flock is still learning to stay together.

## Fear and fleeing

Flockers have a `feelsFear` trait (`creatures/traits/fear.py`, set in `config/enemies.json`). When one is shot, every Flocker within 300 px is jolted (fear 1 at the shot, 0.5 at the edge), and a frightened bird passes 0.6 of its fear on to the birds within 300 px of it, so a bird near a badly frightened one is scared too. Fear always drains, over 3.75 seconds: a fully scared bird is calm in about 3 seconds out of danger, and about 7.5 while an enemy is in sight or a shot is about to hit. A bird is scared from fear 0.5 and calm again below 0.2. A scared bird pales and folds its fins.

Scared birds are flown by a second brain, `assets/neural/flocker_flee.npz`, when one is present (override with `FLOCKER_FLEE_POLICY`). `learning/fear_router.py` runs both networks on every decision and uses the flee brain's action, with firing masked off, for scared birds. Without the file, scared birds keep hunting as before.

The `flocker_flee` task trains the flee brain. It starts from `flocker.npz` in the stage-6 fight, with a hunter that can't be killed (it is indestructible, with its normal health, which its pilot reads). Episodes last 45 seconds. An episode starts with the flock calm and hunting, flown by the frozen hunting brain; birds are scared only when the hunter's own shots kill one of them, as in the game. The learner sees every bird from the start, so a bird's memory is warm when it is first scared, but only scared birds' decisions count; calm birds earn nothing. Its baseline is the hunting brain flying the scared birds too, with firing masked off. Rewards per decision: +0.01 per pixel a scared bird opens from the nearest hostile (the player's ship, the hunter or a creature of the other side, seen or not) by its own flight, with the hostile held where it was when the decision began and at most 20 px either way, so closing in costs the same; +0.05 for being unseen, -0.2 for being in a threat's line of fire, +0.02 for staying close to the flock, -0.05 for being stuck, -0.5 for hitting a wall, and -5 for dying while scared. Checkpoints are chosen by escaping, not by outlasting the clock: scared survival (1 minus the share of ever-scared birds that died while scared) plus 0.01 times the opening speed, the pixels a second scared birds open from the nearest hostile over the first 3 seconds of each spell of fear (or the whole spell, if it ends sooner), pooled over the time measured so a long spell counts more than a short one. Checkpoints are chosen on 24 validation trials (the three held-out levels, four seeds, teams of 6 and 8). Seconds to break sight is still reported but not scored. Rewards alone never got scared birds to turn away, so a run starts from a scripted flee teacher (`learning/adapters/flocker_flee_teacher.py`): for a scared bird it picks the best of 12 headings, scoring each by how directly it points away from the nearest hostile plus, weighted three times as much, how much of 250 px of room as wide as the bird lies ahead before a wall, a gate or the screen edge, and steers there at full throttle. It owns only turn and throttle; calm and perched birds are left alone. A new run flies 48 teacher episodes first (`--bootstrap-episodes`), copies them onto the flee brain's turn and throttle heads, and then rehearses those demonstrations (weight 0.1) alongside PPO so the copy is not forgotten. On the 24 validation trials the teacher keeps 44% of scared birds alive and opens 97 px/s; the hunting brain flying scared birds keeps 9% and closes in at 49 px/s. Fear is stripped from the hunting (`flocker_team`) task, so that brain never sees a scared bird.

Start a run with the trainer's `flocker_flee` task, then ship the result with `venv/bin/python -m tools.promote_flocker RUN --flee`. That checks the checkpoint hash, refuses a run that trained beside a different `flocker.npz` than the shipped one (the two brains share each bird's switch), and copies `best.npz` to `assets/neural/flocker_flee.npz`. The hunting brain's deployment gate and body-size check don't apply, and neither does `--accept-without-gate`.

Cost: on level 15 (8 Flockers) the router adds about 0.12 ms a frame over the hunting brain alone (0.8 to 0.9 ms calm, 0.9 to 1.0 ms with the flock scared), well under the 1 ms follow-up threshold.

## Meet them

Flockers arrive on level 5 and come as full flocks on levels 8, 10, 15, 18, 20 and 23. **Flighthouses** sweep the cave with a searchlight and launch more Flockers when they spot you. Shoot the lighthouse first.

## Under the hood

Each bird runs the same recurrent network (about 30,000 numbers in `assets/neural/flocker.npz`) with its own memory. It sees walls, up to four targets and its eight nearest flock-mates, and chooses its turn, throttle, head angle, when to fire, which target, what to call and whether to perch. The full detail is in [the Flocker training notes](notes/flocker-training.md).
