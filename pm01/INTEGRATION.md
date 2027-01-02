# PM01 EDU simulation integration check · 29–30 December 2026

**Keep 400798/500 for the integrated demo.** The December 29 reproduction stopped at the second teacher check. It produced no new SONIC student. The December 23 student improved some daily activities and retained four-direction walking with braking. It lost 52 completions overall, struggled to start one walk and failed every uncalibrated 30-second run. All comparisons below use simulation and development or validation inputs. No independent test, physical headset or robot was used.

## What ran from an empty directory

| Path | Evidence | Limits |
| --- | --- | --- |
| [Short CPU run](README.md#checking-an-existing-run-without-restarting-it) | Public G1, two original BONES walks, two updates each for teacher, distillation and PPO. Verified 12 W&B runs, input modes, virtual PICO and arm export. | The student finished 0/54 mode trials. This checks the steps only. |
| [Full data in separate allocations](README.md#comparing-the-integrated-student-with-earlier-controllers) | December 22–23. Five allocations used 98,123 GB200 seconds. Teacher to 36k on a 48k schedule, selected 30k, distilled 8k, evaluated inputs and exported the arm bundle. | The student missed the walking minimum at 7,200 and 8,000. PPO was skipped. |
| [Single Slurm entry point](README.md#one-command-across-slurm-allocations) | December 29–30. Fresh work at `4ba253a`. Preparation and two teacher allocations used 715 + 25,122 + 25,627 = 51,464 GB200 seconds. All three allocations finished and were released. | The [24k validation decision](#why-the-clean-run-stopped-at-24000) blocked 36k. The selected 30k checkpoint, distillation, PPO, input evaluation and export were never reached. |

The new work uses the public G1 release at `6733128a`, 42 LAFAN recordings and 5,961 BONES CSV files. The snapshot pins the presence of paired SMPL files, including three missing files. It contains 651 runtime files, including 111 materialized Git LFS assets. The training and validation catalogues contain 6,026 and 86 clips from 234 and 28 people respectively. Earlier PM01 checkpoints are optional comparison inputs only.

The new training library, validation library, clip manifest and extracted G1 policy all matched the December 22 files byte for byte. The direct teacher starts from a new initialization. The student uses the public policy during distillation. Reproducible data preparation alone cannot establish the final student's performance.

The follow-up checks at `6ee32ee` passed 365 tests and a separate empty-directory plan and restart without scheduling training. These checks reject unresolved Git LFS pointers and mismatched speed calibration trials. The December 29 run retained its original snapshot throughout.

The review is due January 12, 2027 at 09:00 JST, with delivery by the end of that day. The generation of new training data and weights for this run ended before the January 6 cutoff.

## First teacher segment from the December 29 run

The [new teacher](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/pm01-473ee7d3d4d1-teacher-until-12000) passed the first continuation check. Completions and mean tracking time rose at each checkpoint. Both walking counts rose from 8,000 to 12,000. The comparisons below pair the December 22 and December 29 teachers on the same 612 SDK validation conditions. A gain or loss is a change in completion for an individual condition.

| Updates | Completions, earlier → new | Gained / lost | Mean seconds, earlier → new | Walk / 96 | Walk 40 ms / 32 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4,000 | 252 → 235 | 26 / 43 | 6.234 → 6.030 | 8 → 7 | 3 → 1 |
| 8,000 | 321 → 316 | 30 / 35 | 7.000 → 6.903 | 11 → 15 | 2 → 6 |
| 12,000 | 339 → 351 | 47 / 35 | 7.457 → 7.423 | 31 → 42 | 6 → 11 |

At 12,000 updates, LAFAN daily completions rose from 10 to 19/84. BONES fell from 298 to 290/432, accounting for 33 of 35 lost completions. This group also lost 59.2 seconds in total, outweighing the combined 38.06 seconds gained by the LAFAN groups. The controller selection stays unchanged.

The [second teacher allocation](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/pm01-473ee7d3d4d1-teacher-until-24000) began at update 12,001. A temporary Slurm configuration lookup failure stopped the CPU driver while training continued. The driver rejoined the recorded allocation, preserving both completed stages and the frozen checkout. This run used a separate, bounded retry of read-only status queries on the CPU host. New checkouts include [the retry in the stage runner](README.md#one-command-across-slurm-allocations).

## Why the clean run stopped at 24,000

The [SDK decision and contact replay](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/pm01-integration-gate-20261230) cover the December 29 teacher. The same 612 validation conditions pair each motion and start with two damping settings and three delays. The decision uses only 12k, 18k and 24k. The other checkpoints are diagnostic.

| Updates | Dec 22 / 612 | Dec 29 / 612 | Dec 29 mean seconds | Walk / 96 | Walk 40 ms / 32 | Other LAFAN / 84 | BONES / 432 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **12,000** | 339 | 351 | 7.423 | 42 | 11 | 19 | 290 |
| 14,000 | 355 | 338 | 7.345 | 34 | 12 | 20 | 284 |
| 16,000 | 353 | 364 | 7.626 | 43 | 13 | 17 | 304 |
| **18,000** | 370 | 372 | 7.577 | 43 | 13 | 18 | 311 |
| 20,000 | 368 | 373 | 7.659 | 38 | 6 | 16 | 319 |
| 22,000 | 365 | 368 | 7.693 | 43 | 13 | 18 | 307 |
| **24,000** | 391 | 354 | 7.641 | 37 | 11 | 10 | 307 |

Completion count fell from 372 to 354 over the last decision interval, with 27 gains and 45 losses. The mean rose because the 213 conditions that failed at both checkpoints gained 61.14 seconds in total. The final counts for walking and other LAFAN motions also fell below their starting values. Mean time, 40 ms walking and BONES passed. Five gains offset five losses in 40 ms walking from 12k to 24k.

At 24k, the December 29 teacher gained 15 and lost 52 completions against the December 22 teacher. Against the research controller it gained two and lost 87. The archives match on prepared data, initial weights, settings and drive profiles. The training trajectories diverged. A comparison of two runs cannot establish the reason for that divergence.

The W&B stream paused at update 14,050 and caught up during training. Final readback verified the two consecutive histories, updates 1–12,000 and 12,001–24,000, plus all nine SDK files. The last receipt is `receipts/teacher-24000.json`. The driver exited with status 1 after reading the validation decision. No further allocation was submitted.

### Matched foot support

The extra CPU check replayed 69 pairs in the serial SDK. It includes all 48 LAFAN walking starts from the official stance and 21 reference starts whose completion changed. The first three seconds cover a two-second hold and a one-second transition. On standing walks, 33 → 35 of 48 reached the end of that transition and 21 → 20 completed. From reference starts, completions fell from 21 to 17. That group accounted for 63.40 of the 70.12 seconds lost on walks.

Nine of ten lost walking conditions came from `walk2_subject4_rep0`. Seven of them crossed the left ankle position threshold 3.78–3.82 seconds into the motion, including three that had already passed the standing transition. At those same ticks, median left ankle error rose from 13.2 to 20.5 cm. At 24k the left foot carried 76–107% of body weight over the final five sampled control ticks. These failures occurred under load. They do not establish why training changed the foot placement.

Six losses on `ground1_subject4_rep0` occurred at 9.56–9.80 seconds of a 9.98-second motion. Median base orientation error at those ticks rose from 12.4° to 25.8°. Each group repeats a single recording under different controls. These validation examples stay outside training.

To reproduce the measurements, set the SDK and model paths as in the [environment instructions](README.md#environment-and-data). Use the pipeline directory containing `direct/`, `reports/` and `receipts/`. Pick a new output file outside the run.

```bash
python -m pm01.teacher_support --work /scratch/pm01-slurm \
  --before 12000 --after 24000 --out /scratch/pm01-support.json
```

The replay checks saved weight hashes and validation membership. It compares both controllers at the first failing tick when outcomes differ and checks the standing transition where available. A mismatch with the recorded failure stops the replay. The command uses CPU simulation only.

## December 22–23 student and reference controller

These scores predate the December 29 launch. The teacher uses the reference directly. Each student runs alone. Trials combine the same recordings, two damping settings, three command delays and the specified starts. The 40 ms column is a subset of walking.

| Controller | All / 612 | Mean time | BONES / 432 | LAFAN daily / 84 | Walk / 96 | Walk 40 ms / 32 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Research 400798/500 | 439 | 8.55 s | 362 | 18 | 59 | 19 |
| Direct teacher 640210/30000 | 398 | 7.98 s | 328 | 24 | 46 | 14 |
| Student 641573/7200 | 382 | 7.77 s | 327 | 12 | 43 | 14 |
| Student 641573/8000 | 387 | 7.75 s | 322 | 24 | 41 | 14 |

From the official stand on eight LAFAN walks, 30/48 research trials and 25/48 student trials reached three seconds. They finished 29 and 18 respectively. All five early losses were on one recording. At 2.72 s the median left ankle displacement since the end of standing was 12.70 cm for research and 1.28 cm for the student. Six more losses occurred after three seconds. The observation is specific to that start. The [paired training comparison](STAND_ENTRY.md) did not justify repeating the same start sampling.

See the [input comparison](INPUT_STATUS.md) for SMPL, 3/5 trackers, virtual PICO, ankle loss and planner commands. Five-point completion increased from 71 to 72/90, while ankle error increased. Virtual PICO fell from 83 to 63/90. The 60 ms comparison shares the research tracker estimators. The full recipe fits separate 180 ms estimators.

## Speed, direction and stop

The [December 29 replay and raw SDK files](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/pm01-integration-20261229) include two distinct checks.

* The installed research bundle passed the five-part course on one known start with SDK damping and zero external delay. Over 1,365 steps the robot stood, ran, changed the commanded heading by 19°, stepped right and stopped. The run segments averaged 2.13 and 2.14 m/s along the requested directions. Heading error averaged −16° in the second run. Rightward speed averaged 0.26 m/s and final speed was below 0.001 m/s.
* Both arm exports received the same repeated stride without steering or course correction. Each started from the official stand for three seconds followed by a 30-second run. The research controller met the speed criterion in 6/6 but drifted sideways by 15.22–17.32 m. Median forward speed after acceleration was 2.06–2.10 m/s. The student failed the foot position threshold in 6/6 at 7.58–20.08 s from the start. Its course calibration was rejected. A 20 ms minimum buffer makes the 0 and 20 ms requests physically identical, leaving four distinct conditions.

The [short command comparison](STAND_ENTRY.md) measured four-direction walking and braking at 12/12 on both. The public planner at 2.2 m/s scored 0/6 on both. The higher speeds above use the dedicated running reference.

To reproduce the course and the uncorrected comparison, use the installed research bundle and a candidate arm export. Keep the output directory separate from both bundles.

```bash
set -e
unset PM01_SDK PM01_DESCRIPTION
RESEARCH=/scratch/pm01-sim-integrated
ARM=/scratch/pm01-slurm/arm
OUT=$(mktemp -d)
python -m pm01.sim_suite check --work "$RESEARCH" --output "$OUT/course"
for name in research student; do
  policy="$RESEARCH/controller/last.pt"
  if [ "$name" = student ]; then policy="$ARM/controller/last.pt"; fi
  python -m pm01.sim --mode planner --work "$RESEARCH" --policy "$policy" \
    --run-reference "$RESEARCH/references/run-2p2.npz" --official-run-start \
    --repeat-stride --command 30 2.2 0 0 --output "$OUT/$name.json"
done
```

## Separate controllers

* [Jump and knee handoff](STAND_ENTRY.md) used fixed specialists before switching to either ordinary controller. Of 96 jumps, 75 had flight and landing and 48 passed the full jump check and held stance two more seconds. The dedicated knee controller 501875/400 followed by the ordinary controller passed rise, two-second hold and subsequent walking in 62/144 with either export.
* The [stationary get-up](README.md#run-the-dedicated-sdk-get-up-command) selects one of four SDK actors with the simulator paused at zero delay. Measured upper-body load followed by a two-second stand passed in 54/94. Seated motions accounted for 52 of those successes. Original timeline tracking passed in 0/152 across both groups. Recovery from arbitrary lying poses remains unverified.

The one-command student recipe does not retrain these specialists, the native speed teacher or the research bundle's 60 ms tracker estimators. Keep the research bundle intact until a candidate passes the matching physical checks.

## Checking action retention after a teacher regression

The December 29 teacher finished 372 of 612 validation conditions at 18k updates. At 20k the total rose by one while 40 ms LAFAN walking fell from 13 to 6 of 32. At 24k the teacher had gained 27 completions and lost 45 relative to 18k. Tracking time rose because some unfinished trials lasted longer.

A CPU replay measured 113 matched endpoints across the 18k to 24k checkpoints. For the seven late left-ankle failures on the same walk described above, median error at the matching tick rose from 10.48 to 20.48 cm between 18k and 24k. Median right-foot load over five samples fell from 29.8% of body weight to zero. This identifies a change in support during the step. It does not establish the training cause or represent seven different walks.

The paired trial tests whether penalizing changes in joint commands on training motions preserves earlier skills. Both arms restore the 18k policy, critic, Adam state and scheduler. Restarting changes the simulator state, so the first arm measures that effect against the original uninterrupted trajectory. Both compute the frozen parent's actions on their own rollout states. Only the second adds the mean squared difference divided by action variance, with a weight of 0.1. It uses 41 LAFAN walks and 88 other LAFAN clips, including five standing transitions. The 5,897 BONES clips still contribute to PPO. No validation motion is included in the loss.

Use the environment above and a pipeline with verified 12k and 24k receipts. The paired trial writes outside the pipeline. Run preparation on CPU. Use one fresh output directory per arm.

```bash
set -e
PIPE=/scratch/pm01-slurm
PAIR=/scratch/pm01-teacher-retention
mkdir -p "$PAIR"
for arm in control retain; do
  python -m pm01.retention_trial --pipeline "$PIPE" --out "$PAIR/$arm" \
    --parent 18000 --target 24000 --arm "$arm" --prepare-only
done
```

Inside one GPU allocation per arm, set `arm` to `control` or `retain`. Each invocation performs 6,000 updates. The trial refuses to overwrite a started run. Timing and motion thresholds stay fixed.

```bash
python -m pm01.retention_trial --pipeline "$PIPE" --out "$PAIR/$arm" \
  --parent 18000 --target 24000 --arm "$arm"
```

Evaluate each teacher independently on CPU. The original pipeline remains read-only. The SDK uses the group from the work directory's recipe. For separate W&B groups use a per-arm view of the same assets, data and preparation receipt with the group from each arm's `continuation.json`.

```bash
set -e
for arm in control retain; do
  for step in 20000 22000 24000; do
    python -m pm01.teacher_validation --teacher-only --work "$PIPE/direct" \
      --checkpoint "$PAIR/$arm/update-$step.pt" --workers 2 \
      --out "$PAIR/$arm/sdk-$step.json"
  done
done
python -m pm01.compare_retention --pipeline "$PIPE" --control "$PAIR/control" \
  --retain "$PAIR/retain" --out "$PAIR/paired.json"
```

The original teacher gate still applies at 12k, 18k and 24k. Compared with the restarted control, the retention arm must also preserve overall, walking, 40 ms walking and daily completion counts at both 22k and 24k. The sums across those two checkpoints must increase for overall, walking and daily completions individually. Passing supports further evaluation. It does not select a new SONIC student, modify the original pipeline or submit further work.
