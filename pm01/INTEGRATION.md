# PM01 EDU simulation integration check · 29 December 2026

**Keep 400798/500 for the integrated demo.** The December 23 student improved some daily activities and retained four-direction walking with braking. It lost 52 completions overall, struggled to start one walk and failed every uncalibrated 30-second run. All comparisons below use simulation and development or validation inputs. No independent test, physical headset or robot was used.

## What ran from an empty directory

| Path | Evidence | Limits |
| --- | --- | --- |
| [Short CPU run](README.md#checking-an-existing-run-without-restarting-it) | Public G1, two original BONES walks, two updates each for teacher, distillation and PPO. Verified 12 W&B runs, input modes, virtual PICO and arm export. | The student finished 0/54 mode trials. This checks the steps only. |
| [Full data in separate allocations](README.md#comparing-the-integrated-student-with-earlier-controllers) | December 22–23. Five allocations used 98,123 GB200 seconds. Teacher to 36k on a 48k schedule, selected 30k, distilled 8k, evaluated inputs and exported the arm bundle. | The student missed the walking minimum at 7,200 and 8,000. PPO was skipped. |
| [Single Slurm entry point](README.md#one-command-across-slurm-allocations) | December 29. Fresh work at `4ba253a`, verified identical plan and snapshot on reopening. Preparation finished in 715 GPU seconds and the driver started the first teacher allocation. | The end-to-end result is pending. Check each receipt, including the decision to run or skip PPO. |

The new work uses the public G1 release at `6733128a`, 42 LAFAN recordings and 5,961 BONES CSV files. The snapshot pins the presence of paired SMPL files, including three missing files. It contains 651 runtime files, including 111 materialized Git LFS assets. The training and validation catalogues contain 6,026 and 86 clips from 234 and 28 people respectively. Earlier PM01 checkpoints are optional comparison inputs only.

The new training library, validation library, clip manifest and extracted G1 policy all matched the December 22 files byte for byte. The direct teacher starts from a new initialization. The student uses the public policy during distillation. Reproducible data preparation alone cannot establish the final student's performance.

The follow-up checks at `6ee32ee` passed 365 tests and a separate empty-directory plan and restart without scheduling training. These checks reject unresolved Git LFS pointers and mismatched speed calibration trials. The active run keeps its original snapshot.

The review is due January 12, 2027 at 09:00 JST, with delivery by the end of that day. The new reproduction has an earlier cutoff of January 6 at 00:00 JST to leave time for verification.

## First teacher segment from the December 29 run

The [new teacher](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/pm01-473ee7d3d4d1-teacher-until-12000) passed the first continuation check. Completions and mean tracking time rose at each checkpoint. Both walking counts rose from 8,000 to 12,000. The comparisons below pair the December 22 and December 29 teachers on the same 612 SDK validation conditions. A gain or loss is a change in completion for an individual condition.

| Updates | Completions, earlier → new | Gained / lost | Mean seconds, earlier → new | Walk / 96 | Walk 40 ms / 32 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4,000 | 252 → 235 | 26 / 43 | 6.234 → 6.030 | 8 → 7 | 3 → 1 |
| 8,000 | 321 → 316 | 30 / 35 | 7.000 → 6.903 | 11 → 15 | 2 → 6 |
| 12,000 | 339 → 351 | 47 / 35 | 7.457 → 7.423 | 31 → 42 | 6 → 11 |

At 12,000 updates, LAFAN daily completions rose from 10 to 19/84. BONES fell from 298 to 290/432, accounting for 33 of 35 lost completions. This group also lost 59.2 seconds in total, outweighing the combined 38.06 seconds gained by the LAFAN groups. The controller selection stays unchanged.

The [second teacher allocation](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/pm01-473ee7d3d4d1-teacher-until-24000) began at update 12,001. A temporary Slurm configuration lookup failure stopped the CPU driver while training continued. The driver rejoined the recorded allocation, preserving both completed stages and the frozen checkout. This run uses a separate, bounded retry of read-only status queries on the CPU host. New checkouts include [the retry in the stage runner](README.md#one-command-across-slurm-allocations).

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
