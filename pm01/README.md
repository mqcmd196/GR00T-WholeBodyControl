# EngineAI PM01 EDU in simulation

Start from the released G1 weights, original BONES and LAFAN1 recordings, and the official 24-joint EDU model. The full-data pipeline prepares PM01 references, trains a direct-reference teacher, distills it into SONIC and checks whether the student qualifies for decoder PPO. It evaluates and exports the resulting controller with SMPL, teleop, tracker estimators, virtual PICO and the released motion planner in the official serial MuJoCo model.

See the [December 29–30 integration check](INTEGRATION.md) for the current demo choice, reproduction status and separate controllers. The [input checks](INPUT_STATUS.md) compare matched SMPL, VR and PICO trials. The [standing-start comparison](STAND_ENTRY.md) covers a separate paired experiment on a saved student.

## Resumable full-data pipeline

Use this entry point to reproduce the segmented full-data experiment from
the [original inputs](#environment-and-data). It prepares the references,
trains the teacher in 12,000-update segments, checks each segment in the
SDK, copies the chosen teacher into a separate student directory, distills,
decides whether to run PPO, then evaluates and exports the controller. It
also fits and evaluates SMPL, VR, three- and five-point reference estimation
and the virtual PICO forecast, and checks the G1 planner. W&B is enabled
by default. No PM01 job IDs or earlier PM01 weights are required.

```bash
python -m pm01.pipeline --work /scratch/pm01-reproduction \
  --bones /datasets/bones --lafan /datasets/lafan1.zip \
  --smpl-dir data/smpl_filtered --workers 2
```

This runs in the current allocation. The measured full run required
several allocations.

### One command across Slurm allocations

From a persistent CPU session with permission to run local SDK checks and
submit jobs, activate the shared training environment and run the following
command. The checkout, Python interpreter, work directory and inputs must be
accessible at the same paths on the CPU host and all GPU nodes.

```bash
python -m pm01.pipeline --work /scratch/pm01-slurm \
  --stage-runner "$PWD/pm01/slurm_stage.py" \
  --bones /datasets/bones --lafan /datasets/lafan1.zip \
  --smpl-dir data/smpl_filtered --workers 2
```

The [shared workspace preset](slurm_workspace.sh) fills in the local paths
and loads the site's trusted `slurm/env.sh`. It expects the checkout and the
existing dataset and asset caches under the same workspace root. Set
`PM01_SITE_ROOT` to use a different root with the same directory layout.
The first command checks the public weights, planner, SDK, source revisions
and sample inputs. The optional second command freezes a plan in an empty
directory and verifies the full input inventory. Neither submits a job.
The third starts or resumes training. Leave the CPU session running for it.

```bash
./pm01/slurm_workspace.sh --check
./pm01/slurm_workspace.sh --plan-only /scratch/pm01-slurm
./pm01/slurm_workspace.sh --work /scratch/pm01-slurm
```

Run `git lfs pull` in the source checkout to materialize the G1 meshes.
On first use, the bundled Slurm runner snapshots the tracked runtime files
from the working tree into `checkout/`. The driver and worker use that copy
even if the original branch changes. Keep the work directory private and
the snapshot intact. Original datasets stay at their shared paths. The plan
pins the local SDK and robot assets and the presence and hashes of paired
SMPL files. With the bundled runner, `--plan-only` also reads every required
BONES CSV and LAFAN BVH against the catalog, including the warm-up sources.
Repeat it on the same directory to check for changes without starting work.
Use a new directory to run a different version.

The [example runner](slurm_stage.py) requests one GB200, 32 CPUs and at
most ten hours per stage on the `gpu` partition. Its preparation and input
evaluation jobs use all 32 CPU workers. The separate SDK panels on the
driver host use `--workers` (two in the shared workspace preset).
It submits preparation,
each teacher segment, distillation, optional PPO and the final input
integration sequentially. Each job is submitted on hold with requeue
disabled. The runner records the job ID before release and waits for a
successful accounting record. Standalone SDK checks, checkpoint selection
and verification stay on the CPU host. See `slurm/` for job records and
output. The [integration check](INTEGRATION.md) tracks real Slurm execution separately from scheduler tests.

Resume with the same preset or `python -m pm01.pipeline --work /scratch/pm01-slurm`.
The plan pins the runner's absolute path and SHA256. The driver waits for
any surviving runner and reconnects to the recorded job. If Slurm has
already removed it from the controller cache, a matching terminal accounting
record can confirm a previously requested release.
For a recorded allocation, temporary controller connection errors and
timeouts during `sacct` polling trigger up to six retries of the same
read, with waits of 5, 10, 20, 40, 80 and 120 seconds. These retries never
submit or release a job. An ambiguous result or an ID or name mismatch
stops the runner. If polling stops, the job can still be running.
Keep `runner-active.json`, the Slurm record and the frozen checkout.
Check the recorded ID with `squeue` and `sacct`, then resume in the same
work directory to rejoin the job.
A failed or unconfirmed submission stops the pipeline
without a retry. Check the stage log, the job record and Slurm before
attempting recovery. Site accounting and project quotas are managed externally.

A custom executable receives the stage name (for example `teacher-12000`)
and the full Python argument vector as separate arguments. It must wait for
completion, pass the environment through to training and return the stage
exit status. `PM01_PIPELINE_WORK` points to the parent directory.
`PM01_STAGE_RECONNECT=1` requests reconnection to the previous invocation
without a new submission.

### Manual allocation boundaries

To manage allocations yourself, omit `--stage-runner` and use one training
invocation per allocation. Run the SDK checks on CPU after each job exits.
Continue to 36,000 only after the 24,000 checks pass.

```bash
DIR=/scratch/pm01-reproduction
python -m pm01.pipeline --work "$DIR" --bones /datasets/bones \
  --lafan /datasets/lafan1.zip --smpl-dir data/smpl_filtered --workers 2 \
  --through teacher --teacher-until 12000 --pause-before-sdk
python -m pm01.pipeline --work "$DIR" --through teacher --teacher-until 12000 --sdk-only

python -m pm01.pipeline --work "$DIR" --through teacher --teacher-until 24000 --pause-before-sdk
python -m pm01.pipeline --work "$DIR" --through teacher --teacher-until 24000 --sdk-only

python -m pm01.pipeline --work "$DIR" --through teacher --teacher-until 36000 --pause-before-sdk
python -m pm01.pipeline --work "$DIR" --through teacher --teacher-until 36000 --sdk-only

python -m pm01.pipeline --work "$DIR" --through distill --pause-before-sdk
python -m pm01.pipeline --work "$DIR" --through distill --sdk-only
python -m pm01.pipeline --work "$DIR" --through finetune
python -m pm01.pipeline --work "$DIR"
```

The first command records the original paths, options and source hashes in
`pipeline.json`. It accepts local `--checkpoint`, `--sdk`, `--description`,
`--gmr-source` and `--planner` paths. Resume with the same checkout and
`--work`. Use the same stopping flags to finish just the interrupted step.
The driver checks saved files, reuses completed stages and individual SDK
reports, and refuses changed settings or inconsistent results. The original
simulator trajectory is discarded when resuming from a training checkpoint.
`--sdk-only` permits SDK scoring and checks of existing results. Missing
training, selection or export artifacts cause an error in that mode.

### Decisions and outputs

* The defaults are `--teacher-target 48000`, `--teacher-end 36000` and
  `--select-teacher 30000`. The target sets the training schedule, the end
  bounds the number of updates, and the selected checkpoint supplies the
  student. Set all three on first use to change them. End and target must
  be 12,000-update boundaries up to 48,000. The driver scores every 4,000
  updates in the first segment and every 2,000 after that.
* To start a further teacher segment, overall completion and mean time must
  rise at the three decision points. The first segment uses 4k, 8k and 12k
  and keeps the 8k walking and 40 ms walking counts at 12k. Later segments
  use their start, midpoint and end. Both later points must retain the
  initial walking counts, and the end must retain the initial BONES and
  LAFAN daily counts. A failed continuation check stops additional teacher
  training. At the planned end, the driver uses the preselected checkpoint
  for distillation independently of the decision on further teacher updates.
* Student-only SDK reports cover 1,200, 4,000, 6,400, 7,200 and 8,000 updates.
  Both final reports must exceed 376/612 completions and 7.715686274509804 s
  mean survival, with at least 44/96 walks, 13/32 walks at 40 ms, 16/84
  daily and 316/432 BONES trials. Passing enables 6,000 additional PPO
  updates and paired SDK selection. Otherwise the driver skips PPO and
  integrates the 8,000-update student with its standalone report.
* See `logs/` for stage logs, `direct/` for original teacher training,
  `student/` for the selected teacher, SONIC and input models, `reports/`
  for the individual SDK trials, `receipts/` for checks and decisions
  and `arm/` for the exported arm-feedback bundle. The final check is
  `receipts/evaluate.json`. Replay of the 20 saved SDK panels reproduced
  both teacher continuation decisions, the stop at 36k and the PPO skip.
  A CPU replay recreated the selected teacher directory and exported the
  saved 8k student with and without arm correction from archived SDK results,
  with zero maximum difference from either original export across 64 inputs
  and all 24 outputs per input.
  An empty-directory Slurm preflight and its restart produced identical
  plan and checkout hashes with the real inputs, including 42 LAFAN
  recordings and 5,961 SMPL paths (three absent). The complete student
  measurements come from the earlier segmented commands. The December 29
  Slurm run [stopped at 24k](INTEGRATION.md#why-the-clean-run-stopped-at-24000).
  Its final teacher receipt records failed completion, walk and daily checks.
  There is no student or final evaluation receipt from that run.

If a verified teacher misses a required continuation check, the current
driver prints `PM01_TEACHER_GATE_STOP`, the failed checks and the receipt
path, then exits with status 1. Restarting the same work directory validates
the saved files and decision again. It cannot turn that decision into a pass
or launch another training segment. Earlier versions raised a generic
`ValueError` at this point. A missing or changed file remains a verification
error. Use the [matched support replay](INTEGRATION.md#matched-foot-support)
to investigate the same teacher conditions without launching training.

The optional native speed teacher, explicit knee and get-up controllers,
jump corrections and the research bundle's 60 ms tracker weights use
separate procedures. The existing fixed-length command below remains
available for training through all stages without these validation decisions.

## One command from public inputs

Follow [Environment and data](#environment-and-data) first. Install the MNN runtime for the optional speed teacher. Run from the checkout root in an allocated Isaac training environment with W&B configured. Use a fresh work directory and an unused bundle path.

```bash
python -m pm01 --profile full --work /scratch/pm01-full \
  --bones /datasets/bones --lafan /datasets/lafan1.zip \
  --features all --smpl-dir data/smpl_filtered \
  --pico-preview --speed-teacher --arm-height-output /scratch/pm01-sim
```

This trains a new student without previous PM01 jobs. Repeat the command with the same paths to resume from saved stages. See [Train and evaluate](#train-and-evaluate) for the small smoke run and how to inspect the validation scores, export and stage receipts.

`--features all` covers the recipe's input modes. Speed calibration depends on the velocity teacher passing its checks. The optional `--pico-preview` step trains the 60 ms PICO-format predictor and compares it with extrapolation on the selected student. The [explicit SDK get-up command](#run-the-dedicated-sdk-get-up-command), the knee controller and jump landing tests have separate procedures. Completing the recipe does not establish that the new student matches the [research controller's results](#simulation-results-on-the-trained-research-controller).

### Splitting the Isaac teacher across allocations

The full recipe has a 48,000-update teacher. If it exceeds a job limit, add
`--through teacher --teacher-until 12000` to the full command above. This
prepares the original recordings and stops at update 12,000. For later
allocations use the same work directory and cumulative bounds of 24,000 and
36,000. Omit both flags to finish the remaining teacher updates and proceed
to the student. To stop at a stage boundary, keep `--through teacher` or
`--through distill`. Each invocation runs in the current allocation only.

The intermediate receipt `teacher/segment-12000.json` binds the saved weights
to their update count. The next segment replaces `teacher/last.pt`. Set
`PM01_KEEP_EVERY=4000` before training to keep numbered teacher checkpoints
at multiples of the save interval. PPO restores the policy, critic, optimizer
and scheduler. Simulator states and random trajectories restart. Intermediate
segments use separate W&B runs in the recipe group. The final teacher writes
`teacher/complete.json`.

For a CPU validation before distillation, use a retained checkpoint and
the same SDK and description paths, if supplied during preparation.

```bash
python -m pm01.teacher_validation --teacher-only --work /scratch/pm01-full \
  --checkpoint /scratch/pm01-full/teacher/update-12000.pt \
  --out /scratch/pm01-full/sdk-12000.json --workers 2
```

Before resuming, check the current teacher segment against its SDK reports.
For the first segment, save the reports above as `sdk-4000.json`, `sdk-8000.json`
and `sdk-12000.json` using the corresponding numbered checkpoints.

```bash
python -m pm01.verify_teacher_segment --work /scratch/pm01-full \
  --reports-dir /scratch/pm01-full --milestones 4000 8000 12000 --wandb
```

The last update must match the current resume checkpoint. The check recomputes
the metrics from the individual validation trials, including the LAFAN walk
subset at 40 ms. With `--wandb`, it checks the training update, every reported
group count, and the uploaded report contents. It makes up to four read attempts
if a run has just finished syncing. It never starts training or uploads results.
Use the next segment's cumulative update numbers for later checks.
To measure regressions, add `--baseline /scratch/pm01-full/sdk-12000.json`
when checking the next segment. Each report includes gains, losses and the
change in mean survival time by motion group and command delay. Cases must
match by clip, starting pose, damping profile and delay. The baseline must
come from the same validation library. This comparison does not select a model.

### Distilling a validated earlier teacher

If the teacher stops improving, keep its original training directory intact.
For example, after completing a 36,000-update segment, score a retained
30,000-update checkpoint as above and create a fresh student directory.

```bash
export PM01_DESCRIPTION=/scratch/pm01-full/sources/description PM01_SDK=/scratch/pm01-full/sources/sdk
python -m pm01.select_teacher --work /scratch/pm01-full --update 30000 \
  --report /scratch/pm01-full/sdk-30000.json --out /scratch/pm01-student
PM01_KEEP_EVERY=400 python -m pm01 --profile full --work /scratch/pm01-student \
  --teacher-updates 30000 --through distill --save-every 100 \
  --bones /datasets/bones --lafan /datasets/lafan1.zip \
  --description /scratch/pm01-full/sources/description --sdk /scratch/pm01-full/sources/sdk
python -m pm01.teacher_validation --student-only --work /scratch/pm01-student \
  --student-checkpoint /scratch/pm01-student/distill/update-8000.pt \
  --out /scratch/pm01-student/sdk-8000.json --workers 2
```

Use the original SDK and description directories throughout. For separate
validation commands set `PM01_SDK` and `PM01_DESCRIPTION` to those paths.
The new directory contains copies of the prepared inputs, fixed weights,
validation report and a hashed `teacher/selection.json` receipt. This records
the selected, trained and planned update counts separately. It leaves the
original recipe resumable and creates a separate W&B group for the student.
To continue through PPO and export, use the full command with the new work
directory, the same `--teacher-updates` and model paths, and a fresh output
directory. Omit `--through distill`. Retain the original environment count
and seed when overriding their defaults.

### Checking input modes when the student fails the PPO criteria

Use a separate copy of the completed student work directory before starting
PPO. The standalone SDK report must cover the final distilled weights and
the exact validation library. The following commands export the robot
controller, train the input adapters and evaluate the input modes without
updating the robot policy. Set the original SDK and description paths as above.

```bash
python -m pm01 --profile full --work /scratch/pm01-integration \
  --bones /datasets/bones --lafan /datasets/lafan1.zip \
  --teacher-updates 30000 --integrate-distilled /scratch/pm01-student/sdk-8000.json \
  --description "$PM01_DESCRIPTION" --sdk "$PM01_SDK" \
  --features all --smpl-dir data/smpl_filtered --pico-preview \
  --arm-height-output /scratch/pm01-integration-arm
python -m pm01.verify_recipe --work /scratch/pm01-integration --distilled-only \
  --features all --pico-preview --arm-height-output /scratch/pm01-integration-arm --wandb
```

The verifier recomputes the SDK counts from the saved cases. It records
zero student PPO updates and checks the export against the selected
distilled checkpoint. The default full-recipe check rejects this partial
result. Keep the original student directory for any subsequent PPO run.
This procedure uses simulated tracking inputs. The planner's 2.2 m/s
command is assessed by the measured speed of the robot.

### Comparing the integrated student with earlier controllers

The [full input run](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/3djbajw0)
used the 30,000-update teacher and the final 8,000-update SONIC student.
It kept the controller frozen while fitting the input models. The walking
check required 44 of 96 trials at both 7,200 and 8,000 updates. The student
completed 43 and 41, so the run skipped controller PPO. The student completed
387 of 612 standalone SDK trials. The earlier student completed 376 and the
research controller completed 439. We kept the research controller.

The two student columns below use the same validation recordings, two damping
settings and 0, 20 and 40 ms command delays. Each trial lasts up to ten
seconds. The 64 recordings include 62 with paired SMPL data. The earlier
column uses the 24,000-update teacher's student (419085, evaluated in 421359).
The current column uses 641573, evaluated in 643889. Gains and losses count
changes to individual trials. The last two rows use 180 ms of future input.

| Simulated input | Trials | Earlier | Current | Gained | Lost | Mean time change (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Robot reference | 384 | 280 | 286 | 23 | 17 | −0.118 |
| Public SMPL encoder | 372 | 92 | 84 | 7 | 15 | −0.223 |
| Adapted SMPL encoder | 372 | 266 | 284 | 25 | 7 | +0.263 |
| Public VR encoder | 384 | 95 | 83 | 6 | 18 | −0.345 |
| Adapted VR with recorded legs | 384 | 272 | 267 | 17 | 22 | −0.104 |
| VR with planner legs | 384 | 47 | 41 | 6 | 12 | −0.122 |
| Head and hands with past history | 384 | 58 | 106 | 48 | 0 | +1.143 |
| Three-point reference estimate | 384 | — | 175 | — | — | — |
| Five-point reference estimate | 384 | — | 246 | — | — | — |

On the [virtual PICO panel](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/2xj8013p),
adaptive prediction at 60 ms completed 274/372 versus 266/372 for extrapolation,
gaining 11 and losing 3. In the [walking hand check](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/stucv7yl)
the student stayed upright in the rest and gesture trials at all three delays.
For a requested 20 cm left hand lift, the left hand rose 20.14–20.35 cm
and the right moved at most 1.07 mm vertically. With a 0.65 m/s request,
mean forward speed during the gesture over seconds 2–6 was 0.430–0.596 m/s,
down from 0.586–0.616 m/s for the earlier student.

With the original G1 planner, the current student and the research controller
(400798/500) both completed 6/6 at 0.8 m/s. Their measured forward medians
over seconds 3–9 were 0.696–0.800 and 0.727–0.754 m/s, respectively.
At 2.2 m/s both completed 0/6. The student stopped tracking at 0.64–3.78 s
and the research controller at 3.82–6.66 s. The 2.063 m/s reference speed
describes the planner output. The dedicated running references used in the
[research controller checks](#replaying-the-frozen-research-controllers)
exercise a different command path.

The student bundle adds arm height feedback to robot references. On five
training starts at 0 and 40 ms the PyTorch and TorchScript outputs agreed
exactly over 1,593 physical frames. Corrections affected only arm joints
on 135 frames. Nine starts reached the 160-frame limit. One ended at 3.06 s.

### Replaying the 60 ms input comparison

Use the installed research bundle and the arm output from the distilled
integration command. Both use the **same** 60 ms three- and five-point
estimators from the research bundle. Each uses its own SMPL adapter and
PICO predictor. The SMPL and PICO paths send tokens directly to the decoder.
The tracker estimators produce robot references and use arm feedback.
The full training command above produces the separate 180 ms estimators.

Use the full validation library and the original BONES and paired SMPL files
listed in the [fixed 15-clip panel](config/input_validation.json). This is
a regression check on 13 known validation people. All inputs are simulated.
Each new output directory gets a plan with the model and code hashes. Running
the same command after interruption reuses finished modes and resumes from
the last complete six-condition clip. Keep the original plan and reports
together. Use a fresh directory if the inputs change.

```bash
unset PM01_SDK PM01_DESCRIPTION
RESEARCH=/scratch/pm01-sim-integrated
WORK=/scratch/pm01-integration
ARM=/scratch/pm01-integration-arm
RESULTS=/scratch/pm01-input-regression
COMMON=(--library "$WORK/data/validation.pkl" --bones /datasets/bones
        --smpl-dir data/smpl_filtered --trackers "$RESEARCH/modes" --workers 2)
python -m pm01.input_regression replay "${COMMON[@]}" --bundle "$RESEARCH" \
  --pico-forecast "$RESEARCH/modes/pico-60ms/predictor/forecast.npz" \
  --output "$RESULTS/baseline"
python -m pm01.input_regression replay "${COMMON[@]}" --bundle "$ARM" \
  --pico-forecast "$WORK/modes/pico-60ms/predictor/forecast.npz" \
  --output "$RESULTS/candidate"
python -m pm01.input_regression compare --baseline "$RESULTS/baseline" \
  --candidate "$RESULTS/candidate" --output "$RESULTS/comparison.json"
```

The comparison gives results per recording and per delay. Arm and ankle
errors use the shared portion of each pair of trials, aligned by pelvis
heading. Each recorded side contributes equally. The reconnect sequence
removes the right ankle on frames 18–42 and 66–87 and the left on 43–108.
A trial ending before frame 109 cannot measure recovery after reconnection.

The [paired measurements](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/pm01-full-modes-regression-20261223)
compare 90 conditions per row in the research and current arm bundles.
The paired root mean square errors (RMSE) are in cm and use only the time
until the first controller in each pair stops tracking.

| 60 ms input | Completed, research → current | Gained / lost | Mean seconds | Arm RMSE | Ankle RMSE |
| --- | ---: | ---: | ---: | ---: | ---: |
| SMPL with held future frames | 62 → 40 | 2 / 24 | 8.203 → 6.354 | 6.56 → 7.96 | 9.42 → 10.98 |
| Virtual PICO with adaptive prediction | 83 → 63 | 0 / 20 | 9.633 → 8.514 | 6.38 → 7.83 | 9.00 → 10.66 |
| Three points | 48 → 47 | 3 / 4 | 6.448 → 6.469 | 4.11 → 5.04 | 7.62 → 8.55 |
| Five points | 71 → 72 | 1 / 0 | 8.357 → 8.292 | 4.87 → 5.95 | 5.60 → 6.65 |
| Five points with ankle outages | 68 → 66 | 4 / 6 | 7.948 → 7.720 | 4.16 → 5.11 | 5.95 → 6.49 |

The student's five-point completion count increased by one while arm and
ankle errors rose. With outages, 72 trials continued beyond reconnection
and 66 finished. All six losses relative to intact five-point tracking
came from one stooping clip, `injured_torso_stoop_down_R_004__A217`.
Foot position crossed the limit at 2.06–2.08 s, before both ankle inputs
returned at 2.18 s. The 90 virtual PICO trials reproduced the corresponding
full-panel completion flags, survival times, first failures and arm errors.
These comparisons use overlapping validation data.

#### Experimental support during ankle outages

For an ablation on the simulated G1 tracking geometry, use the same
five-point weights and 15 development clips as the regression above.
The optional estimator keeps a foot at its last measured pose when its
sole was nearly flat and stationary. It releases the estimate on sustained
torso movement or when a measurement returns. Missing ankle poses are
masked before computing support. The default estimator remains unchanged.

```bash
PM01_WORK="$ARM" python -m pm01.tracker_support_panel \
  --tracker "$RESEARCH/modes/five-point-60ms.pt" --policy "$ARM/controller/last.pt" \
  --plan pm01/config/input_validation.json --split development \
  --library "$WORK/data/validation.pkl" --bones /datasets/bones --workers 2 \
  --measure-ankles --alternating-ankle-reconnect --ankle-support-memory \
  --output "$RESULTS/support-student.json"
```

The [paired SDK trials](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/pm01-tracker-reconnect-20261224)
use the same controller on each side of a comparison. Here the shared
tracking interval is computed before and after enabling support memory.

| Controller | Completed out of 90 | Gained / lost | Mean seconds | Arm RMSE (cm) | Ankle RMSE (cm) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Research | 68 → 69 | 3 / 2 | 7.948 → 8.172 | 4.24 → 4.34 | 5.99 → 5.58 |
| Full-data student | 66 → 69 | 6 / 3 | 7.720 → 8.030 | 5.74 → 5.80 | 6.54 → 6.49 |

All five losses occurred at 40 ms of command delay and exceeded the foot
position error limit. Both controllers also had higher arm error. The
estimator failed the retention and arm accuracy checks. This virtual
tracker experiment used known validation subjects only.

### Checking an existing run without restarting it

Use the same work directory and request the outputs you want to check. This
command reads saved results. It never starts a trainer, runs a simulation,
creates a W&B run or writes to the work directory.

```bash
python -m pm01.verify_recipe --work /scratch/pm01-full \
  --features all --pico-preview --arm-height-output /scratch/pm01-sim --wandb
```

The default check covers prepared data, split membership, stage receipts,
paired validation conditions, both student checkpoints, the selected student
and its export. The three optional output flags also check the mode adapters,
tracking references, planner and walking-hand reports, PICO predictor and
paired measurements, and arm bundle. A missing requested output or a mismatch
raises an error. The JSON includes completion counts and recorded run URLs.
A successful check says the files agree. It sets no minimum performance.

Omit `--wandb` to check local files offline. With it, the checker reads each
recorded run by URL, verifies its state and compares the uploaded reports
and PICO files with local copies. Early three- and five-tracker fits were
ungrouped. They appear individually in the JSON. The integrated training
command now supplies the recipe group to those trainers as well.

The December 15 clean CPU smoke check at `9891c50` used a public G1 checkpoint, one BONES
training clip and one validation clip from another person. Each of the three
training stages ran two updates (96 control frames). All 12 W&B runs finished,
and the seven arm bundle files matched. The student completed 0 of 54 mode
trials. Both PICO methods and the 0.8 and 2.2 m/s planner commands each
completed 0 of 6 trials. The walking hand probe maintained stance in both
motions at 0 of 3 delays. This smoke check did not train the speed teacher or
get-up controllers. To reproduce its configuration, add `--backend sdk`,
`--workers 1`, `--pico-preview` and `--arm-height-output /scratch/pm01-smoke-arm`
to the [smoke command](#train-and-evaluate). Keep the G1 MJCF and meshes
under `gear_sonic/data` when staging the checkout.

## Replaying the frozen research controllers

The December 15 SIM bundle is for replaying the existing models together. Use the
training command above to produce a new student. The two paths have different
inputs and independently measured results.

If you already have the integrated bundle, set `PM01_WORK` to its directory,
unset any SDK override and run the local check. It needs the Python simulation
environment and this checkout. It does not need Slurm, an earlier training tree,
W&B access or the original recordings.

```bash
unset PM01_SDK PM01_DESCRIPTION
export PM01_WORK=/scratch/pm01-sim-integrated
python -m pm01.sim_suite check --work "$PM01_WORK" --output /scratch/pm01-check
```

To assemble the same bundle from saved artifacts, supply the command bundle
with arm feedback, input adapters, direction and jump references, the knee
student, the [four frozen get-up actors](#run-the-dedicated-sdk-get-up-command)
and the local PICO predictor. Use fresh output paths. Add `--sdk "$SDK"` if
the command bundle has no `sources/sdk`. The optional `--check-output` runs
the same check immediately after installation.

```bash
python -m pm01.sim_suite pack --base "$COMMAND_BUNDLE" \
  --knee "$KNEE_COMMAND/knee-rise.pt" --getup "$RECOVERY/getup.pt" \
  --pico "$PICO_MODEL/forecast.npz" --output "$PM01_WORK" \
  --check-output /scratch/pm01-install-check
```

The installer copies the allowlisted files into a temporary directory, rewrites
the two robot models to use local meshes, verifies the [artifact hashes](config/sim-suite.json)
and [SDK files](config/sdk-blobs.json), then renames the directory. Weights and data
are supplied locally and are excluded from Git. You can move the installed tree
and run `python -m pm01.sim_suite verify --work "$PM01_WORK"` to recheck it.
Keep logs, recordings and check output outside this tree. A different reference,
actor, SDK file, extra file, symlink or edited manifest fails verification.

The SDK check compares the loaded SONIC with its TorchScript export, loads each
specialist and adapter, exercises the predictor and runs the first seeded course
in [running heading validation](config/running_heading_validation.json). The
route uses one continuously simulated robot at 0 ms with SDK damping. It starts
at rest, accelerates, changes heading, sidesteps and stops. Inspect `check.json`
and the per-segment velocities in the adjacent JSON. The check exits nonzero
if any route segment fails. This is a regression check on a known course.

After moving the bundle to a different directory, the robot completed all five
segments over 1,365 control steps. Over the last two seconds of each segment,
the two runs averaged 2.13 and 2.14 m/s along the commanded headings. The
sidestep averaged 0.26 m/s to the right and the stop averaged below 0.001 m/s.
Mean heading error in the second run was −16°. These are results on one seed. On separate
recorded starts, eight stationary get-up decisions and six knee-to-walk results
reproduced the original scores, including failures. Only one of those six knee
trials continued into a successful walk.

The relocated inputs reproduced all 24 measured joint positions and the base
position on 180 PICO-format frames, 120 three-point frames and 150 five-point
frames. The five-point input included 69 frames with one ankle missing and 22
with neither ankle present. These were short offline streams with 60 ms of
lookahead. The PICO example used a training recording converted to local joints
and root rotations. An axis-angle packet alone cannot drive the local forecast.
This check measures reproducibility on those streams. Use the person-level
validation results below to judge tracking quality.

| Purpose | Paths under `PM01_WORK` | Scope |
| --- | --- | --- |
| Ordinary SONIC | `controller/last.pt`, `references/` | Robot reference, walking, running and command transitions |
| SMPL and VR | `modes/smpl.pt`, `modes/vr.pt`, `modes/headset.pt` | Require compatible input packets |
| Buffered trackers | `modes/three-point-60ms.pt`, `modes/five-point-60ms.pt` | Use `--allow-ankle-disconnect` with the five-point mode for compact packets |
| PICO-format input | `modes/pico-60ms/predictor/forecast.npz` | Optional 60 ms forecast with `--pico-adaptive`. The longer measured buffer remains the default |
| Explicit knee rise | `recovery/knee-rise.pt` with `controller/last.pt` | Use the knee policy for the rise and the ordinary controller for standing |
| Explicit stationary get-up | `recovery/getup.pt` | Four separate SDK actors, exact state, paused selection and zero command delay |

Use the [knee-rise example](#an-explicit-knee-rise-command-in-sdk-simulation)
with `--policy "$PM01_WORK/controller/last.pt"` and
`--rise-policy "$PM01_WORK/recovery/knee-rise.pt"`. For stationary recovery,
use `--bundle "$PM01_WORK/recovery/getup.pt"` with the get-up example. Scored
replays need a separately supplied motion panel or library. These actions require
explicit commands. Loading the bundle leaves the ordinary policy unchanged.
The optional G1 planner still requires its own ONNX file. Forecast, jump and
recovery performance require their own physical evaluations.

### Checking a jump and the return to standing

Use `--include-jumps` to run the steering and jumping checks in one command.
If the steering check is already complete, use the second command alone.

```bash
python -m pm01.sim_suite check --work "$PM01_WORK" --include-jumps --output /scratch/pm01-all
python -m pm01.sim_suite jumps --work "$PM01_WORK" --output /scratch/pm01-jumps
```

The jump check replays the explicit jump from 16 known standing perturbations
with SDK and nominal damping, each at 0, 20 and 40 ms. It uses the five packaged
action corrections. At 20 ms with SDK damping it uses the original jump
command. The historical control had only the 40 ms SDK correction. The
[paired validation record](config/sim-jump-validation.json) fixes one outcome
per seed and setting, in seed order. The control comes from the
[previous SDK run](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/pm01-jump-actions-by-drive-20261203).
A different success on any one start fails the reproduction check, even if the
total count stays the same. No policy or seed is selected in this check.

Read `summary.json` for the per-setting comparison and `trials.json` for
individual physical measurements. The combined command writes these files
under `jumps/`. The scores answer two separate questions.

* `jump` counts completed reference sequences with a clean takeoff and landing.
  Both soles must clear the ground by at least 3.5 cm at the peak of a flight
  lasting at least three control ticks. The original foot-contact and final
  one-second stability checks still apply.
* `jump_and_hold` also requires 100 further ticks of standing under the ordinary
  SONIC controller. The robot keeps its state, action history and delay queue.
  The target stays at the final pose. Every 20 ms sample must have foot-only
  support with at least 10% of body weight in vertical foot load, root height
  above 0.65 m and an upright-axis projection above 0.85. Horizontal drift must
  stay within 0.20 m of the handoff. Tracking termination remains active.
  A failed hold cannot erase an earlier successful jump. The extra hold is
  reported separately from the reproduction exit status.

All 96 original physical scores and termination records matched after moving
the bundle. The two configurations below use the same starts. The extra two seconds were
measured only for the integrated configuration.

| Damping | Delay | Prior control | Integrated jump | Jump plus 2 s hold |
| --- | ---: | ---: | ---: | ---: |
| SDK | 0 ms | 11/16 | 16/16 | 16/16 |
| SDK | 20 ms | 3/16 | 3/16 | 3/16 |
| SDK | 40 ms | 3/16 | 3/16 | 3/16 |
| Nominal | 0 ms | 5/16 | 7/16 | 7/16 |
| Nominal | 20 ms | 1/16 | 9/16 | 9/16 |
| Nominal | 40 ms | 6/16 | 10/16 | 10/16 |

The integrated command gained 23 starts and lost four, all four at zero delay
with nominal damping. There were 75 qualifying flights ending in foot contact.
Only 48 completed the jump and the original stability checks. All 48 held for
the extra two seconds. Across those holds the lowest measured vertical foot
load was 97% of body weight and the greatest horizontal drift was 1.35 cm.
Of the 48 early terminations, 41 included foot position error. These results
apply to a single explicit jump from perturbed standing starts.

## Running and three-tracker imitation in the serial simulator

The validated motion bundle adds a running reference and a buffered three-point estimator to the daily SONIC controller. Set `PM01_WORK` to a prepared daily bundle containing `controller/last.pt`, the SDK and model assets. Download the reference, its course calibration, and the tracker estimator into that directory or use the files produced by the full training recipe.

```bash
python - <<'PYTHON'
import os
import wandb
run = wandb.Api().run("obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/pm01-fast-vr-20261202")
for path in ["references/run-2p2.npz", "references/run-course.json", "modes/headset-reference.pt"]:
    run.file(path).download(root=os.environ["PM01_WORK"], replace=True)
PYTHON
python -m pm01.sim --work "$PM01_WORK" --policy "$PM01_WORK/controller/last.pt" \
  --mode planner --command 30 2.2 0 0 --run-reference "$PM01_WORK/references/run-2p2.npz" \
  --official-run-start --repeat-stride --course-calibration "$PM01_WORK/references/run-course.json" \
  --output "$PM01_WORK/running-30s.json"
python -m pm01.vr_input --input virtual --seconds 6 | \
  python -m pm01.live --work "$PM01_WORK" --policy "$PM01_WORK/controller/last.pt" \
    --mode headset --tracker-reference "$PM01_WORK/modes/headset-reference.pt"
```

The running command holds the official standing posture for two seconds, performs a one-second handover and runs for the requested duration. A native PM01 gait model generated the reference before playback. SONIC alone supplies the simulated motor commands. The 10-second benchmark passed all 48 combinations of eight perturbed physical starting poses, 0/20/40 ms external latency and two damping profiles. A one-tick minimum transit adds 20 ms at zero external latency. For longer commands the reference repeats a matched steady stride with a six-frame blend. The uncorrected repeated stride accumulated 15–17 m of lateral travel in 30 seconds. A fixed heading correction calibrated on those six nominal-stand training rollouts reduced the maximum lateral deviation to 1.32–1.48 m in 24 further trials from four perturbed standing poses. All 24 completed the 30-second command. Forward speed after acceleration had a median of 2.15–2.19 m/s and a tenth percentile of 2.00–2.07 m/s. The report includes achieved XY displacement and maximum cross-track deviation. The single-command preset covers forward running. The command-sequence results below cover turning and stopping.

The headset estimator receives left hand, right hand and head poses at 50 Hz. It uses nine subsequent measured packets (180 ms) to infer PM01 joint targets and root motion, then feeds them to the robot-reference encoder. Playback emits the input frame numbers actually consumed. The selected estimator was fitted on 345,600 frames from 3,600 training clips and 224 people. On 16 further validation clips it completed 42/96 physics conditions compared with 26/96 for the causal headset adapter. Mean tracking time rose from 4.58 to 5.50 s. On the frames both controllers tracked, the pelvis-relative distal arm position RMSE fell from 3.84 to 3.51 cm. The operational virtual headset walking and hand-position mode remains available with `--legs planner --hands position --adapter ...`. [Validation, simulator inputs and video](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/pm01-fast-vr-20261202)

`python -m pm01 --features all` fits the buffered estimator from the training subjects and scores the selected robot controller on virtual tracker recordings. The speed recipe (`--speed-teacher`) builds the native running reference from the accepted gait teacher and runs the selected SONIC in MuJoCo. The reference and tracker estimator are copied into `--arm-height-output` when present. The combined recipe then calibrates the course on the exported controller and writes `references/run-course.json` after verifying the 30-second command at four other starting poses. Full-scale physical performance depends on the particular trained controller.

### Foot trackers and changes of running command

The five-tracker estimator consumes world-space poses in the order **left hand, right hand, head, left ankle, right ankle**. All five poses share an OpenXR tracking origin. Each frame carries positions in metres and xyzw quaternions. It uses the same 180 ms input buffer as the three-tracker estimator. Keep the original three-tracker weights for a headset and two controllers. The PICO publisher's pelvis-local 24-joint recordings use the separate SMPL input path. Download the ankle estimator and slowdown calibration into the prepared bundle:

```bash
python - <<'PYTHON'
import os
import wandb
run = wandb.Api().run("obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/pm01-support-commands-20261203")
for path in ["modes/five-point-reference.pt", "references/run-slowdown.json"]:
    run.file(path).download(root=os.environ["PM01_WORK"], replace=True)
PYTHON
```

Replay a recording with both ankles measured:

```bash
python -m pm01.vr_input --input bones --csv "$BONES_CSV" --ankles --seconds 6 |
  python -m pm01.live --work "$PM01_WORK" --policy "$PM01_WORK/controller/last.pt" \
    --mode headset --tracker-reference "$PM01_WORK/modes/five-point-reference.pt"
```

The 7,000-update five-point fit used 345,600 sampled frames from 3,600 training recordings and 228 people. Compared with the packaged three-point estimator it completed 78 vs 42 of 96 development conditions, 42 vs 24 of 72 additional conditions, and 36 vs 18 of 54 conditions from nine further people. The six conditions per clip are two damping profiles and three command delays. In the 72-condition panel, both crouches improved from 0 to 6; one right-side pickup fell from 6 to 0. On the same panel, simulated PICO-format SMPL-24 completed 51 of 72. Six longer SMPL recordings (15.78–18.28 s) completed 25 of 36 conditions. Device calibration and tracking noise remain unmeasured. [SDK rollouts and fitted weights](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/pm01-support-commands-20261203)

For sequences of running commands, the calibrated planner changes cadence, limits the rate of turns and leans inward using commanded speed and yaw rate. Each forecast uses commands received up to that simulator frame. Position, velocity, action history and queued motor targets carry through deceleration, stance and restart. The tested speeds are 0, 1.4 and 2.2 m/s, with course and facing aligned within ±30°. The full strict tracking and command checks passed for 18/18 combinations across three sequences, with 34–40 s of simulation including the standing start. The internal 20 ms command buffer also applies at zero external delay.

```bash
python -m pm01.sim --work "$PM01_WORK" --policy "$PM01_WORK/controller/last.pt" --mode planner \
  --run-reference "$PM01_WORK/references/run-2p2.npz" --course-calibration "$PM01_WORK/references/run-course.json" \
  --repeat-stride --official-run-start --causal-commands --standing-perturbation-seed 745013 \
  --command 5 2.2 0 0 --command 5 2.2 0.523598775598 0.523598775598 \
  --command 5 1.4 0.523598775598 0.523598775598 --command 6 1.4 -0.349065850399 -0.349065850399 \
  --command 5 0 -0.349065850399 -0.349065850399 --command 8 2.2 0 0 --output commands.json
```

For commands received during simulation, `python -m pm01.run_command_stream` accepts one JSON line per 50 Hz tick on stdin. Supply `--policy`, `--reference`, `--calibration`, `--seconds` and `--output`. Start with `{"frame":0,"speed_mps":2.2,"course_deg":0}`. Send `{"frame":1}` to keep the current command. Include both `speed_mps` and `course_deg` on a change. The stream waits for each packet and rebuilds the checked trajectory when a command changes. In the 34-second SDK trial, the initial reference took 3.00 s to prepare. Reusing the model reduced the five subsequent replans to 0.80–1.17 s each. A 50 Hz joystick requires a 20 ms update interval.
Pass `--rolling` to update the 50 Hz SONIC horizon in eight-frame blocks and replan on the tick a command arrives. This mode accepts continuous speed from 0 to 2.2 m/s and courses within ±180° after the initial forward command. A requested course is approached at a limited turn rate. The measured 34 s command sequence with SDK damping and 40 ms motor delay passed every speed, direction and stop window. It spent 9.2–11.4 ms updating the reference on command changes in one CPU replay. See `control_wall_s` for every full tick on the local machine. Input range and validated motions are recorded separately.

In SIM headset mode, the tracker weight file determines the number of future packets required. Five-track packets may include an `ankle_valid` array of two booleans in left/right order. Supply positions and rotations for the full packet, with placeholder values for an invalid ankle. A short-preview estimator can be fitted with `python -m pm01.low_latency_trackers prepare` and `fit` using the original paired training bank. For SMPL-24 replay the buffered input accepts `--smpl-lookahead 3` for a 60 ms buffer at 50 Hz. Predictions beyond the latest measured pose hold that pose through the end of the SONIC horizon. The default remains nine future packets.


`python -m pm01 --features all` now trains, scores and exports the five-tracker estimator alongside the three-point input. The smoke recipe ran from original sources with two updates per training stage. A newly trained running controller requires its own measured slowdown calibration. When the speed pipeline qualifies a running source and course, the recipe writes the slow calibration and sequence score under `command-audit-*/`. Pass that directory's `slowdown.json` as `--slowdown-calibration`. The distributed preset's fixed correction is tied to the hashes of its controller, running reference and calibration.

## Environment and data

Use Python 3.11, Git LFS, and the repository's SONIC training environment. Install Isaac Sim and Isaac Lab for the GPU backend. The tested versions were Isaac Sim 5.1, Isaac Lab 2.3.2.post1, PyTorch 2.7, MuJoCo 3.12, Mink 1.4, and ONNX Runtime 1.32. The serial CPU backend uses the same GEAR-SONIC Python models. Follow the [upstream training installation](../README.md#sonic-training).

```bash
git lfs pull
pip install -e 'gear_sonic[training]'
pip install 'git+https://github.com/engineai-robotics/GMR.git@71e02c0598f6d6c6fe1514bf1d69bc24e82f801e' \
  'mink==1.4.0' 'mujoco==3.12.0' daqp onnxruntime huggingface_hub wandb
python download_from_hf.py --training
```

Supply a directory containing `g1/csv/…`, the original LAFAN1 ZIP with the BVH files at its root, and the paired `data/smpl_filtered/<motion>.pkl` files extracted by the download script. The public G1 checkpoint, planner ONNX, EngineAI robot description, SDK model and GMR revisions are pinned in the recipe. Local caches can be supplied with `--checkpoint`, `--planner`, `--description`, `--sdk` and `--gmr-source`. The output directory contains the checkpoints. Git contains the training code and the split manifest. [BONES-SEED](https://huggingface.co/datasets/bones-studio/seed) · [LAFAN1](https://github.com/ubisoft/ubisoft-laforge-animation-dataset) · [pinned GEAR-SONIC release](https://huggingface.co/nvidia/GEAR-SONIC/tree/6733128a3d8a523b1418b06bca3cdf61c8b0987f)

## Train and evaluate

Run from the checkout root in an allocated training environment. Set your W&B credentials before running, or pass `--no-wandb` for local logging.

```bash
python -m pm01 --work /scratch/pm01-smoke --profile smoke --features all \
  --bones /datasets/bones --lafan /datasets/lafan1.zip --smpl-dir data/smpl_filtered
```

- **Smoke** runs two updates per stage. It uses a walk from each of two disjoint BONES subjects to verify retargeting, physics, training, export and inference. The extended input paths run on the newly trained controller.
- **Full** uses `--profile full` and a new work directory. The default Isaac recipe uses 1,024 environments and 48,000 teacher / 8,000 distillation / 6,000 decoder PPO updates. The manifest lists 6,026 candidate training motions and 86 validation motions. All 6,112 raw motion sources in this manifest were present in the release used for verification. The released SMPL package lacked one paired training motion and two paired validation motions. The SMPL stage records missing sources and uses available pairs. Robot and VR scoring keeps the original motion set. The data stage records actual accepted motions and rejection reasons. This recipe consolidates the training stages. Reproducing the previously selected research controller's performance at full scale remains a separate experiment.
- **CPU** uses `--backend sdk` to train and evaluate in serial MuJoCo. **Prepare only** uses `--through prepare`. Resume an interrupted run with its original arguments and work directory. Training restores saved weights and optimizer state with new simulator episodes. Use `--save-every` to set the checkpoint interval, and `--workers` to control retargeting parallelism.
- **Isaac physics** assigns alternating environments to the nominal or SDK-clamped drive damping profile and uses SDK passive joint viscosity in half. The initialization reads the values back from PhysX.
- **Evaluation** uses held-out subjects, 0/20/40 ms command delays and two damping configurations. The per-clip results include completion, survival and first failure. Check `evaluation/complete.json`, `evaluation/results.json`, the robot-reference TorchScript export `evaluation/pm01.pt`, and `modes/complete.json`. W&B links and hashes are in the stage receipts. Independent test data are reserved for final assessment.

### Additional everyday activities

A prepared Isaac workspace and a SONIC checkpoint with compatible actor and critic weights can start a separate decoder fine-tuning run. The training index adds BONES recordings of turning, expressive motion, obstacle navigation, exercise, reaching and kneeling. The converter checks each recording at 50 Hz and records rejected sources. PPO updates the last two decoder layers. On original training motions it also matches the frozen parent’s actions. The robot-reference inference interface is the standard SONIC actor.

```bash
python -m pm01.daily_finetune --source-work "$WORK" --work "$DAILY" --bones /datasets/bones \
  --checkpoint "$WORK/finetune/last.pt"
python -m pm01.teacher_validation --work "$WORK" --student-checkpoint "$DAILY/finetune/last.pt" \
  --out "$DAILY/sdk.json" --workers 4
```

Use `--prepare-only` to build and check the training library on CPU. Supply the same SDK and description paths as the parent run. The output records motion hashes, sampling counts, updated weights and the W&B run. The standard validation panel uses the original subjects and physical thresholds.

### Distal arm tracking in simulation

To package arm feedback in the same training command, add `--arm-height-output /scratch/pm01-arm-sim` to `python -m pm01`. The recipe uses its validation-selected student. An existing control bundle can also be extended with the following commands.

```bash
python -m pm01.arm_bundle --work "$WORK" --output "$ARM_SIM"
python -m pm01.sim --work "$ARM_SIM" --policy "$ARM_SIM/controller/last.pt" \
  --mode robot --key rock_out_002__A484 --output "$ARM_SIM/rock-out.json"
```

Choose a validation key in your local motion library. The new bundle contains an eager checkpoint and a TorchScript module accepting 1,410 input features per batch row. It reuses the prepared assets, motions and SDK. The addition estimates distal arm heights from measured joint angles, gravity and the robot reference. It applies bounded corrections to the ten arm outputs. SMPL and VR adapters retain the learned decoder and use the separately packaged adapter files.

On the established PM01 controller, SDK completions rose from 439 to 447 out of 612 paired validation conditions. Nine conditions gained a completion and one floor-motion condition lost it. All 59 previously completed walking trials still finished, including 19 at 40 ms. In six walking and hand-command trials the robot stayed upright and raised its left hand 20.1–20.3 cm for a 20 cm command. [Paired validation](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/xp9wbdmt) · [Walking and hand trials](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/zivsdxyl)

After checkpoint selection, 36 clips from eight additional validation people gave 179/216 completions, up from 173/216. One previously unsuccessful two-handed pickup gesture finished under all six delay and damping combinations. This exercise measures the body trajectory of the pickup gesture. The packaged controller and all three input adapters are available as the `pm01-sonic-sdk-daily-20261202` W&B model artifact. [Additional people](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/ct34v14l) · [Model and evaluation files](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/pm01-sim-daily-arm-20261202)

### Measured full-corpus run

A fresh run from public G1 weights and original recordings finished retargeting, teacher training, SONIC distillation, PPO, controller export and input-mode evaluation in 5 h 48 min 45 s on one GB200. It used 6,024 training clips, 86 validation clips, 1,024 environments and a shortened schedule of 4,000 / 1,200 / 600 updates. Two standing-start training clips were missing in this run. The current motion index includes both source recordings. The standard 48,000 / 8,000 / 6,000 schedule has a different compute budget.

| SDK validation completions | All 612 trials | BONES, new subjects (432) | LAFAN walking (96) | Other LAFAN (84) |
| --- | ---: | ---: | ---: | ---: |
| Established PM01 controller | 439 | 362 | 59 | 18 |
| Direct-reference teacher at 4,000 updates | 252 | 236 | 3 | 13 |
| SONIC after distillation | 246 | 236 | 1 | 9 |
| SONIC after PPO | 227 | 221 | 0 | 6 |

The recipe selected the distilled checkpoint for export. The established controller remains the general simulation policy. On the 64-clip input-mode panel the new controller completed 207/372 trials with aligned SMPL, 193/384 with aligned VR and reference legs, and 45/384 using only three tracked poses and their history. The planner’s 0.8 m/s command finished 3/6 trials. All six 2.2 m/s trials ended within 0.6 s. [Robot-reference comparison](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/s1m83un1) · [Teacher comparison](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/8p0hmg9q) · [Input modes](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/pqne1pfj)

To measure how much of a performance gap is already present in the teacher, run the direct teacher on the exact validation cases used to choose between the students. The following example continues the same Isaac teacher from 4,000 to 12,000 cumulative updates and retains its 8,000-update checkpoint. `WORK` is the original recipe output and `EXT` is a separate output directory. Use the original SDK and description paths in `PM01_SDK` and `PM01_DESCRIPTION` if the source run used external caches. The continued teacher restores its actor, critic, Adam state and scheduler and starts fresh simulator episodes.

```bash
python -m pm01.teacher_validation --work "$WORK" --out "$WORK/teacher-sdk.json" --workers 4
python -m pm01.extend_teacher --work "$WORK" --out "$EXT" --updates 12000 --keep-every 4000
python -m pm01.teacher_validation --work "$WORK" --checkpoint "$EXT/update-8000.pt" --out "$EXT/sdk-8000.json" --workers 4
python -m pm01.teacher_validation --work "$WORK" --checkpoint "$EXT/last.pt" --out "$EXT/sdk-12000.json" --workers 4
```

At 4,000, 8,000 and 12,000 cumulative teacher updates the same 612 SDK validation trials yielded 252, 301 and 335 completions. Mean tracking time rose from 6.27 to 6.75 to 7.26 seconds. LAFAN walking completions rose from 3 to 21 to 24 out of 96, and BONES completions on new subjects rose from 236 to 267 to 291 out of 432. Official standing starts accounted for 37, 43 and 48 completions out of 96 and overlap those motion groups. [8,000-update evaluation](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/k7s6ktx9) · [12,000-update evaluation](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/j9pfre1t)

To compare a newly distilled SONIC checkpoint with the two original students on those same trials, run the following command. It evaluates the new policy acting alone, including trials from the official standing pose.

```bash
python -m pm01.teacher_validation --work "$WORK" --student-checkpoint "$STUDENT" --out "$EXT/student-sdk.json" --workers 4
```

With the 12,000-update teacher and the same G1 initialization and 1,200 distillation updates, SONIC completed 319/612 trials with mean tracking time of 7.10 s. The previous student completed 246/612 in 6.11 s. Walking improved from 1 to 22/96 and new-subject BONES motions from 236 to 287/432. On other LAFAN motions the student completed 10/84 compared with its teacher's 20/84. The established simulation controller completed 439/612. [Student-only SDK evaluation](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/p4nfi31l)

To extend a completed teacher again, point `--from-continuation` at the previous continuation directory and give the new run its own output directory. The command checks the original recipe and motion data and resumes the teacher, critic, optimizer and scheduler at the completed update count.

```bash
python -m pm01.extend_teacher --work "$WORK" --from-continuation "$EXT" \
  --out "$EXT_24K" --updates 24000 --keep-every 6000
```

With the same training data, the 18,000- and 24,000-update teachers completed 361 and 387 of the 612 SDK trials. Walking completions rose to 36 and 46 out of 96, and new-subject completions to 308 and 319 out of 432. Other LAFAN completions were 17 and 22 out of 84, against 20 at 12,000 updates. Both teachers passed the registered validation criteria. The 24,000-update teacher ranked first. [18,000 updates](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/p26a8wwk) · [24,000 updates](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/fkgulkid)

To measure how much of this improvement transfers to SONIC, start a student from the original projected G1 weights with the new teacher. The following command reuses the original data, seed, environment count and student update budget. It saves the fixed teacher, student checkpoints, input hashes and W&B run information under `STUDENT_OUT`. Use a new directory outside `WORK`.

```bash
python -m pm01.distill_from_teacher --work "$WORK" --teacher "$EXT_24K/update-24000.pt" --out "$STUDENT_OUT"
python -m pm01.teacher_validation --work "$WORK" --student-checkpoint "$STUDENT_OUT/last.pt" --out "$STUDENT_OUT/sdk.json" --workers 4
```

With the 24,000-update teacher, SONIC completed 376/612 validation trials at the same 1,200 student updates. Mean tracking time rose from 7.10 to 7.72 s. Of the identical trials, the new student gained 71 completions and lost 14. The 24,000-update teacher completed 387 trials and the established simulation controller completed 439. [SDK evaluation and paired results](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/9fn6skyi)

| SDK validation group | Student from 12k teacher | Student from 24k teacher | 24k teacher | Established controller |
| --- | ---: | ---: | ---: | ---: |
| BONES new subjects (432 trials) | 287 | 316 | 319 | 362 |
| LAFAN walking (96 trials) | 22 | 44 | 46 | 59 |
| Other LAFAN motions (84 trials) | 10 | 16 | 22 | 18 |

For a 0.8 m/s planner command, the 24k teacher's student completed all six SDK trials across two damping settings and 0, 20 and 40 ms of delay. Median forward speed over seconds 3–9 ranged from 0.65 to 0.72 m/s. At a 2.2 m/s command, tracking ended after 2.12–3.86 s in all six trials. Separately, on 14 training motions containing a measured run and stop, it completed 12/84 trials and held the stop in two. None met the running-speed criterion. [Planner trials](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/9fn6skyi) · [Recorded running and stopping](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/pimlnr2n)

Continuing the direct teacher from 24k to 30k and 36k gave 387, 380 and 404 completions on the same 612 validation cases. Walking went from 46 to 41 to 41 out of 96. At 40 ms delay it went from 16 to 9 to 12 out of 32. Both later checkpoints missed the walking criterion for distillation. The 36k teacher completed 6/6 trials at a planner command of 0.8 m/s and 0/6 at 2.2 m/s. [30k evaluation](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/9qkbyn2y) · [36k evaluation](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/qn39bsad)

To test the effect of delay exposure, restart from the same 24k teacher and draw 0, 20 and 40 ms with equal probability at each episode reset. The original profile uses probabilities of 50%, 30% and 20%. Equal reset probabilities can yield different frame counts when episode lengths differ. The uniform profile records the actual control frames in each checkpoint under `delay_frame_counts`, ordered by increasing delay, and logs them to W&B every 100 updates.

```bash
python -m pm01.extend_teacher --work "$WORK" --from-continuation "$EXT_24K" \
  --out "$EXT_UNIFORM" --updates 36000 --keep-every 6000 --delay-profile uniform
```

With uniform draws, the 30k and 36k teachers completed 392 and 408 of the 612 SDK trials. New-subject completions rose to 326 and 345 out of 432. Walking fell to 42 and 39 out of 96. At 40 ms, the counts were 14 and 9 out of 32, compared with 16 for the 24k parent and 9 and 12 for the original same-update controls. Of the 294,912,000 additional training frames, 35.18%, 34.29% and 30.53% had 0, 20 and 40 ms delay respectively. Both checkpoints missed the walking criterion for distillation. [30k SDK evaluation](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/gv4nsiwv) · [36k SDK evaluation](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/d1ibu5im)

The same 36k teacher completed all six SDK trials with a planner command of 0.8 m/s. Median forward speed over seconds 3–9 ranged from 0.734 to 0.824 m/s across the six trials. With a 2.2 m/s command, all trials ended within 0.96–3.92 seconds. At 40 ms delay, the two damping settings reached the foot-position error limit after 0.96 and 0.98 seconds. The matched 24k parent and original-delay 36k teacher also completed 6/6 walking and 0/6 running trials. [Planner rollouts and matched comparison](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/pm01-teacher-d62d8a605640-teacher/files)

To test the training coverage of walking, score each recorded LAFAN training walk with the parent teacher across both starts, both damping settings and all three delays. The continuation below assigns half the original walking probability in its existing proportions and half in proportion to those weights times the observed failure fraction. The 24k teacher completed 339/492 training cases. Eight of the 41 walks failed all 12 conditions, while 16 completed all 12. The walking group retains 28.84% of the normalized draw probability. [Training walks](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/s9nfhfml)

Checkpoints record sampled starts and actual control frames for each training walk (columns 1 onward in sorted key order, with other clips in column 0).

```bash
python -m pm01.walk_sampling --work "$WORK" --checkpoint "$EXT_24K/last.pt" \
  --workers 4 --output "$WALK_SCORES"
python -m pm01.extend_teacher --work "$WORK" --from-continuation "$EXT_24K" \
  --out "$EXT_WALKS" --updates 36000 --keep-every 6000 --delay-profile original \
  --walk-scores "$WALK_SCORES"
```

The reweighted teacher finished 393/612 at both 30k and 36k. It completed 45 and 44 walking cases out of 96, including 13 and 12 out of 32 at 40 ms. On training walks, the 36k teacher finished 366/492, compared with 362 for the original 36k control and 339 for the 24k parent. On the eight training walks where the parent failed every trial, these counts were 30, 17 and 0 out of 96. All 41 walks were drawn during training. They accounted for 509,225 of 1,762,111 draws and 86,883,963 of 294,912,000 control frames. Both evaluation checkpoints missed the walking requirements for distillation. [Matched SDK results and per-clip exposure](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/pm01-walk-audit-423214)

To expand walking coverage, select disjoint ten-second windows from the original **training** walking recordings. Each new window reserves a one-second IK warm-up. The converter checks the retargeted motion at 50 Hz. Within each recording, half the walking sampling probability stays with the original clips and half goes to accepted new clips. Each recording keeps its total probability. The original validation library is used at evaluation.

Eight recordings yielded 63 candidate windows. Of these, 55 passed and eight exceeded the joint velocity or penetration limits. On the 55 added training windows, the 24k parent completed 88/220 trials at zero delay, 70/220 at 20 ms and 49/220 at 40 ms. It completed all 12 conditions on five windows and none on 27. The expanded training library contains 6,079 clips. [Parent performance on the new training windows](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/ji7l3tg4)

```bash
python -m pm01.walk_windows --work "$WORK" --out "$EXTRA_WALKS" --workers 4 \
  --per-source 8 --checkpoint "$EXT_24K/last.pt"
python -m pm01.extend_teacher --work "$WORK" --from-continuation "$EXT_24K" \
  --walk-windows "$EXTRA_WALKS" --out "$EXT_WIDE_WALKS" --updates 36000 --keep-every 6000
```

At 30k and 36k updates, the expanded teacher completed 389 and 397 of 612 validation trials. At 36k it finished 42/96 held-out walking trials, including 13/32 at 40 ms. The 24k parent finished 46 and 16 respectively. On the added training windows, completions rose from 207/660 to 287 at 30k and 320 at 36k. The 36k control trained on the original corpus completed 263/660 on those same windows. All 55 were sampled in the expanded run, for a total of 39,073,038 control frames. The parent remains the source for distillation. [Matched evaluations and training exposure](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/pm01-window-audit-424048)

To locate a walking failure, restart each two-second interval from its reference pose and velocity in the SDK. The continuous rollout supplies the original first-failure time. Each restart keeps the later reference frames available to the policy. The first interval must reproduce the original rollout up to its first failure or the end of the interval. The full 24k teacher had 26 training cases whose first failure came after two seconds. Eight of those intervals completed from the reset state. On validation, all 26 failures from reference starts occurred within two seconds. These measurements cover reference starts with two damping profiles and three delays. [Walking intervals](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/653l9zqm)

```bash
python -m pm01.walk_phase_probe --work "$WORK" --checkpoint "$EXT_24K/last.pt" \
  --train-baseline "$WALK_SCORES" --validation-baseline "$EXT_24K/sdk-24000.json" \
  --out "$DIAG/intervals.json" --workers 2
python -m pm01.walk_source_pose --work "$WORK" --out "$DIAG/pelvis.json"
python -m pm01.walk_seed_trial --work "$WORK" --checkpoint "$EXT_24K/last.pt" \
  --source-audit "$DIAG/pelvis.json" --training-sdk "$WALK_SCORES" --out "$DIAG/seed-pilot"
```

The source-pose audit compares each raw BVH pelvis rotation with the converted robot rotation at the corresponding time, using the calibrated axes from the IK configuration. On the validation recording `walk2_subject4_rep2`, median intended and converted tilt during the first two seconds was 7.5° and 42.6°. On `walk3_subject4_rep2` the source itself called for 102.2° of tilt. The seed trial places the initial IK pose at the source pelvis XY position and yaw before solving the original constrained motion. It writes candidate clips separately, checks their geometry, and runs the frozen teacher on the accepted training clips. [Source-pose comparisons](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/z4fi1gqr)

The initial XY/yaw change produced the same 29/48 completions on the four high-error training clips and 36/48 on the four low-error controls. A second trial used `--intervention pelvis` in a separate output directory. It kept the original initialization and increased the final IK pelvis rotation cost from 5 to 50. All eight clips passed the geometric checks. Median pelvic rotation error on the four high-error clips improved by 28.4°, but the frozen teacher completed 0/48 trials on the corrected references. On the four controls it completed 17/48. The 612-case benchmark still uses the original references. [Initialization trial](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/jytpq4zk) · [Final IK objective trial](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/pgaj13fg)

With the same corrected high-error references, the established SONIC completed 18/48 and the student distilled from the 24k teacher completed 3/48. Their respective counts on the four control clips were 39/48 and 33/48. A four-second search for leg target corrections in the physical simulator increased tracking time in one fitted 40 ms condition from 1.02 to 2.58 seconds. It produced zero additional four-second completions. The output of `python -m pm01.walk_action_probe --help` describes the training-only search. [Matched controllers](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/bbjc83jh) · [Four-second action search](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/7w3dgi6b)

To test whether the direct teacher can learn from references that its own distilled SONIC already tracks, retain the original motions and add each corrected training target as a separate variant. A full SDK rollout from a reference start under at least one of six drive and delay conditions qualifies a target. The source recording keeps its sampling mass. The eight-clip pilot yielded four qualifying targets. This option uses the distilled student from the raw-data recipe. The established controller is only a separate benchmark.

```bash
python -m pm01.walk_seed_trial --work "$WORK" --checkpoint "$EXT_24K/last.pt" \
  --source-audit "$DIAG/pelvis.json" --training-sdk "$WALK_SCORES" \
  --intervention pelvis --out "$DIAG/pelvis-pilot"
python -m pm01.replay_walk_targets --work "$WORK" --trial "$DIAG/pelvis-pilot/sdk.json" \
  --student "$STUDENT" --out "$WITNESSED_WALKS"
python -m pm01.extend_teacher --work "$WORK" --from-continuation "$EXT_24K" \
  --walk-windows "$WITNESSED_WALKS" --out "$WITNESSED_TEACHER" --updates 30000 --keep-every 3000
```

## Control the simulated PM01

The student distilled from the 24k teacher was evaluated with the same input-encoder training budget, validation clips, three command delays and two drive settings as the first full-corpus student. These counts are completed SDK trials. Two of the 64 validation clips lack paired SMPL recordings. [Input-mode comparison](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/sqzhjxk1)

| Input | First student | Student from 24k teacher |
| --- | ---: | ---: |
| Robot reference | 203/384 | 280/384 |
| Aligned SMPL with recorded pose lookahead | 207/372 | 266/372 |
| Aligned VR with reference legs | 193/384 | 272/384 |
| Three tracked poses and causal history | 45/384 | 58/384 |
| Calibrated three-point VR with planner leg targets | 53/384 | 47/384 |

With a 0.65 m/s simulated headset command, the 24k teacher's student stayed upright for six seconds in all six resting-hand and hand-lift trials. During the gesture it traveled forward at 0.59–0.62 m/s. A 20 cm left-hand lift produced 20.29–20.35 cm of displacement, with at most 0.59 mm of displacement of the right hand relative to the paired rest trial. This operational test uses a robot-reference locomotion planner and calibrated five-joint arm IK. [Paired walking and hand response](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/gr36hs77)

To identify which VR inputs limit motion imitation, evaluate the same controller on four combinations of upper-body and leg inputs. The two upper-body choices are calibrated headset and hand poses with estimated root orientation, or recorded upper-body poses with recorded root orientation. Both are crossed with planner leg targets and recorded leg targets. The mixed-input conditions require motion capture during evaluation. Use the VR adapter fitted to the checkpoint passed as `--policy`. Repeat with `--offset 8` and a separate output to measure the next eight clips.

```bash
python -m pm01.mode_panel --vr-component-probe --work "$WORK" --policy "$STUDENT_OUT/last.pt" \
  --vr-adapter "$ADAPTERS/vr.pt" --library "$WORK/data/validation.pkl" \
  --bones "$BONES" --planner "$PLANNER" --seed 41 --count 8 --offset 0 --output vr-components-0.json
```

Across the first and next eight clips, three-point VR with planner legs finished 0/48 and 0/48 trials. Supplying recorded legs while retaining the three-point upper-body estimate raised this to 12/48 and 14/48. Supplying the recorded upper body and root while retaining planner legs gave 0/48 and 3/48. With both inputs recorded, the same controller finished 27/48 and 30/48. [First eight clips](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/51j466xl) · [Next eight clips](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/2ueiu1t2)

To test how much leg motion can be recovered from the trackers, fit leg angle and angular velocity targets to the preceding 0.54 s of measured poses. The following CPU diagnostic uses only training subjects for the fit and keeps the SONIC controller and VR adapter fixed.

```bash
python -m pm01.tracker_leg_fit --work "$WORK" --library "$WORK/data/train.pkl" \
  --bones "$BONES" --output "$ADAPTERS/legs.npz"
python -m pm01.mode_panel --work "$WORK" --library "$WORK/data/validation.pkl" \
  --policy "$STUDENT_OUT/last.pt" --vr-adapter "$ADAPTERS/vr.pt" --bones "$BONES" \
  --vr-leg-fit "$ADAPTERS/legs.npz" --count 64 --seed 41 --output fitted-legs.json
```

The fit used 16,384 frames from 256 training clips and 126 people. All 27 validation subjects were held out. The fitted legs finished 52/384 trials with 2.92 s mean tracking time, compared with 47/384 and 2.82 s for planner legs, and 58/384 and 3.40 s for the direct three-tracker encoder. The fit finished 0/48 in each of the two prespecified eight-clip groups and remains an evaluation option. [Fit](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/vd8lyprv) · [First 32 clips](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/m32s3kmz) · [Next 32 clips](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/i6xuv8rz)

On those groups, the 24k teacher’s student with raw single-pose SMPL and immediate extrapolation finished 12/48 and 18/42 trials. Buffering nine additional measurements gave 26/48 and 28/42, matching the completion counts obtained with the original recorded joint positions. One clip in the second group lacks paired SMPL. To repeat the comparison, run `pm01.mode_panel --smpl-stream-only --smpl-methods predict buffered` with the SMPL adapter and data paths. [Buffered SMPL, first group](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/6yjzvp0j) · [Second group](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/u3su0s0b)

To compare a SONIC student with its direct teacher on a planner command, pass the same planner, starting CSV, seed and command to `pm01.sim` for both. Use `--direct-teacher --policy "$EXT_24K/last.pt"` for the teacher. At 0.8 m/s the teacher also completed 6/6 trials. At 2.2 m/s it completed 0/6 and reached a tracking limit after 3.20–3.80 s. The teacher exceeded its base-position limit in four of the fast trials and its foot-position limit in two. The student exceeded its foot-position limit in all six. [Direct teacher planner trials](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/fkgulkid)

Set `WORK` to your own completed run. Select the eager checkpoint for the simulator tools. If you used an external SDK cache, set `PM01_SDK` to the same directory.

```bash
WORK=/scratch/pm01-smoke
POLICY="$WORK/$(jq -r .selected "$WORK/evaluation/complete.json")/last.pt"
```

| Input | How to use it |
| --- | --- |
| Robot reference | Run `python -m pm01.sim --work "$WORK" --policy "$POLICY" --mode robot --key MOTION --output robot.json` with a validation key in `data/manifest.json`. |
| SMPL-24 | Use the same command with `--mode smpl --smpl data/smpl_filtered/MOTION.pkl --adapter "$WORK/modes/smpl.pt"`. Raw pose sequences are supported as an NPZ with `pose_aa` of shape `(T,72)` in radians via `--packet`. The validation motion supplies the reset state and tracking score. Live mode starts from official standing. |
| Headset and controllers | Pipe standing-space poses into `pm01.live`, as shown below. The first frame calibrates the left hand, right hand and headset. The default live path holds a neutral leg target. Add `--legs planner` to estimate speed and heading from headset motion and generate leg targets. The learned three-tracker mode takes a 0.54 s causal history of headset and hand poses and predicts a SONIC token directly. Validation reports both headset-only variants and the paired case with known lower-body motion. |
| Motion planner | `python -m pm01.drive --work "$WORK" --policy "$POLICY" --input keyboard --output drive.json`. W/S change speed, A/D change heading, Space commands a stop and Q exits. Use `--input gamepad` with pygame and a local gamepad, or `--input script --commands commands.json` with rows `[time_s, speed_m_s, heading_rad]` for headless replay. The released planner predicts G1 poses, constrained IK maps them to PM01, and the decoder actuates the simulated robot. |

For local three-point teleoperation, smoke-test with a virtual tracker. On a computer with SteamVR and the Python `openvr` binding, replace `virtual` with `steamvr` to read local tracked devices.

```bash
python -m pm01.vr_input --input virtual --seconds 10 | \
  python -m pm01.live --work "$WORK" --policy "$POLICY" --mode headset \
    --adapter "$WORK/modes/headset.pt" --realtime > simulation.jsonl
```

For the public VR encoder with planner legs, use `--mode vr --legs planner --adapter "$WORK/modes/vr.pt"`. With `--mode headset --legs planner`, horizontal headset travel commands the locomotion planner. During travel the three-point encoder adds the measured gesture to the planned arm swing. The robot-reference controller drives the lower body and waist. Add `--realtime` to pace the simulation and compute future horizons on a background worker. The keyboard and gamepad paths use the buffered planner in the viewer. The learned headset encoder accepts a `--tracker-scale` multiplier for tracking-space dimensions.

A custom tracker can send one JSON object per 20 ms simulation step with sequential `frame`, `openxr_position` (3×3 metres), and `openxr_xyzw` (3×4 unit quaternions). The order is left hand, right hand, head in standing space with Y up and forward along −Z. Live SMPL accepts `pose_aa` (72 values per frame, or 10×72 for lookahead) via `--mode smpl`. Use `--viewer` on a graphical workstation for live MuJoCo display. Each output frame reports the simulated joints, root position, processing time and fall status. Wall-clock throughput depends on the host. The virtual input and scripted planner paths can be exercised without peripherals.

## Sustained running

To evaluate fast commands, run the following on two different G1 source recordings. It generates separate training and validation trajectories, checks reference geometry and sustained velocity, trains the decoder output in SDK dynamics, and evaluates the parent and candidate with both damping settings at three command delays.

```bash
python -m pm01.running --work "$WORK" --policy "$POLICY" --retain --updates 256 \
  --train-context /datasets/bones/g1/csv/TRAIN.csv \
  --validation-context /datasets/bones/g1/csv/VALIDATION.csv --out "$WORK/run-speed"
```

`bank.json` reports reference speed. `outcome.json` reports measured robot speed along the commanded heading and the first physical tracking failure. The candidate must complete 10 seconds with median forward speed of at least 2.0 m/s and tenth-percentile speed of at least 1.7 m/s during seconds 3–9 on two unseen trajectories under all six conditions. Use `python -m pm01.speed_teacher --work "$WORK" --bank "$WORK/run-speed" --policy "$POLICY" --out "$WORK/speed-teacher"` to evaluate a separate simulation teacher. It uses leg Jacobians to correct ankle placement, fits the correction to training trajectories, and tests it on held-out runs. A successful specialist also needs a walking regression check before its actions can be distilled back into the general controller.

## Simulation results on the trained research controller

Two disjoint groups of eight validation clips were scored for 10 seconds each in the serial SDK with two drive settings and three command delays. The PM01 control decoder stayed fixed. The SMPL and paired VR encoders trained on 1,536 training clips each. The causal headset encoder trained on 768. The clips in these tables are validation data.

| Input to the controller | First 8 clips completed | Next 8 clips completed |
| --- | ---: | ---: |
| PM01 robot reference | 30/48 | 32/48 |
| Released SMPL encoder | 6/48 | 12/42 |
| PM01-aligned SMPL encoder | 33/48 | 30/42 |
| Released teleop encoder, virtual trackers and known leg motion | 2/48 | 12/48 |
| PM01-aligned teleop encoder, same inputs | 20/48 | 30/48 |
| Learned headset input, only three tracked poses and past history | 8/48 | 11/48 |

One of the second group's clips has no published SMPL pair. Both groups use virtual trackers generated from the held-out movements. Scores for the learned headset input use only head and hand measurements at runtime. [Paired validation](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/ga9xuigs) · [Three-point validation](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/t8mfzkna) · [Next eight clips](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/vxvoaugl)

With a virtual headset moving forward at 0.65 m/s and one hand gesturing, the buffered planner and three-point arm controller completed 500 physics-control ticks in 9.99 seconds after startup. Mean robot forward speed during seconds 2–9 was 0.56 m/s. Individual ticks exceeded the 20 ms budget in 28/500 cases. Scripted speed/heading control through the same buffered planner completed a 0.8 m/s forward command with mean measured speed of 0.81 m/s in the commanded direction. Both simulations ended upright. Physical peripherals and real-robot control have not been evaluated.

The running experiment retained 25/32 generated training trajectories. On three held-out trajectories, the leg-Jacobian teacher increased mean tracking time from 5.70 to 6.44 seconds across the 18 delay/damping cases. It finished one trajectory in one condition, with measured median forward speed of 1.46 m/s. All 18 conditions missed the sustained 2.0 m/s criterion. The general controller remains the walking baseline. [Running PPO](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/6cs9t5ck) · [Foot-placement teacher](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/9a3pve22)

### Single-frame SMPL, three-tracker actions and speed teachers

Live SMPL accepts a single pose at 50 Hz. For each joint it estimates angular motion from the last two measured poses and decays that velocity over the ten-sample horizon. Pass `--smpl-preview hold` to repeat the current pose. For motion playback where 180 ms of input lag is acceptable, `pm01.live --mode smpl --smpl-preview buffered` waits for nine more measured frames before stepping each pose. Give it one `pose_aa` and optionally six `wrist` values per frame. Output identifies both the simulated `frame` and the `latest_input_frame` used. At end of input the last pose fills the trailing horizons. The 180 ms measures the input buffer alone. An explicitly supplied ten-pose horizon goes straight to the default SMPL path. With the same PM01 adapter, motions, initial states and physics, the results were:

| SMPL input | First eight clips | Next eight clips |
| --- | ---: | ---: |
| Repeat the current pose | 9/48 | 23/42 |
| Predict from the last two measured poses | 24/48 | 29/42 |
| Recorded future poses | 33/48 | 30/42 |

The second panel contained seven clips with a published SMPL pair. Each available clip has six conditions covering 0/20/40 ms and two drive damping settings. A clip may pass some of these conditions. Run `python -m pm01.mode_panel --smpl-stream-only --help` for the paired evaluation. [First panel](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/2gresj6y) · [Second panel](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/xrhitoo3)

The optional `python -m pm01.fit_tracker_actions` trial labels student- and teacher-visited SDK states with the robot-reference controller's actions on training subjects. The first action-only fine-tune used 17,336 labeled steps in 192 rollouts. It finished 10/96 validation cases, compared with 19/96 for the original causal three-tracker adapter. The simulator-ready bundle retains that original adapter. [Paired evaluation](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/r5vr3y6w)

EngineAI's native 100 Hz gait can supply a simulation teacher. The optional research commands `pm01.native_speed`, `pm01.learn_native_stride`, `pm01.gait_feedback` and `pm01.plan_native_gait` use the serial SDK plant, the official `rl_lab/policies/pm01_amp_walk.mnn` file and the MNN Python runtime (tested on 3.6.2). Set `--sdk` and `--gait` to the EngineAI SDK root, or provide separate roots for the serial model and walking policy assets. `--residual` accepts optional 12×45 weights in NumPy format. The recorded teacher experiments started with an existing residual trained on PM01. Omitting it starts with zero residual correction.

Predicting the state at the end of the pending 0/20/40 ms command queue and compensating drive damping via a bounded joint target correction reached the physical speed criterion in 9/12 validation cases (control 4/12) and 8/12 additional cases. The teacher stayed upright for all 24 ten-second episodes. The speed criterion requires median forward speed of 2.0 m/s and tenth percentile of 1.7 m/s over seconds 3–9. These numbers are for the native simulation teacher. [Drive feedback experiment](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/pquuqw8n)

### Rebuild the native speed teacher from public inputs

Install the MNN Python runtime in the simulator environment (tested with MNN 3.6.2). Add `--speed-teacher` to the full training command to train the native speed teacher and score it after the SONIC stages. The three residual-training stages start at zero and use the official walking policy. You can also run the speed experiment on its own:

```bash
python -m pm01.speed_pipeline --work /scratch/pm01-speed --sdk /opt/engineai-sdk \
  --workers 8
```

The SDK must provide the serial PM01 EDU model. If its walking MNN is absent, the command fetches the pinned public gait configuration. For an offline cache, pass `--native-gait /opt/engineai-native-sdk`. Rerun with the same work directory to use completed stages whose input and weight hashes match. The initial native weights are in `speed_teacher/prior/selected.npy` on a fresh run. If a previous bootstrap used different inputs, the new prior gets its own directory. The pipeline records both `bootstrap_dir` and the selected delayed `teacher_dir` in `speed_teacher/teacher_selection.json`. The twelve validation and twelve additional initial-state/delay/damping outcomes are in `speed_teacher/validation.json`. The robot must stay upright for ten seconds while satisfying both measured speed thresholds. The SONIC student has a separate evaluation on its own physical rollouts.

Rebuilding the native speed teacher from the public walking policy reproduced all three selected residual matrices byte for byte. On four fresh initial states crossed with 0/20/40 ms delay and two damping profiles, the fixed compensated teacher met the sustained speed criterion in 6/12 validation and 7/12 additional conditions. Both the selected weights and the entire condition table are available in W&B. [Rebuilt prior](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/bev6lt84) · [Fresh physical rollouts](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/k8fqsgmr)

Fitting the same 12×45 native policy residual under the delayed and compensated dynamics raised the sustained-running score from 5/12 for the parent to 12/12 on matched starts, then 12/12 on the additional starts. Each group covers two initial states, three delays and two damping settings. On the next 60 physically simulated trajectories, copying SDK positions directly into the training model failed the mesh-floor and soft-joint-limit checks. Converting joint angles by name, applying the training soft limits, and lifting the root by at most 27.2 mm yielded 48 training and 12 validation references that passed the existing checks at 50 Hz. [Delayed teacher](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/odqeusbj) · [Trajectory conversion](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/vfo19114)

A separate invocation of `pm01.speed_pipeline` in an empty work directory reproduced the selected initial and delayed-teacher weight files byte for byte from the public SDK walking policy. It used two CPU workers, scored all 24 conditions, and passed all 24. [Single-command teacher reproduction](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/zty55j77)

The optional speed pipeline now fits the delayed residual and checks twelve validation plus twelve additional simulated conditions. When the teacher passes, a prepared work directory with an exported SONIC policy can continue into reference generation, decoder training and student-only physics evaluation. A stand-alone invocation can pass `--student-work /scratch/trained-pm01 --policy /scratch/trained-pm01/finetune/last.pt`. The integrated `--speed-teacher` command uses the controller selected during its own run. Inspect `speed_teacher/teacher_selection.json` for the selected directories, training-data checks and evaluation status.

On 12 held-out native running references at three delays and two damping settings, the general SONIC controller passed 12/72 conditions. After 2,048 PPO updates on 48 native running references, the student passed 11/72. Both models completed 18/18 standing-start and 42/48 reference-start retention trials. The general controller remains selected. [Running comparison](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/7hvv1hfb) · [Walking retention](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/ebvlvmrk)

Many running trials lost foot tracking during the final five control ticks of the recording. `python -m pm01.run_preview_probe --help` compares stopping the preview at the final recorded pose with supplying another 0.9 s of physically generated reference. Both runs score the same 501 ticks, preserve the original positions and endpoint derivatives, and apply the same termination thresholds. On two training references, the general controller completed 2/12 cases with the clamped preview and 12/12 with the continuing preview. The combined speed and completion score was 1/12 and 8/12, respectively. Forward speed during seconds 3–9 was identical within each pair. The experiment measures continuous motion tracking. A commanded stop requires its own braking trajectory and test. [Paired training-reference diagnostic](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/pljh3129)

On all twelve validation references, `--split validation` reproduced the original clamped controller's 72 outcomes, including failure time and measured speeds. With the continuing preview it completed 71/72 trials and met the combined speed and completion criterion in 45/72. By delay, the speed scores were 1/24 at 0 ms, 22/24 at 20 ms and 22/24 at 40 ms. Measured speed during seconds 3–9 stayed identical in each pair. The continuing reference prevented late tracking failures, while zero-delay speed remains a separate limitation. The twelve references come from two validation initial states. [Complete paired validation](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/61equ54c)

At zero transport delay, the native teacher also passed 4/4 training conditions when its joint targets were converted to the SONIC drive gains and held for 20 ms. On two starts crossed with both damping settings, the resulting median speed ranged from 2.15 to 2.18 m/s with zero clipped action targets. The teacher still observes the robot at 100 Hz. `python -m pm01.native_action_fit --help` trains the SONIC decoder's twelve leg-output rows on these 50 Hz actions and evaluates the resulting SONIC policy on held-out running and walking trials. [Action-rate comparison](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/pecb9cje)

With 6,840 teacher-labeled frames, the leg-output fit raised the original finite-reference running score from 12/72 to 17/72. Standing-start completions held at 18/18 and reference-start completions fell from 42/48 to 41/48. The general SONIC controller remains selected. [Running](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/w94lwevj) · [Retention](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/5f0vu11f)

With a continuing running reference the fitted decoder met the speed and completion criterion in 51/72 trials (general controller 45/72). At 0 ms, speed passes rose from 1/24 to 7/24 while completions fell from 23/24 to 10/24. The twelve recordings use two held-out initial states. [Matched continuing-reference evaluation](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/jecj497s)

The native walking teacher updates internally at 100 Hz. Holding its converted SONIC targets at 50 Hz changes the simulated trajectory. Use `python -m pm01.native_action_fit --matched-reference` with the usual inputs to build the future reference from that same held-action rollout. Add `--prepare-only` to inspect training-only joint and root discrepancies, geometry, speed and saturation in `held_references.json` before fitting. Training replays each accepted initial state and checks the pose trace hash against its action labels. Both versions evaluate on the original held-out references and walking panel.

To measure the effect of this change on the teacher, run `python -m pm01.held_reference_tracking --help`. The diagnostic scores the same post-action foot positions against each reference. With the original reference, all 15 training trajectories exceeded the 20 cm foot-error limit. With the reference from the held-action trajectory, all 15 stayed inside it. The median of the maximum foot errors fell from 55.1 to 11.2 cm. [Teacher traces and comparison](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/7f2f929j)

The table counts physical SONIC trials that ran for the full recording and met the measured forward-speed criterion. Each running column uses the same 12 validation references from two held-out initial states crossed with six simulator settings. The finite reference holds the last pose at the end of the preview. The continuing reference supplies another 0.9 seconds of running while scoring the same interval.

| SONIC weights | Finite running | Continuing running | Standing starts | Walking reference starts | Other reference starts |
| --- | ---: | ---: | ---: | ---: | ---: |
| General controller | 12/72 | 45/72 | 18/18 | 18/18 | 24/30 |
| Running PPO candidate | 11/72 | 45/72 | 18/18 | 18/18 | 24/30 |
| Leg outputs fitted to original references | 17/72 | 51/72 | 18/18 | 17/18 | 24/30 |
| Leg outputs fitted to matched references | 21/72 | 53/72 | 13/18 | 12/18 | 22/30 |

At zero command delay the matched fit increased continuing-reference speed passes from 1/24 to 11/24 against the general controller, while the number that finished fell from 23/24 to 12/24. At 20 ms the speed score fell from 22/24 to 20/24. The general controller remains selected for whole-body use. [Continuing and finite running](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/h6zb342x) · [Standing, walking and daily motions](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/t4yta5xe)

### Run, brake and hold in the EDU simulator

The speed pipeline measures a commanded stop after evaluating the running student. It uses the parent controller if the student misses its running or retention criterion. Each invocation measures the current SDK and records the controller hash and results in `speed_teacher/teacher_selection.json`. To repeat the measurement separately, set `TEACHER` to the selected delayed native teacher directory and `POLICY` to the SONIC checkpoint.

```bash
python -m pm01.run_stop --work "$WORK" --sdk "$SDK" --gait "$NATIVE_GAIT" \
  --teacher "$TEACHER" --policy "$POLICY" --split validation --out "$WORK/run-stop.json"
```

The native teacher generates a forward run and ramps the command to zero during seconds 9–11. A separate SONIC rollout tracks the resulting reference for 14 seconds. The running criterion uses forward speed during seconds 3–9. During seconds 12–14, the hold requires mean horizontal speed at most 0.15 m/s and excursion from the starting position at most 0.20 m. The trial also records incomplete or rejected references. The following are results for the general controller on two validation starts under both damping settings.

| Command delay | Completed 14 s | Met running speed | Held stop | Met both |
| --- | ---: | ---: | ---: | ---: |
| 0 ms | 4/4 | 0/4 | 4/4 | 0/4 |
| 20 ms | 4/4 | 4/4 | 4/4 | 4/4 |
| 40 ms | 4/4 | 4/4 | 0/4 | 0/4 |

The native teacher itself met both criteria on one of the two validation starts at 20 ms with SDK damping. A separate reference generator (`--hold position`) fed horizontal displacement after braking back into its velocity command. The SONIC combined score rose from 6/12 to 7/12 on the training starts and fell from 4/12 to 2/12 on validation. The default uses the zero-speed command. [Default stop](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/ce3pekyr) · [Position feedback](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/lwsq39bx)

On eight additional validation starts (`--split validation-extra`), six planned SONIC trials had no complete reference because the teacher fell on one start. Of 48 planned conditions, SONIC completed 39, held the stop in six, and met both running and stopping thresholds in one. At 20 ms it reached running speed on 13 of the 14 executed trials and held the stop twice. The native teacher itself met both thresholds on one of eight starts. [All eight starts](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/bb860hvh)

As a training diagnostic, `--hold supported` latches the last loaded joint targets when both feet touch down and horizontal root speed drops below 0.20 m/s. In the native simulator the default met the combined criterion on 4/8 training starts and this static joint hold on 0/8. The latched targets lost balance after double support. [Native braking diagnostic](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/8qbmdmyq)

To find braking examples in the prepared motion corpus and measure the current controller on them, run the following SDK diagnostic. It searches the training split for run, jog, sprint and braking names, measures speed along each recording's direction of travel for two seconds, then looks for a two-second quiet stance within three seconds. The output identifies the subject, source clip hash, time windows, reference speeds and physical outcomes at each delay and damping setting. These include sideways and backward travel.

```bash
python -m pm01.recorded_braking --work "$WORK" --data "$WORK/data" \
  --policy "$POLICY" --out "$WORK/recorded-braking.json"
```

The training split contained 14 qualifying recordings from seven people among 627 named motion clips. Two also met the speed thresholds along the robot’s instantaneous body-forward axis. All 14 converted references preserved the travel and stopping criteria. In the 84 physical rollouts the general controller completed 54, passed the stationary hold in 47 and reached the recorded travel-speed criterion in zero. [Recorded braking trials and directions](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/upul6x0b)

The distilled controller from the shortened full-corpus run ended early on all 84 recorded trials. None reached the end of its two-second speed window. On the separate commanded-stop panel, seven of the eight validation starts provided a full reference. The distilled controller ended all 42 trials within 2.68 seconds, before braking began at second 9. Under the same conditions the established controller met the speed criterion 28 times, held the stop six times and achieved both once. The results JSON records a missing speed or hold window as `null`. Use `--direct-teacher --policy "$WORK/teacher/last.pt"` with `pm01.recorded_braking` to score the teacher on the same training windows. [Recorded trials](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/gpu6xjk3) · [Commanded stops](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/hjwdo26f)

The 4,000-update direct teacher also ended all 84 recorded trials before a speed window could be measured. Median tracking time was 1.78 s for the teacher, 1.54 s after distillation and 6.55 s for the established controller. These training trials locate an early tracking failure already present in the teacher. [Direct teacher on the same 14 recordings](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/2k5o12qm)

Fitting the three-tracker encoder on all 5,897 paired BONES training clips (566,112 frames) raised mean validation tracking time from 3.85 to 4.00 seconds. The parent completed 19/96 cases and the candidate completed 18/96. The simulator bundle retains the parent adapter. [Three-tracker comparison](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/zfl272ru)

### Calibrated hand position during VR locomotion

Pass `--mode headset --legs planner --hands position` to `pm01.live` to track hand displacements measured relative to the headset while the locomotion planner handles travel. The first frame calibrates both hands to their current simulated positions. Each five-joint arm uses a position Jacobian, joint limits, bounded target changes and feedback from its simulated pose. The learned tracker supplies an elbow posture. Use `--hands learned` for the original learned arm control.

With the same virtual headset traveling at 0.65 m/s, raising only the left controller by 20 cm produced 20.1, 20.2 and 20.3 cm of robot hand displacement at 0, 20 and 40 ms. The paired resting-hand and lifting trials all ended upright. Displacement of the other hand stayed below 0.8 mm relative to its control trial. The learned arm control produced about 3.5 cm on this gesture. Each comparison measures seconds 4–5 of a six-second simulated trial in the robot root frame. [Calibrated hand control](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/v39a27g9) · [Learned arm control](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/ei9gyr3c)

```bash
python -m pm01.gesture_probe --work "$WORK" --policy "$POLICY" \
  --adapter "$WORK/modes/headset.pt" --hands position --output hand-response.json
```

On a separate forward-reaching command of 12 cm at 20 ms delay, the same controller produced 9.82 cm of forward left-hand displacement. The right-hand difference was 2.1 mm, and both six-second trials stayed upright. [Forward reach](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/ld2n0loi)

The `--features all` recipe records walking speed and hand displacement from the same six SDK trials in `modes/walking_hand.json`. With the calibrated controller above and a 0.65 m/s forward command, measured forward speeds during seconds 2–6 were 0.58, 0.61 and 0.64 m/s with the left hand raised, at 0, 20 and 40 ms respectively. With hands at rest, the corresponding speeds were 0.70, 0.72 and 0.75 m/s. The report includes both world-frame velocity components and the speed during the 4–5 s hand-scoring interval. A trial that ends before a measurement window finishes has a null value for that window. [Walking and hand displacement in paired trials](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/6s0rs0cb)

### Replay PICO ankle-tracker recordings in the PM01 simulator

The upstream PICO full-body publisher records overlapping `pose_*.npz` windows with
`--record_dir`. Record at its default `--target_fps 50`. From one continuous POSE
session, replay the measured pelvis-relative SMPL joints (including both ankles)
and world root orientation with the aligned PM01 SMPL adapter:

```bash
python -m pm01.pico_recording /path/to/pico/session | \
  python -m pm01.live --work "$WORK" --policy "$WORK/controller/last.pt" \
    --mode smpl --adapter "$WORK/modes/smpl.pt" --smpl-preview buffered --realtime --viewer
```

The measured ten-frame window adds 180 ms of input buffering. The adapter uses
the same zero wrist-angle features as its training set. Overlapping samples are
checked and consumed once. Use separate directories for sessions that restart
the publisher frame index. A physical tracker recording is needed to measure
headset-to-motion latency and tracking accuracy.

### Diagnosing running turns and three-tracker tracking errors

Use the daily controller with its matching run reference, course calibration and buffered tracker. The turn probe compares straight running with a smooth change to +30° or −30° from seconds 5 to 8 of the run. Each command uses the same perturbed standing pose, both drive settings and all three external delays. It scores the **measured ground velocity** before and after the turn. The tracker probe runs each specified validation clip at SDK damping and 20 ms delay. It selectively substitutes recorded leg angles and velocities, recorded root orientation and trajectory, or both into the estimator output. The recorded channels are available only in offline diagnosis.

```bash
python -m pm01.run_turn_probe --policy "$WORK/controller/last.pt" \
  --reference "$WORK/references/run-2p2.npz" --calibration "$WORK/references/run-course.json" \
  --seed 811001 --output "$OUT/running.json"
python -m pm01.tracker_reference_probe --policy "$WORK/controller/last.pt" \
  --tracker "$WORK/modes/headset-reference.pt" --library "$FULL/data/validation.pkl" \
  --bones "$BONES" --clips reaching_down_R_001__A407 injured_torso_stoop_down_R_004__A217 \
  crawl_ff_stop_270_R_003__A217 walk_180_R_001__A335 --output "$OUT/tracker.json"
```

Set `PM01_WORK` to the same directory as `WORK`, `FULL` to the prepared full-corpus run, `BONES` to the original motion data root containing `g1/csv`, and `OUT` to a separate results directory.

For a planned running turn in the regular SDK simulator, use two consecutive commands.
The fourth value is the body facing in radians. Keep it aligned with the commanded course.
This example goes straight for five seconds, turns left by 30° over three seconds, then holds
that heading for four seconds. Both segments use the packed 2.2 m/s gait.

```bash
python -m pm01.sim --work "$WORK" --mode planner --policy "$WORK/controller/last.pt" \
  --run-reference "$WORK/references/run-2p2.npz" --repeat-stride --official-run-start \
  --course-calibration "$WORK/references/run-course.json" \
  --command 5 2.2 0 0 --command 7 2.2 0.5235987756 0.5235987756 --output "$OUT/turn-left.json"
```

To measure the experimental change from 2.2 to 1.4 m/s with the same gait, run the
diagnostic `pm01.run_turn_probe` with `--slowdown` and a separate output file.

In the SDK, two perturbed standing starts × two drive settings × three external delays
gave 12/12 passing runs for each of straight, +30° and −30°. At steady speed after the
turn the measured directions were +26.1° to +27.8° and −32.2° to −28.9°.
At an external delay of zero the packed run uses its established 20 ms internal buffer.
In the separate slowdown test, fitting a single direction correction on the first start
and applying it on two new starts gave 12/12 trials within the speed and direction bounds,
compared with 2/12 without correction. To reproduce this diagnostic, supply the first
uncorrected slowdown JSON to `--slowdown-calibration` with `--slowdown` and a different seed.

On the matched 16-clip reference-start panel, the exact robot reference completed 91/96
and the three-point estimate completed 42/96. In a diagnostic on four clips with SDK damping
and 20 ms delay, supplying just recorded leg angles and velocities raised reaching down
and stooping from 1.84 and 2.04 seconds to 10 seconds each. Crawling went from 1.12 to
3.16 seconds with recorded legs and reached 10 seconds with recorded legs and root.
The 180° walking control completed in all variants. [Rollouts and per-clip results](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/pm01-tracking-turns-20261203)

### Change walking direction while the simulation runs

The walking command stream accepts one JSON object per 20 ms. Every packet carries its consecutive
`frame` number. Set `gait` to `stand`, `forward`, `backward`, `left` or `right` on a command change.
Set `facing_deg` independently in world coordinates. Left and right refer to the robot's commanded
heading. The controller starts from the official standing pose and keeps the same simulated body,
observation history and SONIC weights across changes.

Build the walking strides from the prepared broad training library. The builder checks the split
manifest by key. The right stride mirrors the left using the official EDU joint axes.
The simulator checks blended poses for self-contact and corrects sole height during transitions.
The output records command acceptance, completion, axial and lateral velocity, heading error and
time spent applying each command.

```bash
python -m pm01.directional_commands build --library "$FULL/data/train.pkl" --output "$WORK/walking.npz"
python - <<'PY' > /tmp/pm01-walk.jsonl
import json
changes = {0: "stand", 100: "forward", 350: "left", 600: "backward", 850: "right", 1100: "stand"}
for frame in range(1300):
    packet = {"frame": frame}
    if frame in changes:
        packet.update(gait=changes[frame], facing_deg=0)
    print(json.dumps(packet))
PY
python -m pm01.directional_commands drive --bank "$WORK/walking.npz" --policy "$WORK/controller/last.pt" \
  --input /tmp/pm01-walk.jsonl --frames 1300 --delay-ms 20 --out "$WORK/walk-report.json"
```

### Shorter preview for tracker and PICO recordings

For the SMPL mode of `pm01.live`, combine `--smpl-preview buffered --smpl-lookahead 3 --smpl-forecast`
to wait for 60 ms of recorded motion. The first four frames of the ten-frame window are measured.
The rest use damped angular or joint motion estimated from the last two measurements. After the
stream ends the remaining windows hold the last received sample. On two held-person SDK panels
this completed 49/72 and 26/48 simulated PICO recording trials. Holding with the same 60 ms buffer
completed 42/72 and 19/48. Only eight of the nine second-panel recordings had matching SMPL data.

Three- and five-tracker estimators load through `--tracker-reference`; the checkpoint defines its
lookahead. To train the 60 ms forecaster, use `pm01.low_latency_trackers prepare` with
`--preview 3` and `--preview 9` on the same training pairs, then run `pm01.forecast_trackers`
with the short and full caches and the two released PM01 tracker adapters. The forecaster copies
observed samples and predicts unavailable sensor channels. Both tracker counts use the same
robot control policy. Report full-body tracking, the response to dropped ankles and performance
on different people separately.

The single-controller walking test completed 18/18 simulated routes across three command sequences,
two damping settings and 0/20/40 ms delays. It also passed 12/12 conditions with two new command
sequences and perturbed starts. Each completed route passed the signed speed, cross-direction
drift and body-facing checks through every change and the final stop.
[Walking, SMPL and tracker evaluation](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/pm01-directional-trackers-20261203)

To refine the sensor model against retargeted PM01 limb positions, use
`python -m pm01.tracker_endpoint_fit --pairs "$PAIRS" --cache "$SHORT_CACHE" --parent "$FORECAST" --output "$OUT" --device cuda`.
The controller and short-buffer sensor forecast stay frozen. The 60 ms three-point adapter
completed 24/72 and 21/54 held-person conditions. The 180 ms parent completed 24/72 and 18/54.
The five-point adapter completed 42/72 and 32/54 against 42/72 and 36/54 with the longer buffer.
Each training run includes the selected `step-4000.pt` in its files.
[Three-point adapter](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/61slyzvs) · [Five-point adapter](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/wlev1rth)

### Jump commands and standing up from the floor in simulation

The jump benchmark starts the simulated EDU from standing and perturbs its initial pose. It
requires three consecutive airborne 50 Hz ticks, at least 3.5 cm of clearance for both soles
at the apex, a feet-only landing, and
upright standing over the final second. Reference tracking must also reach the end of the clip.
Three command delays (0, 20 and 40 ms) and both damping settings use the same criteria.

The commands below use a prepared PM01 work directory, a SONIC checkpoint, and the training
library with its adjacent split manifest. Each output directory must be new.

```bash
python -m pm01.hop_teacher --policy "$POLICY" --out "$OUT/direct"
python -m pm01.hop_teacher --policy "$POLICY" --prior "$OUT/direct/selection.json" --out "$OUT/touchdown"
python -m pm01.hop_sources --policy "$POLICY" --direct "$OUT/direct/selection.json" \
  --touchdown "$OUT/touchdown/selection.json" --out "$OUT/sources"
python -m pm01.fit_hop_command --policy "$POLICY" --sources "$OUT/sources/sources.json" \
  --library "$TRAIN_LIBRARY" --fixed-source-delay 20 --expert-only --starts 24 --seed 640021 --output "$OUT/legs"
python -m pm01.hop_replay --policy "$OUT/legs/stage-1.pt" --sources "$OUT/legs/sources.json" \
  --out "$OUT/legs/sdk.json" --seeds 719352 419859 917032 5341
```

The fitted leg outputs reached a clean landing and final stand on 4/24 validation starts.
All four were at 20 ms. On the 612 earlier SDK conditions the same fit reduced completions from
439 to 256. The general controller stays at its previous checkpoint. A separate discrete jump
command keeps the standing SONIC actor and applies leg targets learned from successful
demonstrations. It reached the same physical and tracking criteria on 6/24 starts. To reproduce
it, use `pm01.hop_command fit` with the source registry and parent policy, followed by
`pm01.hop_command replay` with that command directory and the validation seeds.
[Physical jumps and floor poses](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/pm01-physical-contact-20261203) · [General motion retention](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/3kz6g7sp)

For the floor recovery teacher, `pm01.prepare_floor_teacher` takes a direct teacher checkpoint
and its training config, a prepared contact run, and the floor demonstration manifest. It keeps
sequences containing a low pose and a complete transition to standing. The training library
includes 19 recorded rises, three simulated successful rises from one training clip and 48
retention motions. Evaluate with `pm01.contact_skills --direct-teacher` on the original
validation references at each saved checkpoint. The SDK evaluation records the first physical
tracking failure and checks whether the robot actually stood up.

To evaluate starting from rest, use `python -m pm01.floor_start_probe --plan "$FLOOR_PLAN"
--policy "$POLICY" --seeds 0 913520 861103 --output "$OUT/resting-floor.json"`.
Add `--direct-teacher` for a direct-reference teacher checkpoint. The probe zeroes all
initial velocities. Seed zero preserves the recorded pose and positive seeds perturb the
root attitude and joint angles. A strict recovery requires a low initial pelvis, early
non-foot ground contact, a tracked rise, and a final half-second standing with only feet
on the floor. On seven training motions selected for witnessed rises, the direct teacher
passed 66/126 conditions and the general SONIC actor passed 21/126. Of 72 conditions
on four validation motions, 36 actually started low with non-foot support. Both policies
recorded zero strict recoveries there.
[Stationary starts and outcomes by clip](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/pm01-stationary-floor-starts-20261203)

### Rising from a supported floor pose and staying on the feet

`pm01.floor_start_probe` records which body touched the ground and the peak vertical
component of non-foot normal force during reset and the first six control ticks.
The audit reports how often that force reached 10% of body weight. A completed rise also
requires the pelvis to start below 0.45 m, completion of the reference and a final half
second upright with only feet on the ground.

To verify that the robot can keep standing, replay the same start with a two-second hold
of the final reference pose. The `handoff` controller uses the floor teacher through the
recording, then passes control to the general SONIC policy after a measured rise.
The simulator keeps its physical state, observation history and delayed motor commands.
The two other controllers run the entire trial with one set of weights.

```bash
python -m pm01.floor_stand_handoff --plan "$FLOOR_PLAN" --sonic "$SONIC" \
  --teacher "$FLOOR_TEACHER" --split validation --seeds 0 913520 861103 \
  --output "$OUT/standing_hold.json"
```

| Two-second upright, feet-only hold within 20 cm of the starting position of the hold | General SONIC | Floor teacher | Teacher then SONIC |
| --- | ---: | ---: | ---: |
| Seven selected training motions from one person | 21/126 | 59/126 | 66/126 |
| Four validation get-up motions | 0/72 | 0/72 | 0/72 |
| Six kneeling-to-standing validation motions from four other people | 11/72 | 8/72 | 8/72 |

On the kneeling panel, 70 of 72 runs started low with measurable non-foot support for
each controller. The 11 successful general SONIC runs came from two recordings and
started with load on the left knee. An arm- or torso-supported start is a separate
capability. The general SONIC policy also completed 69 rises from 252 load-bearing
BONES starts in the training-source scan. The audit gives all per-recording outcomes
and the results for the original reference starts. [SDK floor support and continuous standing](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/pm01-floor-support-handoff-430023)

The floor teacher preparation exports its floor-only SDK training panel with each
motion's checksum. Given that stage and the full training library, build and measure
the proposed starting phases before preparing a new teacher stage.

```bash
original="$FLOOR_STAGE/training-panel.json"
python -m pm01.floor_support_windows --library "$FULL_STAGE/data/train.pkl" \
  --manifest "$FULL_STAGE/data/manifest.json" --recorded-floor "$original" --output "$STUDY/references"
for stage in original window; do
  plan="$original"
  if [ "$stage" = window ]; then plan="$STUDY/references/motions.json"; fi
  python -m pm01.floor_start_probe --plan "$plan" --policy "$SONIC" \
    --seeds 0 271946 --output "$STUDY/$stage-sonic.json"
  python -m pm01.floor_start_probe --plan "$plan" --policy "$FLOOR_TEACHER" \
    --direct-teacher --seeds 0 271946 --output "$STUDY/$stage-teacher.json"
done
python -m pm01.prepare_floor_resets --source "$FLOOR_STAGE" --studies "$STUDY" --output "$REST_STAGE"
```

On eligible recordings, half of episode resets sample a measured floor
phase and set the initial base and joint velocities to zero. The callback records the
draws per phase and reads the resulting velocities from PhysX.

From the Isaac training environment, launch the prepared comparison with:

```bash
export PM01_WORK="$(realpath "$REST_STAGE")" PM01_STAGE=teacher
export PM01_STAGE_DIR="$PM01_WORK/teacher" PM01_TOTAL=3600
export PM01_SAVE_EVERY=600 PM01_KEEP_EVERY=600 PM01_WANDB=1
export PM01_PROJECT=GEAR_SONIC_PM01_EDU PM01_GROUP="$RUN_GROUP"
python -m pm01.ppo
```

Set `RUN_GROUP` to a unique name for this run. For each saved checkpoint, evaluate
the validation floor recordings with the same poses, delays and damping as the
original teacher. The training stage stores the measured reset counts and PhysX
velocity checks alongside each checkpoint in `floor-resets-<update>.json`.

To prepare a matched training comparison with left and right floor poses, run
`python -m pm01.mirror_floor_training --source-work "$FLOOR_TEACHER" --output "$MIRRORED_WORK"`.
This uses the original initial policy, critic, optimizer and schedule. Each accepted
reflection shares its source clip's sampling probability. The preparation checks the
official EDU joint axes, named body poses, collisions, floors and joint limits.
The reflected library for this comparison admitted 21 of 22 floor recordings
and retained the 48 ordinary motion recordings.

The reflected-data teacher completed 42/126 rises on the stationary training panel.
The original floor teacher completed 66/126 and general SONIC completed 21/126.
Of 72 validation starts, 36 began low with non-foot contact. All three policies
recovered from 0/36 of those starts. On a separate kneeling validation panel the
reflected teacher recovered in 3/72 trials, the original teacher in 8/72 and SONIC
in 11/72. [Mirrored teacher SDK audit](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/pm01-mirrored-floor-sdk-430856)

`pm01.floor_start_probe --reflect-left-knee` evaluates a separate inference experiment.
It reflects the reference, observation history and motor output of the same policy
when the early load on a low start is predominantly on the left knee. This reduced
SONIC recoveries from 69 to 57 across 516 BONES training conditions and from 16
to zero across 264 recorded floor conditions. Ordinary SONIC remains the default.
[Paired rollouts and policy reflection checks](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/pm01-knee-reflection-430856)

The optional `--sonic "$POLICY"` argument to `pm01.tracker_endpoint_fit` adds supervision from
the frozen SONIC robot-reference encoder. It compares continuous and quantized codes for the
true training pose and the short-buffer sensor prediction in the same robot frame. The saved
adapter loads through the existing tracker interface.

To fit feedback on body pitch, roll and their angular velocities during that discrete jump,
run `pm01.fit_hop_balance` with the same policy and sources and the fitted command directory.
Pass its `selection.json` as `--balance` to `pm01.hop_command replay`. On two sets of 24
perturbed starts the fixed command completed 9 and 9. Adding feedback completed 13 and 9.
At 40 ms it still missed every landing in the second set. These results concern the discrete
jump command in the SDK.

For ankle-inclusive SIM replay, add `--measure-ankles` to `pm01.tracker_support_panel`.
The panel records each ankle relative to the pelvis and its height in world coordinates on
every surviving frame. Run `pm01.ankle_tracking_report --long "$PARENT_JSON" --short "$SHORT_JSON" --output "$METRICS"`
on two panels with identical recording IDs, damping, delay and outage timing.
During 0.4-second outages, the 180 ms and 60 ms adapters had ankle position RMSE of
9.36 and 7.92 cm on the first held-person group, and 8.93 and 5.39 cm on the second.
With no outage the second group's completions fell from 36/54 to 32/54 with the shorter buffer.
[Ankle tracking and reacquisition](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/pm01-ankle-response-20261203)

An experimental `--hold-planted-ankle` option in both the tracker panel and `pm01.live`
keeps a stationary ankle at its last measured world pose for up to 0.4 seconds during an outage.
It requires four consecutive tracked positions with inter-frame speed at most 0.12 m/s. Normal tracking
resumes on the first valid sensor sample. The five-point SIM packet uses left hand, right hand,
head, left ankle and right ankle in that order and two boolean `ankle_valid` flags.
On the development panel with brief outages, 76/96 conditions completed with either setting.
Affected-ankle position RMSE was 6.62 cm with the standard missing-sensor input and 6.63 cm
with the stationary hold, so the standard input remains the default.
[Stationary ankle hold comparison](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/pm01-planted-ankle-20261203)

If both ankle trackers disconnect, add `--allow-ankle-disconnect` to `pm01.live` with
five-point weights. The stream can then carry just the left hand, right hand and head,
in that order, until ankle poses are available again. To send four poses, append the
remaining ankle and set `"ankle_valid": [true, false]` for the left ankle or
`[false, true]` for the right. Five slots with the same flags are also supported.
The simulator keeps its pose history across both
transitions. In a 150-frame SDK replay with 70 three-pose frames and 60 frames after
reconnection, the compact packets and explicit validity flags produced identical joint
angles and root positions throughout.

A second 150-frame SDK replay switched between five poses, the left ankle alone,
the right ankle alone, and loss of both ankles before reconnection. The compact
and five-slot inputs produced identical joint and base trajectories at 0, 20 and
40 ms of simulated delay. The robot stayed upright at each delay.
[Reconnection replay](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/pm01-asymmetric-ankle-reconnect-20261209)

Use `pm01.tracker_support_panel --alternating-ankle-reconnect` to measure that
outage sequence across motion recordings. On the seven-person validation group,
the five-point estimator completed 42/72 with uninterrupted signals and 37/72 with
outages. On the separate nine-person group the counts were 32/54 and 21/54.
Across frames both runs reached during the interruption, ankle RMS error rose from
6.51 to 7.14 cm in the first group and from 5.33 to 6.80 cm in the second.

One candidate estimated a single missing ankle from head and hand history while
preserving the measured ankle. Across 96 development conditions with the same
outage sequence, it completed 71 runs against 74 with the existing tracker.
Ankle RMS error increased from 5.60 to 6.20 cm across 5,719 matched frames with
one ankle missing. The existing tracker remains the default. To reproduce the
candidate, run `python -m pm01.ankle_completion --single-ankle-from "$FIT/tracker.pt"
--output "$OUT/single-ankle"` with the fitted ankle predictor and evaluate its
`tracker.pt` on the development panel.
[Paired SDK tracking results](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/pm01-single-ankle-physics-430856)

The five-point model with 60 ms preview completed 42/72 and 32/54 conditions with all
trackers on two groups of previously unseen people. With alternating 0.4-second
single-ankle outages these counts were 42/72 and 29/54. Losing both ankles for up to
two seconds from one quarter of the recording gave the following SDK results. Each
condition pairs a recording with a damping and command-delay setting.

| Estimator during bilateral loss | Development | First other-person group | Second other-person group |
| --- | ---: | ---: | ---: |
| Standard five-point input with validity flags | 54/96 | 25/72 | 10/54 |
| Matched head-and-hands estimator | 64/96 | 22/72 | 26/54 |
| Ankle poses inferred from head and hands | 61/96 | 23/72 | 16/54 |
| Inferred ankles tuned against fully tracked predictions | 57/96 | 20/72 | 21/54 |

Each alternative improved completion on the second group and lost completions on
the first. The standard estimator remains the default. To repeat the comparison, run
`pm01.tracker_support_panel` with `--both-ankles-dropout --measure-ankles` for each
estimator. Pass the paired results to `pm01.ankle_tracking_report` to compare errors
during the outage and the first 0.4 seconds after reconnection on jointly surviving
frames. The head-and-hands comparison uses `--three-point-fallback "$THREE_SHORT"`.
The other two estimators can be fitted from paired training recordings:

```bash
python -m pm01.ankle_completion --cache "$SHORT_CACHE" --pairs "$PAIRS" \
  --parent "$FIVE_SHORT" --output "$OUT/inferred"
python -m pm01.train_ankle_outages --cache "$SHORT_CACHE" --pairs "$PAIRS" \
  --fit "$OUT/inferred" --output "$OUT/tuned"
```

Use the chosen directory's `tracker.pt` with `--tracker` in the panel or
`--tracker-reference` in live SIM replay. The audit includes the weights, paired
conditions and time spent tracking during each outage.
[Bilateral ankle loss and reconnection in SDK simulation](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/pm01-bilateral-ankle-outages-430758)

In the separate support-and-swing training comparison, the extra loss reduced three-point
stance displacement RMSE from 2.39 to 1.38 cm and swing height RMSE from 6.10 to 4.50 cm
at 4,000 updates across 8,000 development poses. SDK completions fell from 47 to 42 of 96
for three trackers and from 77 to 71 for five. Both adapters stopped at development
evaluation before testing other people or ankle outages.
[Support-and-swing training comparison](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/pm01-support-velocity-sdk-430758)

To train the short-buffer estimators on action errors observed in simulation, run the
following commands after preparing the paired training library, both 60 ms endpoint
adapters and the short sensor cache. Use a fresh directory for each output.

```bash
python -m pm01.tracker_control_pairs --policy "$POLICY" --library "$TRAIN_LIBRARY" \
  --pairs "$PAIRS" --bones "$BONES_G1" --three "$THREE_SHORT" --five "$FIVE_SHORT" \
  --clips 128 --workers 2 --output "$OUT/physical_states"

python -m pm01.fit_short_tracker_actions --states "$OUT/physical_states" \
  --policy "$POLICY" --adapter "$FIVE_SHORT" --cache "$SHORT_CACHE" \
  --device cuda --steps 2000 --out "$OUT/five_action_fit"
```

For three trackers, use `$THREE_SHORT` and a separate output directory in the second command.
The simulator runs the short-buffer policy and records its body state and command history.
The exact training reference provides the target action on that same state. Only the
tracker-to-robot pose estimator is updated. The resulting checkpoint takes the usual tracker
stream at inference. Compare it with its parent on `pm01.tracker_support_panel`, including
new people, both damping settings, simulated command delays and five-point ankle outages.

### Switching between directional walking and fast running

The directional command stream accepts `"gait": "run"` when given the packaged running
reference and its matching calibration. Standing, forward and backward walking, sidesteps,
running, and stopping use one simulated body, one controller and continuous action history.
A running command first transfers support and plays the measured acceleration from rest.
The steady running stride repeats until a new packet arrives.

```bash
python -m pm01.directional_commands drive --policy "$PM01_WORK/controller/last.pt" \
  --bank "$PM01_WORK/references/walking.npz" \
  --run-reference "$PM01_WORK/references/run-2p2.npz" \
  --run-calibration "$PM01_WORK/references/run-course.json" \
  --input "$COMMANDS" --frames "$FRAMES" --damping sdk --delay-ms 20 --out "$RESULT"
```

Supply one JSON object per 50 Hz frame. For example, send
`{"frame": 100, "gait": "run", "facing_deg": 0}` after standing, then send
`{"frame": 101}` to retain that command. A later `"gait": "left"` requests a
body-relative sidestep. Set `FRAMES` to the number of packets in the file.

With the original running entry, all six development runs completed and four met every speed, facing
and stop criterion. With two further command sequences and perturbed starts, 10/12 met
every criterion, including measured forward speed of at least 2 m/s while running.
The two early terminations occurred with SDK damping and zero command delay. In the shorter
development routes the same setting completed at 1.91 and 1.82 m/s. All reported delays are
the delays actually applied to the simulation.
[Mixed walking and running in the official EDU simulator](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/pm01-mixed-walk-run-20261203)

At zero external command delay with SDK damping, `drive` ramps the running
target by default. During a run the controller compensates the measured change in joint
damping, limited to 0.14 rad, and moves from the previous target to the new
target in ten 2 ms physics steps. The first step responds to the new command.
The controller continues to use the previous walking and braking behavior.

With this option, both perturbed starts on a forward–run–stop–sidestep course
completed every command, including 2.14–2.16 m/s running. Both standard runs
ended during the running segment. On a second course, both ramped runs stopped and
changed direction but reached only 1.84 m/s in the first 7.8-second run.
One paired course reproduced the same segment velocities and termination state
with the option on and off at the five other delay/damping combinations.
Replay both courses with the command bundle as `PM01_WORK` and a new output directory.
[Paired physical results and per-segment velocities](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/pm01-sdk-ramp-mixed-routes-20261203)

```bash
python -m pm01.check_directional_course --workers 2 --output "$OUT/mixed-routes"
```

The default `--single-support-run` behavior combines
the target ramp with a single transfer to standing at the requested heading.
On two further routes at two new starting poses, this raised the number of
fully qualifying runs from 0/4 with the ramp alone to 2/4. After a left
sidestep the robot reached 2.03 m/s and stopped on both starts. During the
short second run after a heading reversal it reached 1.94 m/s. Replay the
comparison with `--profiles ramp single-support --course pm01/config/turning_run_validation.json`.
[Matched turns, speeds and braking results](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/pm01-single-support-run-20261203)

While running, send a packet such as `{"frame": 625, "facing_deg": 15}` to change
course. The controller keeps its stride phase and turns toward the new heading.
It accepts further changes during the turn. With two new courses, two starting
poses, both damping settings and 0/20/40 ms delays, this default met every
speed, heading and stopping criterion on 22/24 courses. The previous behavior
restarted the launch on each new heading and qualified on 0/24. Both finished
all 24 simulations. The two misses occurred at zero delay with nominal damping.
On the −17° turn, forward speed reached 1.996–1.998 m/s against the 2.0 m/s
criterion. Replay both profiles with the command below.
[All routes and drive settings](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/pm01-direction-while-running-20261203)

```bash
python -m pm01.check_directional_course --course pm01/config/running_heading_validation.json \
  --profiles single-support continuous-turn --delay-ms 0 20 40 --damping sdk nominal \
  --workers 2 --output "$OUT/running-heading"
```

In a separate stream with heading updates 0.4 s apart, the minimum speed averaged
over any half-second of steering was 2.05–2.07 m/s. Both starts at both SDK delays
(0 and 40 ms) met the steady-speed, heading and braking criteria. Movement in the
final two seconds of the stop stayed below 4 mm. Use `--no-steer-while-running`
to reproduce the heading-restart comparison and `--no-single-support-run` to
restore the earlier running entry.
[Frequent commands and per-start stopping distances](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/pm01-running-stream-changes-20261203)

For a 90° running turn followed by a stop, use the same course command with
`--course pm01/config/running_quarter_turns.json --profiles continuous-turn`.
Across four perturbed starts, two damping profiles and three delays, all 24
completed the turn and stop. Across the last two seconds of the turn their
velocity along the commanded direction was 2.02–2.23 m/s, with a signed heading
error of −16.4° to −14.5°. Three nominal-damping, zero-delay trials missed
2 m/s on the straight before the turn, so 21/24 met every segment criterion.
The `min_half_second_speed_mps` field gives the slowest horizontal speed averaged
over any 25 control ticks within a completed segment of at least that length.

The default running entry now interpolates motor targets across each 20 ms tick
at zero external delay under nominal damping as well. On 12 additional paired
routes and starts, all 12 completed with either setting. Interpolation increased
the number meeting every speed, heading and stop criterion from 7 to 10, retaining
all seven previous passes. Use `--no-ramp-nominal-run` in `drive` to reproduce
the earlier setting. The course evaluator exposes both settings as `continuous-turn`
and `continuous-turn-nominal-ramp`. [Quarter-turn and nominal-damping measurements](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/pm01-quarter-turn-recovery-20261209)

### Discrete jumps with 40 ms command delay

Fit the landing correction on perturbed training starts in the official simulator. Replay a
separate population with the same standing policy, jump command and three training references.
The landing correction applies only to the SDK damping setting at 40 ms.

```bash
python -m pm01.fit_hop_landing --policy "$POLICY" --model "$COMMAND_DIR" \
  --sources "$COMMAND_DIR/sources.json" --output "$OUT/landing"
python -m pm01.hop_command replay --policy "$POLICY" --model "$COMMAND_DIR" \
  --sources "$COMMAND_DIR/sources.json" --landing "$OUT/landing/selection.json" \
  --seeds 319015 319032 319061 319087 319091 319114 319125 319173 \
  --out "$OUT/landing-replay.json"
```

With the fixed command, 0/16 starts in the 40 ms SDK setting completed a jump. The
correction completed 2/8 and 1/8 in the two validation groups. Each of the three cleared
both feet for seven control frames, landed on the feet and finished the standing hold.
Across all six damping/delay settings, 32/96 became 35/96. A further 64 training starts
produced two successful demonstrations. To export successful 50 Hz actions paired with
their SONIC observations, run `pm01.hop_landing_samples` with the same policy, command and
sources, the fitted `--selection` and `--fit-protocol`, and a fresh `--first-seed`,
`--count` and `--output`. The manifest records each attempted start, the strict physical
outcome and the geometry check for each exported motion.

To return to ordinary SONIC reference tracking during the standing phase, add
`--resume-tracking` to `hop_command replay` alongside `--landing`. On two successful
training starts, switching after 1.2 s produced measurable clearance but both landings failed.
Switching after 1.6 s preserved both landings and the standing hold. With this timing
fixed, two additional 16-start validation groups at 40 ms SDK damping changed from
0/16 and 1/16 to 1/16 and 1/16. Both modes still miss most perturbed jumps.

### Short-buffer PICO full-body replay

Add `--pico-preview` to `python -m pm01 --features all` to fit the predictor from
the recipe’s own paired training set. The SDK compares adaptive prediction with
extrapolation on the same paired validation recordings under both damping settings
and 0/20/40 ms command delays. This uses simulated PICO-format packets.
The procedure leaves the selected controller unchanged. Inspect
`modes/pico-60ms/complete.json` for gains, losses, missing recordings and W&B.
Use `modes/pico-60ms/predictor/forecast.npz` with `--pico-adaptive` for the measured mode.
The standalone procedure below also accepts an expanded set of pairs.

For a local PICO-format recording containing SMPL-24 joint positions and root quaternions,
the optional learned predictor uses the previous measurements to fill the six missing
poses after the 60 ms buffer. The 180 ms measured-input mode remains the default for buffered replay.

```bash
python -m pm01.pico_forecast --pairs "$EXPANDED_PAIRS" --smpl-dir "$SMPL_DIR" \
  --reserve "$RESERVED_PEOPLE" --output "$OUT/pico-forecast"
python -m pm01.pico_recording "$RECORDING" | \
  python -m pm01.live --work "$PM01_WORK" --policy "$POLICY" --mode smpl \
    --adapter "$PM01_WORK/modes/smpl.pt" --smpl-preview buffered --smpl-lookahead 3 \
    --pico-forecast "$OUT/pico-forecast/forecast.npz"
```

The fit used 5,896 training recordings from 231 people. It kept 79/90 development
completions. Against the existing 60 ms extrapolation it changed two unseen-person SIM
panels from 49/72 to 47/72 and from 26/48 to 34/48. The result makes the fitted predictor
an experimental option. Those panels use paired motion recordings in the PICO packet
layout. To reproduce the expanded input cache, run `pm01.extend_tracker_pairs` with
the original `--cache`, `--pairs`, `--library`, `--bones`, `--reserve` and a fresh
`--output`. It preserves the old rows and appends eligible subject-disjoint recordings.

Adding `--pico-adaptive` to the buffered replay above weights each forecast using
errors already observed for the trunk and four limbs. It completed 83/90 development
conditions and 47/72 and 32/48 in the two additional person groups. For the separate
short-preview three- and five-tracker models, `tracker_endpoint_fit --support-velocity`
also supervises stance displacement and swing height. The best development checkpoints
completed 43/96 and 72/96, compared with 48/96 and 77/96 for their controls.
[PICO SDK comparison](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/pm01-pico-measured-forecast-20261203) · [Three- and five-tracker results](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/pm01-support-velocity-sdk-430758)

### Replay a learned jump from standing

The optional jump policy corrects the SONIC action during the first 80 control
ticks using the jump clock, measured joint and body state, previous actions and
the current SONIC output. SONIC tracks the reference directly for the rest of
the jump. The simulator applies the correction corresponding to its configured
damping and command delay. A setting with no supplied weights uses its original
jump command. The loading checks bind each file to the controller and training references.

```bash
python -m pm01.hop_command replay --policy "$POLICY" --model "$COMMAND_DIR" \
  --sources "$COMMAND_DIR/sources.json" \
  --action-policy "$COMMAND_DIR/action-0-sdk.npz" \
  --action-policy "$COMMAND_DIR/action-0-nominal.npz" \
  --action-policy "$COMMAND_DIR/action-20-nominal.npz" \
  --action-policy "$COMMAND_DIR/action-40-sdk.npz" \
  --action-policy "$COMMAND_DIR/action-40-nominal.npz" \
  --seeds 684390 684392 684397 684400 --out "$OUT/jump.json"
```

At 40 ms and SDK damping, two validation groups of 16 starts yielded 0 and 0
completed jumps for the unassisted SONIC actor, 2 and 2 for the corrected landing
teacher, and 5 and 2 for learned actions. The other five settings were trained
and evaluated separately. Four qualified on both groups. With these four added
to the 40 ms SDK policy, strict jumps rose from 29/96 to 48/96 on 16 further
starts across all six settings. At zero delay with SDK damping the combined
command passed 16/16. At 40 ms with SDK damping it passed 3/16. The comparison
covers one explicit jump from perturbed standing poses.
[Weights, cohort counts, clearance and individual trials](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/pm01-jump-actions-by-drive-20261203)

To train the corrections, first export the training demonstrations described
under “Discrete jumps with 40 ms command delay”. Use fresh output directories.

```bash
python -m pm01.hop_action_policy --policy "$POLICY" --model "$COMMAND_DIR" \
  --sources "$COMMAND_DIR/sources.json" --landing "$LANDING_SELECTION" \
  --demos "$DEMONSTRATION_DIR" --output "$OUT/sdk40"
python -m pm01.hop_action_bands --policy "$POLICY" --model "$COMMAND_DIR" \
  --sources "$COMMAND_DIR/sources.json" --output "$OUT/other-settings"
```

The first fit records the chosen stage in `selection.json`. The second writes
per-setting weights and the list that passed both validation groups in `audit.json`.

### Diagnose short-preview tracking in simulation

On paired validation recordings, `pm01.tracker_support_panel --recorded-channels legs`
replaces only the inferred leg positions and velocities with the synchronized recording.
Keep this diagnostic in a separate output directory. On the two unseen-person panels,
three measured trackers completed 24/72 and 21/54 trials. Supplying exact leg targets
increased those counts to 45/72 and 29/54. Supplying all target channels gave 58/72 and
36/54. Live inference uses only the incoming tracker packets and robot state.
[Three- and five-tracker channel comparisons](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/pm01-tracker-channel-physics-20261203)

`pm01.tracker_leg_history` fits leg targets using 1.64 seconds of measured history and
60 ms of preview. It completed 42/96 development trials, compared with 48/96 for its
parent, and 24/72 and 24/54 on the two other groups. The short-preview defaults are
retained. The checkpoint can be replayed through the usual `pm01.live --mode headset
--tracker-reference` interface. `pm01.tracker_symmetry` tests paired left/right
predictions using the joint axes of the EDU model.
[Physical tracker results and held-person comparisons](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/pm01-buffered-legs-20261203)

To train a mode-specific SONIC decoder directly on physical rollouts, pass the
matching short-preview three- or five-tracker model. Training uses the paired
motion to score hands, feet, body orientation and joints. The actor receives the
inferred reference and measured proprioception. The final decoder layer and critic
are updated. The frozen tracker, encoder and packaged arm calibration are preserved.

```bash
python -m pm01.tracker_physical_training --tracker "$SHORT_TRACKER" --policy "$POLICY" \
  --pairs-manifest "$PAIRS/manifest.json" --library "$FULL/data/train.pkl" \
  --bones "$BONES" --steps 256 --envs 8 --clips 128 --output "$OUT/tracker-ppo"
```

At 64, 128 and 256 updates, evaluate each saved checkpoint with
`pm01.tracker_support_panel --policy "$CHECKPOINT" --tracker "$SHORT_TRACKER"`.
Use the development split to select the checkpoint. Report completion and hand
error on separate people and ankle-dropout conditions before installing a candidate.

In the 128-recording trial, the 256-update three-point decoder completed 49/96
development cases, then 20/72 and 22/54 on the two other person groups. The
parent completed 48/96, 24/72 and 21/54 respectively. The five-point candidate
tied its parent at 77/96 development completions and had lower mean survival.
The deployed decoder is retained for both modes.
[Training curves and matched hand errors](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/pm01-tracker-physical-decoder-20261203)

`pm01.prepare_tracker_activities` prepares additional training examples of picking
up and putting down objects. Pass the BONES train/validation/test inventory,
the pairs manifest, the raw BONES folder, and the person panels with repeated
`--reserve` arguments. Feed its `accepted.json` to the physical trainer with
`--activities`. The model uses the same tracker window and reset conditions.

Of 64 additional recordings, 63 passed the geometry checks, contributing 18,233
frames from 44 people. With these recordings included, the selected three-point
decoder completed 48/96 development cases, 22/72 and 23/54 on the other person
groups. The previous decoder using the smaller training set scored 49/96, 20/72
and 22/54. The deployed parent still has the higher first-group count of 24/72.
[Matched updates and person-group results](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/pm01-tracker-physical-object-data-20261203)

Add `--reference-action-teacher` to supervise the decoder with actions from the
frozen parent given the recorded movement and the student's actual body state.
Only the training loss uses those teacher actions. W&B records the number of
such frames and the action error. Across 49,152 frames the 64-, 128- and
256-update models completed 44, 43 and 46 of 96 development conditions. The
deployed parent completed 48/96 and remains in use.
[Paired teacher supervision and SDK outcomes](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/pm01-tracker-paired-oracle-actions-20261203)

For the standing jump, `pm01.hop_action_coverage` compares nested sets of 64,
256 and 640 perturbed training starts at 20 and 40 ms SDK delay. At 20 ms the
selected 256-start fit added four, lost two, added two and added four strict
jumps across four validation cohorts of sixteen. At 40 ms the respective changes
were zero, plus five, minus one and plus two. The command bundle retains the previous
weights for both settings.
[Jump demonstration counts and individual physical outcomes](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/pm01-jump-demonstration-coverage-20261203)

To reproduce the second 40 ms candidate from the original command bundle, run
the following SDK simulation. The preview option accepts the resulting
`$OUT/coverage/40ms-64.npz` directly.

```bash
python -m pm01.hop_action_coverage --policy "$POLICY" --model "$COMMAND_DIR" \
  --sources "$COMMAND_DIR/sources.json" --landing "$COMMAND_DIR/landing-40ms.json" \
  --parent-40 "$COMMAND_DIR/action-40-sdk.npz" --output "$OUT/coverage"
```

For a prepared standing jump at 40 ms and SDK damping, append
`--preview-40-sdk-alternative "$COMMAND_DIR/preview-40-sdk-alternative.npz"`
to the replay command with the original 40 ms action policy. Before releasing
the jump, the simulator previews both candidates from encoder angles and IMU tilt
rounded to 0.002 rad on a flat floor. Across six groups of sixteen starts the
original command passed 27/96 and the preview passed 39/96. On a further sixteen
starts both passed 5/16, with one success gained and one lost. Median CPU
preparation time on that last group was 0.94 s. This is a one-off preparation
cost in addition to the jump. The standalone controller has its own scores.
[Per-start execution outcomes and preview time](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/pm01-jump-two-model-previews-20261203)

For a floor start with zero initial body velocity, `pm01.floor_start_timing
--plan "$FLOOR_MOTIONS" --output "$OUT/floor-clock"` prepares a one-second
acceleration of the reference clock and checks the interpolated poses against
the training geometry. Run `pm01.floor_start_probe` on the admitted original
and retimed recordings using the same teacher and seeds. Of 324 paired training
starts with low pelvis and non-foot contact, 78 recovered with the original
timing and 45 with the retimed motion. The original timing remains in use.
[Perturbed stationary starts and final foot support](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/pm01-floor-stationary-command-clock-20261203)

### Stationary floor starts and knee support

At 3,600 updates the teacher trained with stationary resets rose in 111 of 396
training trials. The earlier teacher rose in 78 under the same conditions. In the
four held-out floor recordings, both reached zero recoveries at all six
checkpoints with the recorded starting velocities. Of the 72 stationary trials,
36 had a low pelvis and early non-foot support. The stationary-start teacher
recovered in zero of those 36. On the separate four-person kneeling panel it
rose and held for two seconds in 3/72 trials. The common SONIC controller held
in 11/72. [Stationary floor starts and physical holds](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/pm01-rest-starts-sdk-496128)

To investigate where a rise fails, pass `--start-frames 0 10 20 30 40 50` to
`python -m pm01.floor_stand_handoff`. The simulator starts at rest in each
in-range frame, follows the remaining recording and measures a two-second
standing hold. All offsets are 50 Hz frames. Delays and perturbations are paired
across offsets. In three recordings from one training person the teacher could
hold after a later loaded start at multiple delays, while none of the original
starts succeeded in this sweep. Those three original starts carried their largest
early non-foot load on an elbow in the unperturbed zero-delay SDK trial.
[Per-recording sweep and paired teacher results](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/pm01-stationary-phase-transfer-496128)

Two training preparations share the original weights, Adam state and tracking
limits. Each command writes to a fresh directory. The first adds reset frames
between a loaded start and the first repeatable hold on that recording. The
second takes windows with measured knee support and balances new sampling mass
by training person. It checks the recording and person split against the catalog.

```bash
python -m pm01.prepare_floor_phase_replay --parent "$STATIONARY_RUN" \
  --reports "$SWEEP/physical-0.json" "$SWEEP/physical-1.json" \
  --plans "$SWEEP/train-0.json" "$SWEEP/train-1.json" --output "$OUT/phase-training"
python -m pm01.prepare_knee_training --parent "$STATIONARY_RUN" \
  --studies "$SUPPORT_WINDOWS" --output "$OUT/knee-training"
```

When submitting either prepared teacher, set `PM01_WORK` to that trial and
`PM01_STAGE_DIR` to its `teacher` subdirectory. Before starting Isaac, run
`python -m pm01.floor_trial_stage --work "$TRIAL"` using the independently
selected trial path. This checks the resolved training data and output paths,
initial weights and unused output directory. After training, repeat with
`--completed` to check the final weights, update count and W&B run ID.

The stationary phase replay teacher sampled the three target recordings 49,920–50,197
times each in 3,600 updates. At all six checkpoints it recovered from 0/36 verified
floor starts on the held-out recordings, matching the parent. With the original
start of each target recording it held standing for two seconds in 0/36 training
trials. At the last checkpoint it held in 5/72 on the separate kneeling panel.
The parent held in 3/72 and the general SONIC controller in 11/72.
[Matched SDK results](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/pm01-floor-cases-sdk-497692)

To test whether an initial joint command can enable a rise, fit a separate
correction for each training recording. The command adds at most 0.24 rad to the
teacher's hip, knee, shoulder and elbow targets during the first second. The
teacher then controls the rest of the rise and the two-second standing hold.
Each of two additional starting poses is evaluated with both damping profiles
and all three delays. The results apply to the training recordings supplied.

```bash
python -m pm01.floor_prefix_search --plan "$TRAIN_FLOOR_PANEL" \
  --policy "$PHASE_TEACHER/last.pt" --output "$OUT/floor-prefix"
```

On the two new starting poses (36 trials across the three training clips), the
teacher held standing for two seconds in 3 trials with its original actions and
18 with the fitted correction. The two successful recordings came from the same
person. To check the common controller on those recordings, run the paired
replay below. It measures SONIC alone, the teacher with and without the
correction, and handoff to SONIC after one second or after a verified rise.

```bash
python -m pm01.floor_prefix_replay --plan "$TRAIN_FLOOR_PANEL" \
  --teacher "$PHASE_TEACHER/last.pt" --sonic "$SONIC" --fit "$OUT/floor-prefix" \
  --seeds 957033 957034 --output "$OUT/floor-prefix/handoff.json"
```

With two further initial poses on the two fitted recordings, the corrected
teacher held in 15/24 trials. Switching to SONIC after the measured rise
preserved 14/24, compared with 0/24 for the same switch after the original
teacher's rise. Switching at one second held in 0/24. SONIC alone held in 0/24.

For transfer between training recordings, add `--transfer-panel "$OTHER_FLOOR_PANEL"`
and use new seeds. The simulator selects a fitted correction using the starting
joint angles and gravity direction in the pelvis frame. On six elbow-supported
windows from two other training people, both teachers alone held in 0/72. With
handoff after the rise, the original teacher held in 8/72 and the correction in
9/72. All nine holds came from one window. Five starting poses were distinct.
The fitted commands remain specific to the demonstrated recordings.
[Per-start simulation results](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/pm01-floor-prefix-497692)

### Distilling the kneeling teacher into SONIC

Adding 21 knee-supported recordings from 15 training people raised the direct
teacher's two-second standing holds to 45/72 at the selected 3,000-update
checkpoint. The common SONIC controller held in 11/72 on the same four-person
validation panel. Switching to SONIC after that teacher had risen preserved
45/72. Both controllers recovered in 0/36 verified starts on the separate
floor panel. [Teacher training](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/pm01-knee-v2-20261209-teacher)
・ [Physical holds at all six checkpoints](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/pm01-floor-cases-sdk-497690)

To transfer the teacher's knee rises, supply the selected teacher update and the
common robot-reference SONIC. On the added knee clips the specialist supplies
action labels. On every other training clip the frozen common controller
supplies the labels. The student receives its ordinary robot reference and body
history. At reset and after each Isaac step, the runner packs the encoder index,
future joints, anchor rotations and root transforms by name into the same 631
values used by the SDK. Its last two decoder layers learn, and its calibrated arm correction
is included in the saved controller.

```bash
trial="$OUT/knee-sonic-distill"
python -m pm01.knee_distillation prepare --source "$KNEE_TEACHER_RUN" \
  --teacher "$KNEE_TEACHER_RUN/teacher/update-3000.pt" --sonic "$SONIC" \
  --work "$trial" --run-id "$WANDB_RUN_ID"
export PM01_WORK="$trial" PM01_STAGE_DIR="$trial/distill"
python -m pm01.knee_distillation verify --work "$trial"
python -m pm01.knee_distillation train --work "$trial"
python -m pm01.knee_distillation verify --work "$trial" --completed
python -m pm01.knee_student_review --work "$trial" --knees "$KNEE_VALIDATION" \
  --train "$KNEE_TEACHER_RUN/knee-training-panel.json" --floor "$FLOOR_VALIDATION" \
  --library "$VALIDATION_LIBRARY" --catalog "$MOTION_CATALOG" --output "$trial/sdk"
```

The SDK evaluation measures student-only holds at 100, 200, 400 and 600 updates.
It compares the selected and final weights on the training knee clips, the
separate floor panel, and ordinary validation motions including walks from the
official standing pose.

The selected student at update 400 held standing for two seconds in 33 of 72
knee-start conditions. The initial SONIC held in 11 and the direct teacher held
in 45. Responses depended on the starting posture. On a separate floor panel,
36 of 72 conditions actually started on the floor and the student rose in zero.
Passing the knee check applies to robot-reference inference in simulation.

| Official SDK validation | Initial SONIC | Selected student (400) | Final student (600) |
| --- | ---: | ---: | ---: |
| Motion tracking, all 612 conditions | 447 | 452 | 450 |
| BONES, 432 conditions | 365 | 369 | 369 |
| LAFAN walking, 96 conditions | 59 | 59 | 57 |
| LAFAN other daily motions, 84 conditions | 23 | 24 | 24 |
| Official standing start, 96 conditions overlapping the groups above | 69 | 69 | 69 |

On paired development recordings, 60 ms three-point tracking improved from
48 to 54 of 96 completions. Five-point tracking with ankles fell from 77 to
70 of 96, and simulated PICO SMPL from 79 to 70 of 90. The unsteered
30-second 2.2 m/s command met its speed criteria in 6 of 6 drive/delay
conditions with the original decoder and 2 of 6 with the selected student.
The command and tracker bundle continues to use the original decoder.
[Training and checkpoints](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/pm01-knee-sonic-named-20261209)
· [Paired SDK results](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/pm01-knee-mode-review-500276)

Add `--export-controller "$trial/robot-reference"` to the review command above to
export the passing **selected** checkpoint as `last.pt` and
`robot-reference.torchscript.pt`. The export checks the evaluated weight hash
and compares the reloaded TorchScript controller with eager inference. For a
separate training run, `--retain-run "$COMMAND_BUNDLE/references/run-2p2.npz"`
on the prepare command adds the 50 Hz running reference to the frozen parent
labels. It gives that reference 20% of the ordinary-motion sampling mass and
preserves each knee clip’s sampling probability. The training logs record
actual draws and control frames for each reference. Run the same motion,
tracking and speed panels before selecting a shared controller.
For a trial prepared with `--retain-run`, add `--command-bundle "$COMMAND_BUNDLE"`
to `pm01.knee_student_review`. It writes `sdk/running-evaluation.json` for the
selected and final students. Each student first runs the 30-second command in
six drive/delay conditions. Passing all six triggers 24 further trials from
perturbed standing poses. The report records how many perturbations were
actually evaluated. These trials reuse the training gait.

### An explicit knee-rise command in SDK simulation

To start at rest on a knee-rise reference and finish under the ordinary SONIC
controller, supply both SONIC checkpoints. The rising controller acts until the
reference ends. The SDK switches to the ordinary controller if the robot has
risen from floor support and spent the last 25 control frames on its feet.
The simulation continues for two seconds with the same physical state,
observation history and command-delay queue. A successful hold requires all
100 frames upright on the feet and at most 0.20 m of horizontal drift.

```bash
python -m pm01.sim --work "$COMMAND_BUNDLE" --mode knee-rise \
  --policy "$KNEE_COMMAND/standing.pt" --rise-policy "$KNEE_COMMAND/knee-rise.pt" \
  --key "$CLIP_KEY" --library "$REFERENCE_LIBRARY" --seed 0 --output knee-rise.json
```

The library may contain a named set of packed PM01 motions or a single packed
reference. The output includes both checkpoint hashes, the reference hash, the
handover frame, support and standing duration for all six drive/delay conditions.
To score a panel, use `pm01.floor_stand_handoff --rise-sonic "$RISE_POLICY"
--sonic "$ORDINARY_POLICY" --controllers sonic student student_handoff` with
the existing panel, split, seed and output arguments.

With the new running-retention student at update 400, this command rose and
held for two seconds in 37/72 development conditions and 25/72 trials with
two further initial poses on the same six recordings. The ordinary controller
alone held in 11/72 in each group. On the separate floor panel the command
held in 0/72, with 36 actual floor starts. The single student tracked 446/612
ordinary conditions, including 56/96 LAFAN walking conditions. The ordinary
controller tracked 447/612 and 59/96 respectively. Five-point tracking and
simulated PICO fell from 77/96 and 79/90 to 71/96 and 71/90. Three-point
tracking improved from 48/96 to 51/96. The original decoder continues to
serve ordinary modes. [SDK command, tracking and braking evaluation](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/pm01-knee-run-command-review-501875)

During this distillation, the new straight-run reference supplied 6,499,805
of 14,745,600 action labels (44.1%) at a 15% motion sampling probability.
Straight running passed all six drive/delay combinations and all 24 perturbed
starts. The turn, slow, stop and restart sequence passed 5/6 conditions. For a
controlled training comparison, use `--balance-groups` with `--retain-run`
when preparing a fresh trial. Each rollout then gives ordinary, knee and
running labels their respective training-catalog shares of the imitation loss.
The recordings, sampling probabilities and episode lengths are preserved.
The training logs contain actual action frame counts and effective loss
shares. [Running-retention student training](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/pm01-knee-run-replay-20261209)

With the same 92 training references, balancing the loss assigned 60% to
ordinary motions, 25% to knee rises and 15% to running. At 100, 200, 400 and
600 updates, the student rose and held for two seconds in 18, 23, 30 and 35
of 72 knee trials. At the same checkpoints the original loss gave 16, 26, 37
and 33. At 600 updates the balanced student finished 449/612 ordinary
conditions and passed all six straight runs plus 24 starts on the same
stride. Five-point tracking finished 72/96 and simulated PICO finished
69/90, compared with 77/96 and 79/90 for the ordinary controller. The
turn, slow, stop and restart sequence passed 4/6, compared with 6/6 for the
ordinary controller. The ordinary SIM controller handles those commands.
The separate knee-rise command uses the original 400-update student.
[Matched SDK evaluations](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/pm01-knee-loss-balance-review-503232)

On a validation panel, add `--export-command "$KNEE_COMMAND"` to the paired
`pm01.floor_stand_handoff` command to package the two measured SONIC weights
and the SDK results. Use `--controllers sonic student_handoff` and frame zero.
The export checks paired physical trials, support and two-second holds across
people and delays. The resulting directory contains `standing.pt`,
`knee-rise.pt`, `validation.json` and a hash manifest.

Add `--walk-after-rise` in `pm01.sim` to request a further three seconds of
forward walking from the command bundle’s walking bank. The controller
receives this command only after the measured standing hold. The output
records whether a collision-checked transition was available, whether the
ordinary SONIC finished the walk, the physical forward displacement and the
lateral error. A pass requires at least half of the planned forward distance
and at most 0.30 m lateral error, with a minimum planned distance of 0.30 m.
For a paired panel use `--walking-bank "$COMMAND_BUNDLE/references/walking.npz"`
on `pm01.floor_stand_handoff`. Across six development recordings, the ordinary
SONIC completed the rise, hold and walk in 11/72 conditions. The knee command
completed 37/72, gaining 31 conditions and losing five. With two additional
initial states on the same recordings, the counts were 11/72 and 25/72.
Every successful two-second hold led to a completed three-second walk.
[SDK rollouts and paired counts](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/pm01-knee-walking-501875)

### Distilling a floor-recovery teacher on SDK states

A direct-reference teacher can supply action labels for a separate recovery
command. Pass a training-only floor panel with the path and SHA-256 of each
PM01 reference. In SDK simulation, the first pass collects the teacher's
actions during rises that end in a two-second standing hold. The second adds
labels for states reached by the first student, including failed rises. Both
passes fit the last SONIC output layer. The simulator keeps the parent's arm
correction and physical termination thresholds.

```bash
python -m pm01.sdk_recovery_distill --plan "$TRAIN_FLOOR_PANEL" \
  --parent "$COMMON_SONIC" --teacher "$FLOOR_TEACHER" --output "$SDK_FIT" \
  --seeds 0 935021 935022 --run-id "$WANDB_RUN_ID"
```

On three training windows from two recordings, the fit used 8,323 action
labels. Under fresh starts the second student stood up from measured elbow
support and held for two seconds in 2 of 18 elbow-loaded cases. The direct
teacher did so in 11 of 18. Both student successes came from one recording.
All controllers scored zero holds on the 36 actual floor starts in the
separate validation panel. [SDK physical evaluation](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/pm01-sdk-elbow-review-20261209)

For interactive Isaac distillation, `pm01.knee_distillation prepare` also
accepts `--specialist-panel "$TRAIN_FLOOR_PANEL"`. It verifies each SDK
reference against the teacher's training library, labels these recordings with
the direct teacher, and labels the other recordings with the ordinary SONIC.
The original sampling probabilities are preserved.

A scan of 6,035 training clips at 50 Hz found 24 candidate floor-to-standing
windows in three original recordings. In SDK trials with measured elbow
support, the direct teacher rose and held for two seconds in 26/126 cases
across two recordings. It recovered in 0/23 cases with measured hip or torso
support. Overlapping windows from one recording count as one source when
assessing transfer. [Training-source and contact measurements](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/pm01-floor-upper-support-census-20261209)

To reproduce the geometry screen and measure physical support in the official
SDK simulator with the same two initial states, run

```bash
python -m pm01.floor_contact_inventory --library "$TRAIN_LIBRARY" \
  --manifest "$MOTION_MANIFEST" --floor-library "$FLOOR_TRAIN_LIBRARY" \
  --floor-manifest "$FLOOR_MANIFEST" --output "$CONTACT_WINDOWS"
python -m pm01.floor_stand_handoff --plan "$CONTACT_WINDOWS/motions.json" \
  --sonic "$COMMON_SONIC" --teacher "$FLOOR_TEACHER" --controllers sonic teacher \
  --split train --seeds 0 938035 --output "$CONTACT_WINDOWS/sdk.json"
```

The panel records the source recording and frame range for every window.
The SDK output includes the initial contact loads and the two-second standing
hold for every controller, damping, delay and starting state.

### Training on lying-to-standing recordings

Two-layer action distillation from the elbow teacher used 2,079,153
teacher-labelled control frames from three windows. On those training windows
with fresh starting states, the student rose from measured elbow support and
held for two seconds in 1/23, 0/19, 3/18 and 0/17 loaded cases at updates
100, 200, 400 and 600. All three holds at update 400 occurred at zero
command delay. The direct teacher held 11/18 on the same panel. The
separate floor validation panel had 36 actual floor starts and zero holds
at every checkpoint. The ordinary controller and explicit knee command
remain the SIM defaults for their respective inputs.
[SDK evaluation and checkpoints](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/pm01-elbow-online-sdk-504614)

To extend the direct teacher’s coverage, start with the BONES actor-split
inventory. These commands retarget full-length back, side and stomach
rise recordings, measure their initial load in the official EDU simulator,
and prepare the next teacher run from a trained checkpoint.

```bash
python -m pm01.lying_recovery_references --inventory "$BONES_INVENTORY" \
  --bones "$BONES_ROOT" --output "$LYING_REFERENCES"
python -m pm01.floor_stand_handoff --plan "$LYING_REFERENCES/motions.json" \
  --teacher "$FLOOR_TEACHER" --sonic "$COMMON_SONIC" --controllers sonic teacher \
  --split train --seeds 0 942031 --output "$TRAIN_SUPPORT"
python -m pm01.prepare_lying_teacher --parent "$STATIONARY_TEACHER_RUN" \
  --teacher "$FLOOR_TEACHER" --ordinary "$COMMON_SONIC" --inventory "$BONES_INVENTORY" \
  --panel "$LYING_REFERENCES/motions.json" --measurements "$TRAIN_SUPPORT" \
  --output "$NEW_TEACHER_RUN" --updates 2400
```

The geometry check found candidate windows in 24 training recordings from
seven people and four validation recordings from one other person. A
window enters training if both controllers load its intended body group by
at least 10% of body weight in at least six of twelve matched conditions.
Fifteen windows from 14 original training recordings met that criterion,
including six elbow, five chest and four pelvis or proximal hip windows.
Their joint sampling probability is 25%, balanced by person, recording and
window. The training retains the earlier 70 references and the teacher’s
Adam and scheduler state. At baseline the teacher recovered in 0/512
training and 0/92 validation trials with measured upper-body support.
These counts merge repeated evaluations of the same source frame interval.

The first physical failure on those loaded starts occurred a median of
0.35 s into the training recordings and 0.22 s into the held-out person's
recordings. At failure the pelvis and its reference were both below
0.45 m in all 604 trials. On the held-out person, 67 of 92 trials first
exceeded the foot-position limit and 25 first exceeded the pelvis-orientation
limit. The teacher had already lost tracking before the standing phase.
[SDK trials and reference hashes](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/pm01-bones-lying-support-20261209)

Ramping reference playback from rest to full speed over one second on the
15 selected training windows gave the teacher zero standing holds from 158
upper-body-loaded starts. Across all 180 matched trials it reached an average
of 10.85 fewer original recording frames before termination. The new teacher
run uses the original playback timing.
[Paired timing comparison](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/pm01-lying-timing-20261209)

After 2,400 teacher updates, the simulated PM01 rose and held for two seconds
in 38/180 trials starting from trained windows, 8/252 from other windows of
the same recordings, and 0/252 from unused training recordings. The held-out
BONES person had zero holds in 108 trials at all four checkpoints. The older
floor panel had zero holds in 36 actual floor starts at each checkpoint.
The 15 training windows accounted for 11,604,511 control frames and 108,570
stationary resets. [SDK evaluation](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/pm01-lying-teacher-sdk-505398)

To reproduce the recording-coverage comparison, use the preparation commands
above with a fresh output directory and add `--expand-recordings` to
`pm01.prepare_lying_teacher`. This includes one window from each previously
unrepresented training recording where both baseline controllers loaded a
common body region by at least 10% of robot weight in six of twelve matched
trials. A geometrically close shoulder, for example, can put its weight on
the elbow. Nine additional recordings qualified. The two runs start with the
same teacher and optimizer and use the same number of updates. Counts by
body region can overlap when more than one region carries the robot's weight.

The same teacher can also receive an explicit stand-up command. The following
SDK probe selects a previously successful rise using the simulated robot's
initial joint angles, pelvic tilt and height. It preserves the physical start
and aligns the selected trajectory with the robot's heading and position.
Use the trained checkpoint that produced the training SDK report. The SDK
report and the motion panel must cover the original training recordings.

```bash
python -m pm01.lying_pose_command --teacher "$EVALUATED_TEACHER_CKPT" \
  --panel "$LYING_REFERENCES/motions.json" \
  --training-panel "$NEW_TEACHER_RUN/lying-training-panel.json" \
  --training-report "$TEACHER_TRAIN_SDK" --seeds 0 942031 \
  --output "$RISE_COMMAND_RESULT"
```

Three training references met the requirement of a loaded rise and a two-second
stand at both starting states, both damping settings and all three delays.
When the teacher chose among these references, it held for two seconds on
8 of 252 starts from unused training recordings. All eight used elbow support
on one prone recording, with three successes at 0 ms, three at 20 ms and two
at 40 ms. Following each recording's original reference gave zero holds.
Broader development evaluation requires gains on two different recordings.
[Matched stand-up command trials](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/pm01-lying-command-505398)

Adding nine training recordings gave 0/108 two-second stands on the held-out BONES person and 0/36 on the older floor starts at each of four checkpoints. At 2,400 updates, the same original training windows fell from 38/180 to 24/180 holds. The nine added windows gave 0/108. All 28 successful training starts had measured elbow support. [Recording comparison](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/pm01-lying-recordings-sdk-507068)

For an equal-experience comparison of contact costs, add `--match-support-contacts` to the same `pm01.prepare_lying_teacher --expand-recordings` command. At each 50 Hz frame below 45 cm pelvis height, the preparation step locates the lowest collision point on the pelvis, chest, both shoulder rolls and both hip rolls. A named link is credited against its contact cost only when its reference point and simulated point are both within 15 mm of the floor, the current upward net force on it reaches 10% of that robot's weight, and its original contact cost is active. The force sensor measures the net force on a link. The separate SDK evaluation identifies contacts with the ground and measures the rise and the following two-second stand. The training callback saves cumulative expected, physically near and credited body-frame counts at each checkpoint.

The support-cost teacher credited 559,505 link-frames during training. The right shoulder and hip accounted for 149,772 and 367,083 respectively. Both left links had zero. The teacher held standing in 35 of 669 loaded training starts at the final checkpoint. Across four checkpoints it held in zero of the 108 held-out BONES trials and zero of the 36 older floor starts. At the final checkpoint, tilt alone exceeded the orientation limit in 55 of 92 BONES orientation failures and 34 of 36 older orientation failures. [Ground loading and SDK results](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/pm01-lying-body-audit-508873)

To compare training with left and right ground support, start with the prepared support-cost teacher and create a new run directory. The command reflects training references across the sagittal plane, checks named-link geometry, and runs the initial teacher from two stationary poses in the official SDK. An original and its reflection share the original sampling weight when the same shoulder or hip on opposing sides carries at least 10% of robot weight near the scheduled ground contact in both starting conditions. Eight windows from seven training people met this condition for the hip, including two that also met it for the shoulder.

```bash
python -m pm01.mirror_lying_support --parent "$SUPPORT_TEACHER_RUN" --output "$BILATERAL_TEACHER_RUN"
```

The resulting teacher directory contains the matched initial weights, training data and reset configuration. The per-window physical measurements are in `mirror-loads.json`. The development panel uses the original motion recordings.

To reproduce the attitude diagnosis, pass the original SDK report, its motion panel and the matching direct teacher checkpoint. The replay checks the failure tick, termination reasons, early loaded regions and total attitude error. Angles are in radians. Each tilt or vertical twist component is compared separately to the original squared-angle threshold.

```bash
python -m pm01.floor_attitude_review --plan "$FLOOR_PANEL" --teacher "$TEACHER_CHECKPOINT" \
  --report "$STATIONARY_SDK_REPORT" --output "$ATTITUDE_RESULT"
```

For the simulation floor-recovery teacher, `python -m pm01.prepare_pelvis_teacher --parent <bilateral-teacher-work> --output <new-work>` prepares a matched trial with two extra inputs, the measured pelvis height above the flat ground (m) and its world vertical velocity (m/s). It starts from the parent's local initial checkpoint, preserves the other weights and Adam moments, and initializes the two input columns and their moments to zero. The training callback verifies height against PhysX and records both input weight norms. The serial SDK obtains these quantities from the floating base during simulation. This experimental direct teacher needs separate unassisted validation before it can supply targets to SONIC.

For a matched simulation curriculum, run `python -m pm01.prepare_floor_assistance --parent <measured-pelvis-work> --output <new-work>`. On the named floor training motions, a virtual support applies an upward force capped at 40% of body weight and a horizontal-axis torque capped at body weight × 0.12 m while requested and actual pelvis heights are both below 0.45 m. It fades after update 600 and reaches zero at update 1200. The callback records the physical substeps, affected control frames, peak loads and the simulated wrench readback. SDK model selection uses ordinary, unassisted physics for every checkpoint. The separate `pm01.floor_assistance_probe` command compares physically assisted and unassisted starts on original training intervals.

The unassisted SDK audit of the fading-support teacher found 47 two-second holds in 684 training conditions at update 2400. All 47 started with elbow load and came from three original recordings. The held-out BONES starts (108 conditions) and the older floor panel (72 conditions) produced zero rises at each of four checkpoints. The teacher was excluded from distillation. [Per-checkpoint and recording audit](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/pm01-fade-paired-513153)

To broaden the training poses, the following commands retarget the original BONES crawl-to-stand, push-up finish and burpee takes from training people. They check the ground load on the official SDK robot at rest. Set `PM01_WORK` to the existing assets workspace, `FADE` to the parent fading-support trial, and `SONIC` to the common controller. Use a fresh output directory for each generated trial.

```bash
python -m pm01.lying_recovery_references --profile floor-exercise-train \
  --inventory "$INVENTORY" --bones "$BONES" --output "$EXERCISES/geometry"
python -m pm01.floor_stand_handoff --plan "$EXERCISES/geometry/motions.json" --split train \
  --seeds 0 942031 --sonic "$SONIC" --teacher "$FADE/teacher/initial.pt" \
  --controllers teacher sonic --output "$EXERCISES/initial-sdk.json"
python -m pm01.prepare_floor_exercises --parent "$FADE" --ordinary "$SONIC" \
  --inventory "$INVENTORY" --panel "$EXERCISES/geometry/motions.json" \
  --measurements "$EXERCISES/initial-sdk.json" --output "$NEW_TEACHER_RUN"
```

One interval per new recording can enter the training set. For a given start, the same target region must bear at least 10% of body weight under both controllers. At least half of the paired trials must qualify, covering both initial states. The resulting exercises receive one eighth of training draws, balanced by person and recording. The original lying windows receive one eighth and the rest of the sampling distribution retains its original weights.

In the exercise comparison, 50 recordings from 16 additional training people met the paired load criterion. The selected set includes 32 crawl-to-standing recordings, 12 burpees and 6 push-up finishes. Before adding these recordings to training, the final fading-support teacher held a stand in 15/600 of their reset conditions. The matched initialization and the common SONIC each held 0/600. [Training-source measurements](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/pm01-floor-exercise-sources-20261210)

Use `python -m pm01.floor_recovery_after_failure --panel <panel.json> --report <stationary-sdk-report.json> --teacher <teacher.pt> --output <diagnostic.json>` to check whether the robot can still stand after its motion falls outside the tracking tolerance. At the recorded first failure, the diagnostic keeps the controller, delay, reference clock and simulator state running through the source and the subsequent two-second hold. It verifies the original first error, time and strict tracking score. The output gives the separate physical rise, hold, pelvis height and drift for the unperturbed SDK-drive starts at 0 and 40 ms.

For the final measured-pelvis and fading-support teachers, continuing after the first tracking error gave zero physical rises on the 18 BONES and 8 older floor conditions in this diagnostic. In all 18 BONES conditions the pelvis stayed below 45 cm throughout the source motion. On the 114 training conditions, the measured-pelvis teacher held a stand 5 times, including one after a tracking failure. The fading-support teacher held 8 times, all within the original tracking limits. [Matched SDK replays](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/pm01-post-tracking-floor-513153)

With 50 additional floor exercises, the final teacher rose and held for two seconds in 86/600 exercise conditions. Its equal-update control held 15/600. On the original training group, holds fell from 47/684 to 31/684. Both teachers recorded zero rises on the 108 held-out BONES conditions and the 72 older floor conditions at all four checkpoints. This teacher did not qualify for SONIC distillation. [Matched rises, holds and support measurements](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/pm01-exercise-matched-514404)

To evaluate the same exercise families on held-out people, use `--profile floor-exercise-validation` with `pm01.lying_recovery_references`. The inventory supplied three crawl-to-stand recordings from one held-out person. Across five start windows and 12 physical conditions per window, the exercise teacher held standing for two seconds in 0, 0, 1 and 8 of 60 conditions at updates 600, 1200, 1800 and 2400. The matched control and common SONIC held in zero. The final exercise teacher’s training holds were 86/384 for crawl-to-stand, 0/144 for burpees and 0/72 for push-up finishes. This supplemental panel measured transfer within one activity and did not enter the distillation decision. [Per-checkpoint SDK results](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/pm01-crawl-validation-514404)

Use `python -m pm01.floor_push_probe --panel <motions.json> --report <sdk.json> --teacher <teacher.pt> --output <push.json>` to replay unassisted starts with SDK damping at zero and 40 ms. Each low, rising frame records ground-normal forces by limb group and the measured and requested whole-body vertical center-of-mass velocities. To train the matched velocity objective, use `python -m pm01.prepare_floor_com_lift --parent <floor-exercise-work> --output <new-work>`. On floor-training frames with reference pelvis height below 0.55 m and target COM ascent above 0.1 m/s, the added reward is zero at rest or on descent, peaks at the requested upward speed, and decreases for overshoot. Checkpoints record actual exposure and credit. The original SDK stop and standing tests apply.

The COM-lift teacher received positive credit on 3,966,533 of 4,915,854 eligible training frames. At the last checkpoint it held standing for two seconds on 36/684 original training conditions and 78/600 new exercise conditions. Its equal-update control held 31 and 86, respectively. Neither teacher rose on the 108 held-out BONES or 72 older floor conditions at any of the four checkpoints. [Matched SDK assessments and physical COM measurements](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/pm01-comlift-matched-515782)

On the separate crawl-to-stand panel for held-out participant A217, the COM-lift teacher rose in 4/60 conditions at update 1800 and held for two seconds in 1/60. At update 2400 it held in 0/60, compared with 8/60 for the matched exercise teacher. The supplemental panel had no role in model selection. [Held-out crawl evaluations](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/pm01-comlift-crawl-515782)

For floor recovery, a reference whose pelvis points nearly straight up or down can have an unstable horizontal heading. In 14 of the 50 training exercise windows, the projected heading turned over 20° in a control step while the actual reference rotation was under 10°. Use `python -m pm01.floor_heading_probe --panel <motions.json> --report <sdk.json> --output <heading.json>` to compare the heading change with the time actually reached. Use `python -m pm01.prepare_floor_heading --parent <com-lift-work> --output <new-work>` for a matched teacher trial. Its root preview uses the initial rotation’s twist about world Z, with the original heading as a fallback at inversion. Checkpoint metadata selects the same transformation in training and SDK inference. The original unassisted standing and two-second hold criteria apply.

The Z-twist teacher held standing for two seconds in 48/684 original training conditions and 86/600 exercise conditions at update 2400. Its equal-update control held in 36 and 78, respectively. Neither the initialized teacher nor any of its four training checkpoints rose on the 108 held-out BONES or the 72 older floor conditions. The separate single-person crawl panel yielded 0, 0, 2, 0 holds out of 60 at updates 600 through 2400. [Paired physical outcomes](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/pm01-twist-matched-517419) · [Supplemental crawl panel](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/pm01-twist-crawl-517419)

To check how pose randomization changes ground contact at reset, run `python -m pm01.floor_reset_geometry --work <twist-teacher-work> --output <clearance.json>`. In the training ranges, 2,300 of 2,624 sampled stationary starts penetrated the floor by more than 5 mm in the PM01 collision model. Restoring the clearance of the source pose removed those penetrations. `python -m pm01.prepare_floor_clearance --parent <twist-teacher-work> --output <new-work>` prepares the matched Isaac trial. For the specified training motions and phases, the sampler adjusts the base height after joint and orientation perturbations. It records the shift and checks the resulting geometry using root and joint states read back from PhysX. Evaluation uses the original unassisted SDK starts.

To check the physical effect on a fixed teacher, use `python -m pm01.floor_clearance_probe --work <twist-teacher-work> --corrected <clearance-trial> --output <paired.json>`. The 82 randomized training poses were identical within each pair except for vertical base translation. With SDK damping and 0 or 40 ms command delay, the Z-twist teacher held standing in 19/164 conditions before correction and 19/164 after correction. 0 conditions gained a hold and 0 lost one. This diagnostic measures the immediate change in initial state. The matched training trial evaluates whether the learned policy also changes. [Paired SDK trajectories and physical outcomes](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/pm01-reset-geometry-sdk-517419)

The clearance callback defaults to MuJoCo’s geometry-only mode before importing the collision model. For an explicit headless launch, use `MUJOCO_GL=disable python -m pm01.ppo` in the prepared training environment. This avoids loading the GLFW renderer into the Isaac Kit process. The startup failure and its CPU reproduction used CFFI Python 1.17.1 with native backend 2.1.1. [Headless import verification](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/pm01-clearance-launch-518654)

### Horizontal COM placement during a floor rise

The clearance-corrected teacher trained for 2,400 updates. The SIM applied 107,390 vertical reset corrections. Before correction, 94,163 starts placed collision geometry more than 5 mm below the ground. At the final checkpoint the teacher stood unassisted for two seconds in 33/684 original training conditions and 80/600 additional exercise conditions. The equal-update control held in 48/684 and 86/600. Neither teacher rose in the 108 held-out BONES or 72 older floor conditions at any of the four checkpoints. [Reset measurements and matched SDK outcomes](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/pm01-clearance-matched-518824)

Use `python -m pm01.floor_push_probe --foot-balance` with a floor panel, the matching SDK report, teacher and output path to replay both horizontal distances from the whole-body COM to the ankle link origins. Among failed starts with upper-body loading, 53 distinct training recordings contained at least three rising frames with RMS distance error above 4 cm. The held-out BONES replay had zero errors above 10 cm in 424 rising frames.

`python -m pm01.prepare_floor_placement --parent <clearance-teacher-work> --output <new-work>` prepares a matched training comparison. On low, rising training frames it scales the existing upward COM velocity reward by `1 / (1 + mean_squared_distance_error / (0.10 m)²)`. Distances come from the two named ankle link origins and mass-weighted link centers. Checkpoints record the affected frames, credit before and after scaling, and a PhysX readback. Evaluate both held-out groups from the original stationary starts with the same physical termination and two-second standing criteria.

To test where a learned rise breaks down, `python -m pm01.floor_ascent_entry` replays a training motion from rest partway through the initial pelvis ascent. It compares the later start to the original physical rollout at the same seed, SDK damping and command delay. With the clearance teacher, both starts held for two seconds after upper-body loading in 8/96 original training conditions. In the additional exercises there were 27/180 holds from the original start and 25/180 from the later start, with one gain and three losses. No recording gained a hold across both seeds and both delays. [Paired SDK measurements](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/pm01-clearance-ascent-entry-518824)

The horizontal placement reward affected 4,944,709 low, rising control frames. At 2,400 updates the teacher stood for two seconds in 31/684 original training conditions and 70/600 additional exercise conditions. The clearance control reached 33/684 and 80/600. Across all four checkpoints both teachers had zero rises on the 108 held-out BONES and 72 older floor conditions. The placement teacher did not qualify for SONIC distillation. [Matched outcomes and physical measurements](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/pm01-comfeet-matched-519834)

### Contact feedback during floor recovery

Replaying the SDK trajectories with `python -m pm01.floor_push_probe --contact-loads` showed that the region carrying the largest load switched during ascent in 66 distinct failed training recordings with upper-body support. To test whether the teacher can use that information, run `python -m pm01.prepare_floor_contact_state --parent <clearance-teacher-work> --output <new-work>`. This adds signed vertical normal forces on the left arm, right arm, left leg, right leg and trunk to the direct teacher. Each value is divided by robot weight and clipped to [−2, 2]. Internal contacts between regions count with opposite signs. The five new input weights start at zero for every hidden unit. Existing weights, optimizer moments, the learning-rate schedule and clearance teacher rewards carry over. The SDK evaluates this teacher with the same five inputs and unassisted starts. SONIC students retain their existing inputs.

The regional-load teacher observed trunk loads of at least 10% body weight on 466,420 of 58,982,400 training frames. None of its four checkpoints stood up from the held-out BONES or older floor starts. At 2,400 updates it held a stance for two seconds in 31/684 original training conditions and 82/600 additional exercise conditions. [Four-checkpoint SDK comparison](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/pm01-regional-matched-520863)

Two training-only SDK replays isolate control and contact geometry. `python -m pm01.floor_predictive_control --help` describes the short-horizon action correction. It reproduced the simulator's next state in 2,570 checks, gained zero standing holds and lost three across 32 paired conditions. `python -m pm01.floor_trunk_geometry --help` describes the geometry comparison with the frozen policy. Replacing the SDK trunk shapes with the training shapes reduced the number of trunk-loaded ticks from 2,452 to 1,256 on the original training panel and from 151 to 15 on the exercise panel. Two original recordings showed a change in both early load and tracking time. The number of two-second holds stayed at 5/130 and 13/100, respectively. [Control replay](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/pm01-floor-mpc-520863) · [Geometry replay](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/pm01-floor-trunk-520863)

`python -m pm01.prepare_floor_trunk --parent <regional-contact-work> --output <new-work>` prepares a teacher trial from the same initial weights, Adam state and training data. It copies the official SDK collision dimensions and offsets for the base, torso and head into the training URDF and reference collision model, and recomputes the support points on the labeled training clips. The training callback checks the four collision bounds in the live simulator. Evaluate in the original SDK at 600, 1,200, 1,800 and 2,400 updates. Use the same held-out group at both late checkpoints to decide on distillation.

In trial 521808, the teacher used two spherical and two box collision shapes measured from the live training stage. The torso carried at least 10% of body weight on 1,923,992 of 58,982,400 training control frames, up from 466,420 with the previous geometry. At 2,400 updates the teacher held standing for two seconds after a loaded upper-body rise in 27/684 original training conditions and 92/600 added exercise conditions. The held-out results were 0/108 on BONES and 0/72 on the older floor motions at all four checkpoints. The common SONIC controller remains 400798/500. [Matched teacher results](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/pm01-trunk-matched-521808)

To measure whether the physical starting pose or the requested rise limits recovery, run the following commands in the SDK evaluation environment. `PARENT` points to a completed SDK-trunk teacher trial and `PANEL` to its original paired motion manifest. `STUDY` and `NEW_WORK` are fresh output locations. The first two commands run on CPU.

```bash
python -m pm01.floor_pose_transfer --work "$PARENT" --original-panel "$PANEL" --output "$STUDY/trials.json"
python -m pm01.prepare_floor_pose_transfer --work "$PARENT" --trials "$STUDY/trials.json" --output "$STUDY/verified.json"
python -m pm01.prepare_floor_neighbor_teacher --parent "$PARENT" --study "$STUDY" --output "$NEW_WORK"
```

On 61 training recordings where the original command failed from a loaded floor start, the frozen teacher stood up and held for two seconds in all four SDK trials on 19 recordings when given a successful rise command from a different person. The physical initial state at full displacement was identical to each failed control. For the teacher trial, 31 intermediate starts from five donor recordings also passed four additional physical trials with new training seeds. The trial samples these offsets on half of eligible stationary donor resets and records realized joint changes, clipping, draw counts and PhysX readback. All held-out rollouts start from their original states and follow their original commands. [Paired starting poses and seed checks](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/pm01-floor-neighbor-521808)

For a separate explicit get-up command, `python -m pm01.floor_getup_command --help` describes the held-out evaluation. For each starting pose it chooses one of the six successful training commands using only initial joint angles and body gravity. Each rollout starts at exactly the original evaluation position, orientation and velocity. With the frozen 521808 teacher this yielded zero rises and zero two-second holds in 108 BONES and 72 older floor conditions. The median nearest-donor pose distance was 1.05 on the ten BONES windows and 0.54 on the four older windows. The corresponding median was 0.18 across the 31 training pairs with a verified intermediate start. These distances combine normalized joint angles and gravity direction. [Explicit get-up command results](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/pm01-getup-command-521808)

The neighboring-start teacher applied 4,334 pose changes in 8,714 eligible training resets. All 31 variants reached PhysX. At 600, 1,200, 1,800 and 2,400 updates it recorded zero unassisted two-second holds on both the 108 held-out BONES conditions and the 72 older floor conditions. Final holds on the two training panels were 21/684 and 80/600, compared with 27/684 and 92/600 for the original starts at equal experience. Teacher 549863 did not qualify for distillation. [Matched physical trials and reset counts](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/pm01-floor-neighbor-matched-549863)

Run `pm01.floor_tilt_probe` on a completed teacher work directory to measure pelvis rotation on the original training starts in the SDK. The comparison uses the derivative of the gravity direction in pelvis coordinates. In ten training recordings from six people, both teachers hit the orientation limit at both 0 and 40 ms. For each such rollout the measured rate in the requested direction was below half the reference rate on at least half of ten or more low-pose turning frames. The finite reward trial keeps the 521808 start distribution and common initialization. It adds direction- and speed-dependent credit on low floor frames with a changing reference tilt. [Paired training measurements](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/pm01-floor-tilt-rate-549863)

```bash
python -m pm01.floor_tilt_probe --work "$PARENT" --panel "$PANEL" --output "$STUDY/parent.json"
python -m pm01.floor_tilt_probe --work "$COMPARISON" --panel "$PANEL" --output "$STUDY/comparison.json"
python -m pm01.prepare_floor_tilt_teacher --parent "$PARENT" --parent-report "$STUDY/parent.json" \
  --comparison-report "$STUDY/comparison.json" --output "$NEW_WORK"
```

The tilt-rate teacher produced positive credit on 2,135,253 of 4,322,399 eligible training frames. At 600, 1,200, 1,800 and 2,400 updates it achieved zero unassisted rises on both existing validation panels (108 and 72 conditions). On the ten training windows with previously measured slow rotation, the final teacher still moved at less than half the reference rate on 290/362 eligible SDK ticks at 0 ms and 303/366 at 40 ms. The common SONIC checkpoint remains unchanged.

To prepare a data comparison, start from the matched SDK-trunk teacher. The commands below select original BONES side and safety rolls from training subjects, find a low contact followed by sustained standing, and test each stationary start with two controllers in SDK MuJoCo.

```bash
python -m pm01.lying_recovery_references --profile floor-roll-train --inventory "$INVENTORY" \
    --bones "$BONES" --output "$STUDY/recordings"
python -m pm01.floor_stand_handoff --plan "$STUDY/recordings/motions.json" --teacher "$PARENT/teacher/initial.pt" \
    --sonic "$COMMON_SONIC" --split train --seeds 0 321791 --controllers teacher sonic --output "$STUDY/loads.json"
python -m pm01.floor_roll_references --parent "$PARENT" --inventory "$INVENTORY" --panel "$STUDY/recordings/motions.json" \
    --loads "$STUDY/loads.json" --sonic "$COMMON_SONIC" --output "$STUDY/qualified.json"
python -m pm01.prepare_floor_roll_teacher --parent "$PARENT" --qualification "$STUDY/qualified.json" \
    --loads "$STUDY/loads.json" --output "$NEW_TEACHER"
```

Eight recordings from four training subjects passed the 30-degree low-pelvis turn, geometry and paired contact checks. Both initial controllers had zero unassisted rises in the 96 conditions on these eight recordings. The new recordings receive 1/16 of all training draws, divided equally among their subjects. The original floor exercise group supplies this probability. The four existing evaluation panels, optimizer initialization, control rate and physical success criteria are preserved.

Use `python -m pm01.floor_roll_velocity_probe --panel "$NEW_TEACHER/roll-panel.json" --stationary "$STATIONARY_REPORT" --teacher "$CHECKPOINT" --output "$STUDY/velocity.json"` to isolate the effect of entering these rolls with momentum. It replays each recorded stationary condition before restoring the reference base and joint velocities at the same pose. With SDK damping and 0/40 ms delay, mean tracking on 16 starts increased from 0.139 to 0.185 s for the initial teacher and from 0.145 to 0.241 s at 2,400 updates of the comparison teacher. Both controllers had zero rises under both starting conditions.

The roll-augmented teacher drew all eight new recordings and accumulated 1,071,967 control frames on them. At 600, 1,200, 1,800 and 2,400 updates it had zero rises on the new 96 training conditions and on the existing validation panels (108 BONES and 72 LAFAN conditions). At the last checkpoint it held standing for two seconds on 23/684 original training starts and 49/600 floor-exercise starts. The matched control held on 27/684 and 92/600. This teacher did not qualify for SONIC distillation.

To check how the simulator and joint drive respond to the same commands, capture the SDK's actual delayed angle targets and replay them with both the implicit PhysX drive and explicit torque PD. The policy interval is 20 ms in every case. The diagnostic includes only training clips, measures the first 200 ms of motion, and records the original first failure even if it occurs earlier. Use the same PM01 assets as the checkpoint when running the PhysX stages.

```bash
python -m pm01.floor_drive_trace --work "$ROLL_TEACHER" --original-panel "$ORIGINAL_PANEL" --output "$STUDY/sdk-trace.json"
for dt in 0.005 0.002; do
  python -m pm01.floor_drive_replay --trace "$STUDY/sdk-trace.json" --dt "$dt" --output "$STUDY/physx-$dt.json"
done
python -m pm01.floor_drive_comparison --trace "$STUDY/sdk-trace.json" \
  --replays "$STUDY/physx-0.005.json" "$STUDY/physx-0.002.json" --output "$STUDY/comparison.json"
```

For the SDK-only control, run `python -m pm01.floor_sdk_drive_replay --trace "$STUDY/sdk-trace.json" --output "$STUDY/sdk-step.json"`. With the original 2 ms physics interval this reproduced all 34 recorded trajectories. None of the 24 joint torque demands reached its actuator limit during those first 200 ms. Changing the SDK integration and explicit PD update interval to 5 ms gave median base orientation differences at 200 ms of 0.35° for the new rolls, 0.19° for other failed starts and 0.15° for successful starts.

#### Physical transitions into a floor rise

In the paired SDK/PhysX replay, the eight roll recordings had a median pelvis orientation difference of 1.32° at 100 ms and 4.17° at 200 ms with the original implicit 5 ms drive. At 200 ms the medians were 4.18° for explicit 5 ms, 4.23° for implicit 2 ms, and 4.19° for explicit 2 ms. None of the three changes met the source-level improvement criterion at both command delays. These are open-loop plant measurements. [Measured drive comparison](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/pm01-floor-drives-552519)

The explicit get-up experiment preserves the actual stationary start and runs the frozen direct teacher in the official SDK. On 61 training recordings the abrupt donor command held standing for two seconds under upper-body starting load in all four seed/delay combinations on 19 recordings. A one-second interpolated approach gained three recordings and lost thirteen, leaving nine. A 30-tick physical preview could choose a different command on fourteen individual trials. It increased loaded holds from 62 to 63 at 0 ms and from 47 to 50 at 40 ms. The same nineteen recordings still passed all four conditions. [Continuous approach](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/pm01-physical-floor-approach-20261214) · [Physical preview](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/pm01-sdk-floor-preview-20261214)

The two commands together supplied 22 distinct, physically successful training trajectories from 11 recipient people. All 22 initially failed the 1 mm training-geometry check after conversion. The right distal elbow and right hip overlapped on 21 trajectories. A sequence-wide projection adjusts the ten arm joints under joint, speed and self-contact constraints using OSQP. All 22 corrected references passed geometry. On the frozen teacher with two fresh seeds and both delays, five references from one person reproduced loaded rises and the full two-second hold within the starting-pose tolerances. The training-data gate requires two people. [Captured trajectories](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/pm01-sdk-rise-recordings-20261214) · [Arm correction and replay](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/pm01-sdk-floor-arm-clearance-20261214)

From the measured training pair study above, set `PARENT` to the corresponding direct-teacher workspace, `PAIRS` to its `floor_pose_transfer` trials JSON, and `OUT` to a fresh directory.

```bash
mkdir -p "$OUT"
python -m pm01.floor_approach_command --work "$PARENT" --study "$PAIRS" --output "$OUT/approach.json"
python -m pm01.floor_donor_preview --work "$PARENT" --study "$PAIRS" --output "$OUT/preview.json"
python -m pm01.floor_physical_references --work "$PARENT" --study "$PAIRS" --approach "$OUT/approach.json" --output "$OUT/captured"
python -m pm01.floor_physical_references --work "$PARENT" --study "$PAIRS" --approach "$OUT/approach.json" \
    --repair-control "$OUT/captured/audit.json" --output "$OUT/repaired"
python -m pm01.floor_achieved_teacher --work "$PARENT" --capture "$OUT/repaired/audit.json" --output "$OUT/teacher-heads"
```

The last command compares the joint commands elicited by the donor and achieved references on identical simulated states. Each fit updates the direct teacher's final affine layer using trajectories from other people. The evaluation excludes the scored person from both donor and recipient roles in the fit. Its scope is adaptation on the floor training corpus. General SONIC and held-out motion validation have separate evaluations.

Across the 22 training recordings, the paired experiment collected 6,474 action labels. In the 11 person-excluded fits, loaded two-second holds increased from 12/44 to 30/44 at 0 ms and from 12/44 to 19/44 at 40 ms. Five recordings from four people newly passed all four conditions. Three previously passing recordings lost that status, each first exceeding the pelvis orientation limit in at least one trial. The retention criterion therefore ruled out promotion. [Action pairs, fold weights and closed-loop results](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/pm01-floor-achieved-command-teacher-20261214)

The repeated losses occurred during the rise, after the upper body unloaded and before the standing hold. A five-tick contact handoff to the original teacher improved three recordings across the four conditions and lost one. With 44 trials per delay, it held standing on 22 at 0 ms and 19 at 40 ms. This missed the preservation requirement.

The motor demonstration experiment records the joint commands that actually produced each rise, together with the achieved-reference observation at that same physical state. Replaying the measured command correction on top of the teacher's current feedback passed 44/44 training trials at 0 ms and 19/44 at 40 ms. Nine recordings from five people passed all four conditions. These recording-specific commands provide 2,647 supervised training frames. Held-out evaluation uses ordinary policy feedback.

```bash
python -m pm01.floor_load_handoff --work "$PARENT" --capture "$OUT/repaired/audit.json" --fitted "$OUT/teacher-heads" --output "$OUT/handoff.json"
python -m pm01.floor_motor_demonstrations --work "$PARENT" --capture "$OUT/repaired/audit.json" --output "$OUT/motors"
python -m pm01.floor_demo_dataset --audit-path "$OUT/motors/audit.json" --capture-path "$OUT/repaired/audit.json" --teacher-path "$PARENT/teacher/last.pt" --output "$NEXT/demonstrations"
```

For a matched direct-teacher PPO run in a fresh `PM01_WORK=$NEXT`, use the control's initial policy, critic, Adam and scheduler state. Set `trainer._target_` in the run configuration to `pm01.floor_demo_ppo.FloorDemoTrainer`. Store `{"frames_per_source":8,"weight":0.10,"seed":552520}` in `$NEXT/demo-loss.json`. Each PPO minibatch also samples eight frames from every qualified recording using a separate generator. The supervised target uses the teacher's ordinary action normalization. Deployment needs only the policy checkpoint. Compare unassisted, body-load-verified rises and two seconds of standing on the same held-out panel at both 1,800 and 2,400 updates. The shared SONIC reference remains 400798/500.

The teacher trained with these nine demonstrations held standing in all 18 trials at each of 0, 20 and 40 ms on the nine achieved references with SDK damping. The earlier teacher held in 8, 9 and 7 trials, respectively. Both teachers scored zero upper-body-loaded holds on the unseen BONES floor panel and on the older LAFAN floor panel at all four checkpoints. In the final SDK-damping replays every first failure from a floor start occurred below 30 cm of pelvis height. [Matched PPO and unassisted SDK results](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/pm01-physical-demo-sdk-552729)

For an explicit get-up request we evaluated the nine achieved trajectories as alternative commands. The 47 recipient recordings came from 15 training people outside both sides of the original demonstrations. Across 94 trials per delay, the original reference produced 12 loaded holds at both 0 and 40 ms. Checking 0.6 seconds of the original command first and then trying nearby examples yielded 18 and 16. Ordering commands by results on three *other* training people yielded 44 and 38. The latter gained 13 recordings across all four trials and lost one previously successful recording. Both rules missed their separate validation gates. The person-exclusion applies to command selection within the training corpus. [Command decisions and physical rollouts](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/pm01-achieved-rise-bank-20261214)

A separate training-only scan found at least one fixed example that worked under both delays and both initializations on 25 of the 47 recipient recordings. For the 20 with an inconsistent native rise, we recorded the simulated get-up, converted the resulting motion to a reference and checked the paired motor commands again on two fresh starts. Nineteen recordings from ten additional people passed the geometry, starting-pose and four loaded-hold checks. They supply 5,651 frames for training. [New achieved references and motor demonstrations](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/pm01-transfer-rise-demonstrations-20261214)

To reproduce this comparison, set `TRAINED` to the completed direct-teacher run with its nine-example manifest and SDK audit, `CONTROL` to the teacher that supplied its original action labels, and `FLOOR_PANEL` to the audited BONES panel. The commands below use the repaired capture and motor audit from the preceding example.

```bash
python -m pm01.floor_demonstrated_commands --work "$TRAINED" --control-work "$CONTROL" --original-panel "$FLOOR_PANEL" --capture "$OUT/repaired/audit.json" --motor-audit "$OUT/motors/audit.json" --output "$OUT/bank.json"
python -m pm01.floor_command_policy --work "$TRAINED" --control-work "$CONTROL" --matrix "$OUT/bank.json" --capture "$OUT/repaired/audit.json" --motor-audit "$OUT/motors/audit.json" --output "$OUT/person-excluded.json"
python -m pm01.floor_transfer_examples --work "$TRAINED" --matrix "$OUT/bank.json" --capture "$OUT/repaired/audit.json" --motor-audit "$OUT/motors/audit.json" --output "$OUT/additional"
python -m pm01.floor_demo_dataset --audit-path "$OUT/additional/audit.json" --capture-path "$OUT/additional/capture.json" --teacher-path "$TRAINED/teacher/last.pt" --output "$NEXT/transfer_demonstrations"
```

The matched data-expansion run uses the same initial checkpoint as the nine-example run. Keep the original `demonstrations` directory and use `{"frames_per_source":4,"weight":0.10,"seed":552520,"extra_frames_per_batch":36,"extra_seed":552729}` in `demo-loss.json`. Each PPO minibatch receives 36 original frames and 36 frames from the additional recordings. The extra sampler draws a recording uniformly before drawing its frame. Checkpoint receipts store the observed counts per recording and the MSE for each group. SDK tests use ordinary policy feedback on both sets and retain the original held-out floor panels for model selection.

The matched 36+36 action-supervision trial delivered 1,728,000 samples per cohort. With ordinary feedback in the SDK, the nine original physical rises held for two seconds in 18/18, 18/18 and 14/18 cases at 0, 20 and 40 ms. Adding the new people improved the 40 ms result on their training references from 17/38 to 29/38. Neither teacher produced an upper-body-loaded two-second hold on either held-out floor panel at any of the four checkpoints. [Matched SDK results](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/pm01-transfer-demo-sdk-553954)

To train with the achieved trajectories as motion commands during PPO, prepare a fresh teacher directory from the matched supervision run. The preparation splits each participating raw motion's draw probability equally with its physical replay, preserves the original examples and action supervision, and builds contact, center-of-mass and stationary-clearance tables for the longer references. The two raw held-out SDK panels and their physical termination conditions remain the criteria for distillation.

```bash
python -m pm01.prepare_achieved_rollouts --parent "$MIXED" \
  --original-capture "$OUT/repaired/audit.json" --original-audit "$OUT/motors/audit.json" \
  --extra-capture "$OUT/additional/capture.json" --extra-audit "$OUT/additional/audit.json" \
  --output "$NEXT_ROLLOUT"
```

In the paired rollout run, the teacher received 1,139,486 control frames on the nine original achieved rises and 2,644,530 on the nineteen additional rises. On the additional **training** references, ordinary feedback held standing on 36/38, 35/38 and 30/38 SDK cases at 0, 20 and 40 ms. The matched teacher scored 22/38, 26/38 and 29/38. On the raw held-out BONES and older floor panels both teachers scored zero loaded two-second holds at all four checkpoints. The final paired-rollout teacher crossed its first limit below 0.30 m pelvis height on all 60 BONES and 18 older SDK-damping floor starts. [SDK results](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/pm01-achieved-roll-sdk-555331)

The native-command experiment replays each recorded motor command from its original physical start while providing the original retargeted motion to the teacher. It keeps the action labels from the continuous prefix before the first tracking failure. The correction acts in the first 25 control ticks while the measured pelvis is below 0.45 m. Each fit excludes the evaluation person's recipient and donor recordings. The underlying PPO teacher has already trained on these motions. The SDK evaluates each fold on both the original raw commands and the achieved commands at two delays and two perturbed starts.

```bash
python -m pm01.floor_native_command_prefix --work "$NEXT_ROLLOUT" \
  --original-audit "$OUT/motors/audit.json" --extra-audit "$OUT/additional/audit.json" \
  --output "$OUT/native-command-prefix"
```

Across 28 paired training recordings, 465 measured startup actions met the original tracking limits. The additional fits left out one of 15 people at a time. Neither the baseline nor the fitted teacher achieved a loaded two-second hold on the native commands in any of the 56 cases at each delay. On the achieved commands, holds fell from 54/56 to 10/56 at 0 ms and from 46/56 to 17/56 at 40 ms. The prefix correction was rejected before held-out validation. [Physical cases and fitted weights](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/pm01-native-command-prefix-555331)

To look for motor demonstrations that satisfy the original motion timing, use the six-recording SDK search below. It reproduces each stored raw baseline, then applies bounded joint-angle pulses around the first physical tracking failure. The teacher retains feedback during the search and controls the final two-second hold on its own. Each recording's offsets are fixed before replay at 0 and 40 ms from two additional initial states. These checks measure repeatability on training recordings. Two newly qualified people are required to collect candidate demonstrations.

```bash
python -m pm01.floor_native_trajectory_search --work "$NEXT_ROLLOUT" \
  --prefix "$OUT/native-command-prefix" --deep-panel "$FLOOR_TRAINING_PANEL" \
  --output "$OUT/native-trajectory-search"
```

Across six native training recordings, 1,870 simulated proposals improved first-failure time from a stationary start on five. The two deep starts still breached the pelvis orientation limit at heights of 0.15 and 0.09 m. The other four first breached distal height or foot position. None achieved loaded standing for two seconds. Fixed offsets and ordinary feedback each scored 0/12 at both 0 and 40 ms from perturbed starts. The collection gate closed. [SDK traces and offsets](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/pm01-native-trajectory-search-555331)

`pm01.floor_reference_phase` tests whether a previously achieved rise can supply the teacher's input while the requested motion keeps its own clock. It excludes the requested person's recordings throughout the donor chain. It compares the original command with the same donor played on a linear clock and on a clock matched to the requested poses. This offline procedure uses the whole requested motion. The SDK records the first original tracking failure and separately measures physical standing through a two-second hold even after a tracking failure.

```bash
python -m pm01.floor_reference_phase --work "$NEXT_ROLLOUT" \
  --prior "$OUT/native-trajectory-search" --prefix "$OUT/native-command-prefix" \
  --original-capture "$OUT/repaired/audit.json" --added-capture "$OUT/additional/capture.json" \
  --output "$OUT/floor-reference-phase"
```

On six training people, the original command gave zero functional holds across 12 cases at each delay. Linear playback gave 6/12 at 0 ms and 4/12 at 40 ms. Two people gained holds on all four repeats. Phase-aligned playback gave 4/12 and 2/12 and lost successes on one person. All three methods scored zero when standing also required uninterrupted tracking of the original motion. Only linear playback qualified for separate validation as a get-up command. These results use the direct teacher. [SDK case records](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/pm01-floor-phase-555331)

`pm01.floor_linear_validation` repeats all six training donor selections before evaluating that fixed command. It reports physical holds by validation group, recording, person and delay. Overlapping windows from one recording count once toward the recording criterion. Generate the exercise panel with the existing `floor-exercise-validation` profile and include every geometry-passing window.

```bash
python -m pm01.lying_recovery_references --profile floor-exercise-validation \
  --inventory "$INVENTORY" --bones "$BONES" --output "$OUT/exercise-validation"
python -m pm01.floor_linear_validation --work "$NEXT_ROLLOUT" --training "$OUT/floor-reference-phase" \
  --search "$OUT/native-trajectory-search" --bones "$BONES_LYING_PANEL" --lafan "$LAFAN_FLOOR_PANEL" \
  --exercise "$OUT/exercise-validation/motions.json" --output "$OUT/linear-getup-validation"
```

On 20 validation windows from eight recordings and three people, the teacher reproduced the six training donor choices and the 14 archived native controls. On the new BONES exercise participant, functional holds changed from 2/12 to 9/12 at 0 ms and from 6/12 to 4/12 at 40 ms. One elbow-start window gained a hold in all four conditions. Four previous successes were lost at 40 ms across two windows of a single recording. Both commands scored 0/20 per delay on the separate BONES lying participant and 0/8 per delay on the older LAFAN floor recording. The functional command missed the two-person replication and retention criteria. The ordinary SONIC checkpoint remains 400798/500. [Validation cases and screening records](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/pm01-linear-getup-validation-555331)

To diagnose the 40 ms losses, replay the commands already in the physical drive queue on a copy of the current SDK state. Compare the teacher on the raw input, the ordinary linear get-up, a reference advanced to the application tick, and the advanced reference with application-time feedback. The SDK checks each predicted state when the physical robot reaches that tick. The 30 training recordings and unchanged zero-delay cases provide the comparison. This procedure uses privileged simulator state.

```bash
python -m pm01.floor_queue_feedback --work "$NEXT_ROLLOUT" --training "$OUT/floor-reference-phase" \
  --search "$OUT/native-trajectory-search" --review "$OUT/linear-getup-validation" \
  --output "$OUT/floor-queue-feedback"
```

On 30 training recordings, 15,954 predictions of the state two control ticks ahead matched the measured SDK state exactly. At 40 ms the ordinary raw command held standing on 2/60 cases, linear donor playback on 27/60, reference lead on 23/60 and application-time feedback on 32/60. Application-time feedback gained four recordings across three people but lost four control successes. None of the 60 delayed trials per method completed both original-clock tracking and the hold. Neither delay treatment advanced to new-person validation. [Per-recording trials and state checks](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/pm01-floor-queue-555331)

For an offline get-up request, `floor_task_rehearsal` tests the native command and up to four cross-person donor commands on separate simulated starts. It requires the complete physical rise and hold on three planning poses. All command choices are locked before paired scoring on four other starts. The per-recording decisions include planning time and the attempts that ruled out earlier options.

```bash
python -m pm01.floor_task_rehearsal --work "$NEXT_ROLLOUT" \
  --queue-study "$OUT/floor-queue-feedback" --output "$OUT/floor-task-rehearsal"
```

On the 30 training recordings, zero-delay rehearsal produced a loaded rise and two seconds of standing in 56/60 archived and 55/60 fresh starts. The first-ranked linear reference achieved 37/60 and 33/60. Ten recordings from seven people improved on both pairs, and every earlier success was retained. At 40 ms rehearsal achieved 52/60 on each pair and lost four paired control successes in each. Original-clock tracking followed by a hold scored zero in all arms. [Paired training results](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/pm01-floor-rehearsal-555331)

The separate-person evaluation uses the qualified zero-delay teacher command. It extracts supported starts from original validation recordings, excludes all previously used get-up evaluation people and teacher training people, and retains every window that passes geometry checks. It freezes command choices before scoring four fresh reset perturbations. Results include the denominator of original sources, people, and windows.

```bash
python -m pm01.fresh_floor_geometry --work "$NEXT_ROLLOUT" --rehearsal "$OUT/floor-task-rehearsal" \
  --previous "$OUT/linear-getup-validation" --catalog "$CATALOG" --bones "$BONES_ROOT" \
  --output "$OUT/floor-rehearsal-validation/geometry"
python -m pm01.floor_rehearsal_validation --work "$NEXT_ROLLOUT" --rehearsal "$OUT/floor-task-rehearsal" \
  --previous "$OUT/linear-getup-validation" --catalog "$CATALOG" \
  --panel "$OUT/floor-rehearsal-validation/geometry/motions.json" --output "$OUT/floor-rehearsal-validation"
```

In the zero-delay get-up validation, the 39 source recordings from nine people yielded 28 qualifying windows from 14 recordings and three people. Each of the five commands had zero loaded rises with two seconds of standing in 112 scored starts. In the planned arm the robot began on the floor in 110 starts, and none reached standing at the end of the source motion. The teacher did not qualify for distillation. [Window-level physical results](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/pm01-floor-rehearsal-validation-555331)

The following simulation fits a shared joint correction to the frozen teacher on stationary training rolls. It uses measured body tilt and floor loads under the arms and feet. Selection uses the physical rise, foot loading and standing at the end of the source. Raw reference tracking is measured separately. One training person and two perturbed starts are reserved until the fitted weights are locked.

```bash
python -m pm01.roll_righting_feedback --work "$NEXT_ROLLOUT" --panel "$ROLL_PANEL" \
  --output "$OUT/roll-righting-feedback"
```

In the stationary roll experiment, contact-conditioned feedback raised mean terminal pelvis height from 0.097 to 0.181 m. The body remained nearly horizontal and neither controller reached an upright, feet-only tick during the hold in any of the 16 scored starts. A416, the person excluded from fitting, had zero holds in two starts. [Stage measurements and fitted controller](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/pm01-roll-righting-feedback-555331)

To evaluate a two-stage get-up in the SDK, use the knee SONIC checkpoint and its matching training report. The experiment first replays the successful knee commands from their own poses. For roll starts it learns two joint waypoints that move the simulated robot for 1.5 seconds before the knee command starts. The body, motor state and observation history continue through the switch. Results include the state at handoff, the hold after the knee command and the hold on the original roll clock.

```bash
python -m pm01.roll_to_knee --roll-panel "$ROLL_PANEL" --knee-panel "$KNEE_TRAIN_PANEL" \
  --archive "$KNEE_TRAIN_SDK_REPORT" --checkpoint "$KNEE_SONIC" --output "$OUT/roll-to-knee-preparation"
```

The six knee commands reproduced a two-second stand in all 12 starts from their recorded knee poses. On 16 stationary roll starts, direct knee commands, straight preparation and the learned waypoints each produced zero stands. At the learned handoff the mean pelvis height was 0.201 m and the mean vertical component of its up axis was 0.080. [Paired roll and knee results](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/pm01-roll-to-knee-501875)

To search for an intermediate support transition, branch the official SDK motor simulation for five successive 0.3 s segments. The search retains different floor load patterns and replays each finalist continuously into the same knee controller. It builds a library on three training people. Pose-based assignment is fixed before fitting and the fourth person enters scoring only. The output separates physical holds after the dedicated knee command from tracking and holding on the original roll timeline.

```bash
python -m pm01.roll_support_search --parent "$OUT/roll-to-knee-preparation" --roll-panel "$ROLL_PANEL" \
  --knee-panel "$KNEE_TRAIN_PANEL" --checkpoint "$KNEE_SONIC" --output "$OUT/roll-support-search"
```

On the same 16 training evaluation starts, the search increased the mean vertical component of the pelvis up axis at handoff from 0.080 to 0.402. Mean base speed at the switch increased from 0.236 to 0.511 m/s. For A416, excluded from search, the up component decreased from 0.062 to −0.331 and the trunk and arms still carried floor load in both starts. The dedicated two-second stand and the original-clock tracking-and-stand each scored 0/16. The 0 ms mode did not qualify for evaluation on other people. [Physical rollouts and paired scores](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/pm01-roll-support-search-501875)

In the 12 successful knee controls, the starting pelvis averaged 0.429 m high with an up-axis vertical component of 0.948. In the 16 roll handoffs these values were 0.222 m and 0.402. At the switch the arms carried at least 10% of body weight in 10 of 16 roll starts, compared with zero of 12 at the knee resets. All 12 knee resets started at zero base speed.

The post-handoff curriculum keeps the searched motor preparation and knee reference fixed. It trains a bounded feedback correction for the knee policy on three training people. The first stages physically drive a robot from a demonstrated knee pose through 15 or 45 ticks of motor commands. The final stages start from the actual roll poses and preserve the full 75-tick preparation. The evaluation replays the 12 original knee controls and the 16 paired roll starts. Only the latter measure roll recovery. The pelvis, joint velocities, floor loads and policy history carry through the switch.

```bash
python -m pm01.knee_disturbance_curriculum --search "$OUT/roll-support-search" \
  --preparation "$OUT/roll-to-knee-preparation" --roll-panel "$ROLL_PANEL" \
  --knee-panel "$KNEE_TRAIN_PANEL" --checkpoint "$KNEE_SONIC" --output "$OUT/knee-disturbance-curriculum"
```

#### Training an explicit stand-up teacher in the official SDK

The post-handoff correction preserved all 12 original knee starts. It operated for 1,592 control ticks across the 16 paired roll starts, yet none led to two seconds of standing. This motivates training the motor policy from the first tick of a loaded roll. This experiment runs entirely in simulation. The resulting teacher has its own explicit get-up command. [Paired knee and roll results](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/pm01-knee-disturbance-501875)

With the SDK and motion assets configured as for the floor probes, run the following in a fresh output directory. The preparer replays the original knee controller, reads verified motor demonstrations, excludes reserved people and checks the parallel stepping code against the serial SDK. It requires the MuJoCo Python package with headers and a C++17 compiler with OpenMP. Each robot has its own MuJoCo state.

```bash
python -m pm01.prepare_sdk_getup --output "$RUN" \
  --roll-panel "$ROLL_PANEL" --knee-panel "$KNEE_PANEL" \
  --knee-controls "$PREPARATION/knee-controls.json" \
  --checkpoint "$KNEE_SONIC" --demo-audit "$DEMONSTRATION_AUDIT"
python -m pm01.train_sdk_getup --work "$RUN" --device cuda \
  --envs 128 --rollout 32 --updates 1600 --bc-steps 1500 --threads 24 --publish
python -m pm01.eval_sdk_getup --work "$RUN" \
  --roll-panel "$ROLL_PANEL" --knee-panel "$KNEE_PANEL" \
  --preparation "$PREPARATION" --curriculum "$POST_HANDOFF_CURRICULUM"
```

The actor observes the robot and commands its 24 joints at 50 Hz. It learns first from physically successful motor demonstrations, then from PPO with independent 500 Hz simulation per environment. The training metrics count actual control frames from roll, knee and demonstration starts. Checkpoint selection uses three training roll recordings and six positive knee recordings. After selection the serial SDK evaluates eight roll recordings at two paired starts, including A416, who was excluded from fitting. The score records original motion tracking, loaded standing for two seconds and preservation of the knee controls separately. These measurements cover zero command delay. A separate-person confirmation is warranted only if gains repeat at both starts for at least two people including A416, all twelve knee controls stand and every previous roll success is preserved.

In the first direct SDK trial, 8 of the 16 paired rolls reached the standing criterion by the source boundary. All 16 exceeded the 0.20 m horizontal displacement limit over the subsequent two seconds (median 0.73 m). Two stayed upright on foot support for all 100 ticks. No roll passed the full hold, and the direct teacher preserved 0/12 original knee holds. The separate knee SONIC command had passed all 12. [Matched SDK measurements](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/pm01-direct-getup-sdk-review-558183)

To compare more training with explicit braking after standing, give each arm its own work directory containing the same prepared dataset. Start both from the trained teacher checkpoint and use the same PPO budget. The braking arm adds the body-frame components of the measured horizontal velocity and rewards slowing down on upright foot support. New input columns start at zero in the actor, critic and Adam moments. Both arms continue the previous optimizer and start fresh physical episodes with the same seed.

```bash
python -m pm01.train_sdk_getup --work "$DURATION" --resume-checkpoint "$PARENT" \
  --bc-steps 0 --updates 3200 --publish
python -m pm01.train_sdk_getup --work "$BRAKING" --resume-checkpoint "$PARENT" \
  --bc-steps 0 --updates 3200 --braking --publish
```

Use `--fit-only` with the SDK evaluator on both runs. Choose the arm using the recorded checkpoint ranks before running `--paired-only` on that arm. Each score includes the physical recovery boundary, two seconds of foot support, horizontal drift, and tracking on the original motion clock.

Both continuation runs reached 3,200 additional updates. Their best fitting ranks tied. The preregistered tie decision selected the duration arm at 1,200 additional updates. It reached standing at the boundary in 5/16 paired roll trials. Four passed the two-second posture and displacement criteria, and two also had sufficient measured initial load on the target body regions. Neither start for A416 passed. The original knee panel scored 3/12. Neither final checkpoint held standing on any of the three fitting rolls. [Matched checkpoint and physical evaluation](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/pm01-sdk-getup-braking-review-558333)

The next reset experiment broadens the contact configurations experienced by the 80-input teacher. In the official SDK it measures stationary starts at the first frame and at four subsequent 100 ms offsets in each eligible training window. Each accepted region carries at least 10% of body weight in the nominal start and in at least one of two perturbed starts. It keeps one pose per original recording and draws first by region, then by person and recording. The prepared panel contains 73 recordings from 23 training people. Three recordings supply shoulder starts, 12 hip or torso, 17 chest and 41 elbow. All four paired roll-panel people were excluded from the extra bank.

```bash
python -m pm01.sdk_getup_starts --panel "$TRAIN_FLOOR_PANEL" \
  --roll-panel "$ROLL_PANEL" --dataset "$RUN/dataset.json" --output "$BANK"
python -m pm01.train_sdk_getup --work "$RUN" --resume-checkpoint "$PARENT" \
  --bc-steps 0 --updates 3200 --floor-starts "$BANK" --publish
```

For the teacher with bilateral contact input, recover the signed vertical loads from the SDK demonstrations and pass them to training.

```bash
python -m pm01.sdk_getup_contact_demos --dataset "$RUN" --knee-panel "$KNEE_PANEL" \
  --knee-checkpoint "$KNEE_CHECKPOINT" --output "$CONTACT_DEMOS"
python -m pm01.train_sdk_getup --work "$RUN" --resume-checkpoint "$PARENT" \
  --bc-steps 0 --updates 3200 --floor-starts "$BANK" --contact-demos "$CONTACT_DEMOS" --publish
```

To investigate an interruption, `--diagnostic-updates 600 630 640` saves policy, critic, Adam and progress at the requested updates. Extra snapshots go under `diagnostics/`. Updates that coincide with a regular checkpoint use its usual location. The standard selection panel uses the checkpoint list in `complete.json`, which the trainer writes after the scheduled updates finish.

For a collision-engine comparison, `--training-collision libccd` selects MuJoCo’s libccd backend for PPO rollouts. The serial SDK evaluator loads the original model settings. After a weights-and-Adam restart, `--checkpoint-updates` accepts local update numbers so that probes can be aligned by cumulative experience. Episode state and random-number streams start anew on a weights-and-Adam restart.


Half of the ordinary roll draws use the extra bank. The original sampling stream still determines episode type, perturbations, and knee and demonstration starts. At each checkpoint, the trainer saves per-record reset and frame counts and measures arm or trunk loading during each episode’s first six control ticks. The paired assessment also tracks whether the two loaded roll successes of the earlier duration checkpoint were retained.

In run 558883 the bilateral-load teacher reached standing at the boundary on 13 of 16 roll starts in the official SDK. Eleven passed both the initial load criterion and the two-second standing hold. None tracked the original motion through the hold. The same checkpoint passed 11 of 12 original knee starts and one of the two A416 starts. These are previously measured conditions at zero command delay. [SDK measurements and checkpoint comparison](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/pm01-sdk-libccd-review-558883)

To test whether a backup can recover a failed rise, supply the three teacher run directories in the order shown. The planner starts with the bilateral teacher. Every 50 control ticks it simulates four joint perturbations per teacher from the current physical state and last applied command. It switches only when a backup keeps more simulated starts standing within the displacement limit. The evaluator records planning time and replays each fixed controller on all 28 starts.

```bash
python -m pm01.sdk_getup_feedback \
  --teachers "$BILATERAL_RUN" "$LOADED_STARTS_RUN" "$DURATION_RUN" \
  --previous-preview "$SUPPORT_PREVIEW" --roll-panel "$ROLL_PANEL" \
  --knee-panel "$KNEE_PANEL" --work "$FEEDBACK_RUN"
```

The repeated three-teacher preview retained the loaded two-second hold on both A416 starts in the official SDK. Across all starts it held 9 of 16 rolls and 9 of 12 knees. Four previously successful rolls were lost. The median planning call took 0.92 seconds. [Paired SDK results](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/pm01-sdk-getup-feedback-558883)

To train a single get-up teacher with both regional loads and measured horizontal speed, add `--contact-velocity` to the bilateral contact training command. The SDK projects horizontal root velocity onto the three pelvis axes. The same projection is used on demonstrations, PPO rollouts and serial evaluation. Resuming from an 85-input bilateral teacher initializes the three new actor and critic columns and their Adam moments to zero. This option uses the existing posture reward.

### Choosing a recovery controller in the SDK

The direct get-up teachers execute a dedicated command at zero delay. Success requires a physical rise and a two-second foot-supported hold. A roll must also show at least 10% of body weight on a qualifying region at the start. The evaluator separately checks tracking through the original motion timeline.

The [single-teacher imitation experiment](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/pm01-sdk-getup-success-imitation-559291) collected 126 successful demonstrations and another 126 trajectories under the partially trained actor. Both sets contained 27,811 control frames. On the 36 training perturbations, the original bilateral teacher held 4/12 rolls and 19/24 knees. After 600 updates the counts were 4/12 and 6/24, so the initial weights were retained. On the previously measured starts, the original and final actors held 11/16 and 5/16 rolls respectively. Neither actor tracked any of the 16 original roll timelines through the hold.

Use the four frozen run directories in the order below and the completed imitation run as the source of the comparison records. The assignment file is the training preparation plan containing the designated knee reference for each roll. Each output directory must be new.

```bash
python -m pm01.sdk_getup_routing \
  --teachers "$BILATERAL_RUN" "$LOADED_STARTS_RUN" "$DURATION_RUN" "$CONTACT_VELOCITY_RUN" \
  --assignment "$PREPARATION/plan.json" --roll-panel "$ROLL_PANEL" --knee-panel "$KNEE_PANEL" \
  --parent "$IMITATION_RUN" --work "$ROUTING_RUN"
```

The planner uses four seconds of forward dynamics per controller. It ranks the final uninterrupted interval of stable foot support with limited horizontal displacement. It commits to one feedback controller before scoring and never supplies the original reference clock to the planner. The nominal forecast has access to the simulator state and dynamics. A second forecast rounds the measured joint angles to 0.001 radian and leaves the physical starting state untouched. Compare both branches in `audit.json`, check planning time in `routes.json`, and inspect the individual controls in `cases.json`. These measurements concern a simulator with a known model. They do not establish real-time control, performance on new people or the capabilities of the common SONIC policy.

The [four-controller SDK comparison](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/pm01-sdk-getup-model-routing-559291) improved the knee hold from 11/12 to 12/12 but reduced loaded roll holds from 11/16 to 9/16. Three of the five previously successful roll starts that regressed still held for two seconds but lacked qualifying upper-body loading at the peak early contact. One lost the initial non-foot support and another fell out of the stable stance. Rounding joint angles to 0.001 radian changed the selected controller in 9 of the 28 known starts and reduced loaded holds to 5/16. Choosing among all four controllers took a median of 705 ms.

To test a fallback, keep the bilateral teacher whenever it forecasts a stable finish for the last 25 ticks. Only forecast the three alternatives when that check fails. The comparison runner also measures the original four-controller rule after committing the fallback choice.

```bash
python -m pm01.sdk_getup_fallback \
  --teachers "$BILATERAL_RUN" "$LOADED_STARTS_RUN" "$DURATION_RUN" "$CONTACT_VELOCITY_RUN" \
  --assignment "$PREPARATION/plan.json" --roll-panel "$ROLL_PANEL" --knee-panel "$KNEE_PANEL" \
  --parent "$ROUTING_RUN" --work "$FALLBACK_RUN"
```

The 64 previous starts informed the design. Their saved forecasts and physical outcomes appear under `history`. The `fresh` comparison uses eight new perturbations of each of the same 14 training motions. It locks all 112 decisions before executing any chosen controller. Identical controller choices share a single physical trajectory per start. Passing permits a separate check on other people. The exact-state planner benefits from knowing the simulated dynamics and makes no latency guarantee.

The [primary-first comparison](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/pm01-sdk-getup-primary-fallback-559291)
held a loaded rise for two seconds on 45/64 roll starts, up from 27/64 with the primary
alone. Strict knee holds rose from 36/48 to 43/48. All 112 starts came from training
recordings. No roll followed the original motion through the hold. Rounding joint
angles to 0.001 rad changed 46 choices and reduced loaded roll holds to 28/64.
The nominal decision took a median 185 ms, up to 2.6 seconds. These measurements
apply to a dedicated, zero-delay SDK command with an exact state snapshot.

### Check explicit recovery on different people

Use the public BONES-SEED v004 metadata, the matching G1 extraction and the same
four frozen SDK teachers as above. Set `PM01_WORK` to the prepared PM01 asset
directory. The catalog generator keeps mirrors and all recordings of one person
in the same split. The inventory reads only eligible validation motions. It excludes
the six people from previous floor evaluations and uses source pelvis height to
find potential rises, regardless of motion name.

```bash
python -m pm01.bones_catalog --metadata "$METADATA/seed_metadata_v004.csv" \
  --bones "$BONES" --output "$OUT/catalog.json"
python -m pm01.sdk_getup_geometry --catalog "$OUT/catalog.json" \
  --bones "$BONES" --scan "$OUT/height-scan.json"
python -m pm01.sdk_getup_geometry --catalog "$OUT/catalog.json" \
  --bones "$BONES" --scan "$OUT/height-scan.json" --output "$OUT/geometry" --workers 2
python -m pm01.sdk_getup_validation \
  --teachers "$BILATERAL_RUN" "$LOADED_STARTS_RUN" "$DURATION_RUN" "$CONTACT_VELOCITY_RUN" \
  --parent "$FALLBACK_RUN" --catalog "$OUT/catalog.json" \
  --panel "$OUT/geometry/motions.json" --work "$OUT/validation"
```

The geometry stage retains at most one window per source recording. It records an
infeasible IK solve as `ik_no_solution`. Other solver errors stop the run. An interrupted
geometry build keeps completed records in `geometry.partial/receipts`. Repeat the same
build to reuse those records after the model, code and motion hashes pass verification.
The SDK then
measures actual support, rise and two seconds of standing for two perturbations per
window. Inspect `validation/audit.json` for upper-body and knee groups, losses against
the primary and original-timeline tracking. A seated rise cannot establish recovery
from every prone or supine pose. This validation requires the trained dedicated teachers.

### Run the dedicated SDK get-up command

Use this mode for a low, stationary start in the official serial simulator with
zero command delay. It selects a controller once at the start. It leaves the
normal SONIC controller and the explicit knee controller unchanged.

In a [validation on different people](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/pm01-sdk-getup-fallback-geometry-recovery-559291),
76 recordings from 13 people each supplied two starts. We selected the windows
by geometry before any rollout. Actual early support can differ from geometry.

| Measure | Main actor alone | Main actor with backups |
| --- | ---: | ---: |
| Upper-body group, measured load and two seconds standing | 36/94 | 54/94 |
| Same group, two seconds standing regardless of initial upper-body load | 42/94 | 65/94 |
| Knee group, two seconds standing | 23/58 | 33/58 |
| Followed the original reference through the hold | 0/152 | 0/152 |

The planner retained every previous success on the two primary measures.
Five people had an upper-body recording with both starts successful. Of the
47 upper-body recordings, 43 were named seated motions. They account for
52 of the 54 successful starts with measured load. General recovery from
lying down remains unverified. The median choice took 208 ms and the slowest
took 1.53 s. Run the forecast with the simulated clock paused. Do not use
this timing for real-time control.

With access to the project's [inference bundle](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/pm01-sdk-getup-command-20261215),
download just the four actors. Leave `PM01_WORK` set to the prepared SDK work
directory. There is no need for the original training directories at inference.

```bash
python - <<'PY'
import hashlib
from pathlib import Path
import wandb

run = wandb.Api().run("obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/pm01-sdk-getup-command-20261215")
with run.file("getup.pt").download(root="recovery", replace=False) as f:
    assert hashlib.sha256(Path(f.name).read_bytes()).hexdigest() == "eab4a862a26fd8b80a6585c8bbd726bf4277d7499d9f23884beb1bbe75dec253"
PY
```

To package a newly validated set of teachers from the procedure above, use
the following command with a fresh output path. It checks the gate, the order
of the teachers and the saved decisions.

```bash
python -m pm01.getup pack --validation "$OUT/validation" \
  --teachers "$BILATERAL_RUN" "$LOADED_STARTS_RUN" "$DURATION_RUN" "$CONTACT_VELOCITY_RUN" \
  --output recovery/getup.pt
```

For a replay with scoring, choose a key in the geometry panel. This example
reproduces a failed hold. It exercises a backup actor and records the full
attempt even after the first tracking failure.

```bash
python -m pm01.getup run --bundle recovery/getup.pt --panel "$OUT/geometry/motions.json" \
  --key elbow_sit_cross_legged_stop_001__A100_60 --seed 7531001 --output "$OUT/example"
```

`result.json` gives the actor choice, contact measurements, both standing
criteria and the separate original-timeline result. `trajectory.npz` contains
the pre-action SDK `qpos` and normalized 24-joint `actions` at 50 Hz. Replaying
the packed actors reproduced the decisions and physical scores on all 152
starts over 39,604 control frames. These are the same validation starts.

For use inside a simulator, create the command on the existing stationary
`mujoco.MjData` for the robot returned by `pm01.prepare_sdk_getup.robot`.
Only the scorer needs a motion reference. Preserve the same state object and
pass the action to the same plant exactly once per 20 ms tick.

```python
from collections import deque
from pm01.getup import GetupCommand, load
from pm01.plant import advance

actors = load("recovery/getup.pt")
command = GetupCommand(sdk, data, actors)
fifo = deque()
for _ in range(277):
    advance(sdk, data, command.step(), fifo)
```
