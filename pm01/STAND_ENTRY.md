# Paired evaluation of walking from rest

This optional experiment starts from a full, already distilled student work
directory containing the original teacher and the saved student at 6,400
updates. For the public-input workflow use [the pipeline](README.md).
Both trials start a fresh simulator and restore exactly the same policy and
AdamW state. Only the student drives the robot. The teacher supplies action
labels at the states the student actually visits.

Use a fresh output directory for each arm. The following commands run
sequentially. They can also run in separate GPU allocations. Set WORK to
the student directory and PAIR to an empty directory outside it.

```bash
export PM01_KEEP_EVERY=400
for arm in control entry; do
    extra=()
    if [[ "$arm" == entry ]]; then extra+=(--stand-entry-replay); fi
    python -m pm01.distill_from_teacher --work "$WORK" \
      --teacher "$WORK/teacher/last.pt" --out "$PAIR/$arm" \
      --fork-update 6400 --save-every 100 "${extra[@]}" || exit 1
done
```

The control retains random start times. Entry replay starts only the five
existing training walks with a standing prefix at tick zero with zero
velocity. It leaves the draw weights, tracking tolerances, and other clips
unchanged. Inspect `entry-8000.json` for the draw counts, actual motion
phases, teacher and student frame counts and velocity verification.

Score both saved policies on the same SDK panel. Set PM01_SDK and
PM01_DESCRIPTION as in the main setup. The two views can use separate
copies of the prepared inputs if separate W&B groups are needed.

```bash
for step in 7200 8000; do
    for arm in control entry; do
        python -m pm01.teacher_validation --work "$WORK" --student-only \
          --student-checkpoint "$PAIR/$arm/update-$step.pt" \
          --out "$PAIR/$arm/sdk-$step.json" --workers 2 || exit 1
    done
    python -m pm01.compare_stand_entry --manifest "$WORK/data/manifest.json" \
      --control "$PAIR/control/sdk-$step.json" \
      --candidate "$PAIR/entry/sdk-$step.json" --out "$PAIR/paired-$step.json" || exit 1
done
```

Compare passing the first three seconds (two seconds standing and one second
transition) and completing the entire trial separately. Check both gains and
losses, by clip and by command delay. Use the restarted control for the effect
of resetting the five walks. Compare the uninterrupted run separately. The
comparison does not change the controller used by the default pipeline.

## Check the complete pair

Run this once both jobs and both sets of SDK evaluations are complete.
Keep the original training files beside each set of reports or under
its `distill/` subdirectory.

```bash
python -m pm01.compare_stand_entry --pair --manifest "$WORK/data/manifest.json" \
  --control "$PAIR/control" --candidate "$PAIR/entry" --out "$PAIR/decision.json"
```

This checks the common parent and teacher, training options, per-walk counters,
zero-velocity readback and SDK validation library. It binds each result to its
checkpoint. For both the three-second transition and full completion, the
candidate must match or beat the restarted control at both checkpoints and
improve on at least one. It must also pass the [student criteria](README.md#decisions-and-outputs)
at both checkpoints. The output records the decision without launching PPO.

### December 24 validation

Each count represents simulator conditions. The last two columns use the
same 48 LAFAN standing starts. A termination on control tick 150 fails the
three-second check. The 96 walking conditions include reference-pose starts.

| Policy | Update | All /612 | Walk /96 | Walk at 40 ms /32 | Through 3 s /48 | To end /48 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Uninterrupted student | 7,200 | 382 | 43 | 14 | 28 | 19 |
| Restarted control | 7,200 | 391 | 42 | 14 | 24 | 18 |
| Entry replay | 7,200 | 385 | 43 | 13 | 27 | 20 |
| Uninterrupted student | 8,000 | 387 | 41 | 14 | 25 | 18 |
| Restarted control | 8,000 | 391 | 43 | 13 | 28 | 20 |
| Entry replay | 8,000 | 397 | 42 | 14 | 25 | 18 |
| Adopted research controller | 500 | 439 | 59 | 19 | 30 | 29 |

Both [control](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/pm01-distill-3872fdf8ef82)
and [entry replay](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/pm01-distill-63e39d06fa4e)
ran 39,321,600 student-controlled frames. Starts at frame zero rose from 15
of 10,739 draws on the five walks to 10,298 of 10,298. During the first
readback, all 42 selected environments had zero root and joint velocities.
At 8,000 updates the change gained 16 conditions and lost 10 against the
control. The standing improvement at 7,200 reversed at 8,000. Both branches
missed 44/96 walks. We kept the uninterrupted student for the reproducible
recipe and retained the existing research controller for SIM replay.
[Matched SDK results](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/pm01-stand-paired-20261224)

## Separate CPU checks

To find training examples where the fixed teacher succeeds and the student
fails, use the original student work directory. This measures all 41 training
walks, excluding validation subjects, on the official SDK stance, two damping
profiles and three delays. An interrupted run can reuse completed clips from
the same inputs.

```bash
python -m pm01.stand_training_positives --work "$WORK" --out "$PAIR/train-coverage"
```

The 30k teacher passed the transition in 223/246 training conditions and
the uninterrupted 8k student in 222/246. All 36 walks with six successful
teacher transitions also had six successful student transitions. Full
completion was 171/246 and 168/246 respectively. Only two of the 24 walks
the teacher completed in every condition exposed a student failure. Both
were later in the clip, under SDK damping and 40 ms delay, at 5.66 s and
9.34 s. These recordings provide no new example of a consistent teacher
advantage during the first three seconds.
[Training coverage](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/pm01-stand-training-20261224)

To compare the two arm-corrected exports on the same command inputs, use
the [installed SIM bundle](README.md#replaying-the-frozen-research-controllers)
as the baseline and the uninterrupted recipe's `arm/` export as the candidate.

```bash
python -m pm01.command_regression --work "$PM01_WORK" \
  --candidate "$ARM/controller/last.pt" --output "$PAIR/commands"
```

Both passed the four-direction walking sequence and stopped in 12/12 cases.
On the ten-second straight running reference the installed controller met
both speed requirements in 12/12 cases. The fresh export completed 8/12 and
met the speed requirements in 0/12. The running command buffers inputs for
at least 20 ms, so 0 and 20 ms share a physical run. Across eight distinct
starts per controller, four fresh-export trials ended early at 40 ms. The
other four fell below the required 1.7 m/s tenth percentile. The median
threshold was 2 m/s. These measurements use a fixed running reference.
[Velocity and stop measurements](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/pm01-stand-commands-20261224)

The optional `pm01.stand_handoff_regression` check uses an archived jump
report, knee panel and command assets. It changes the ordinary actor only
after the dedicated controller hands over. The module lists the required
paths and hashes for its plan. Set `PM01_WORK` to the installed SIM bundle.

```bash
python -m pm01.stand_handoff_regression --plan "$HANDOFF_PLAN" --output "$PAIR/handoffs"
```

On the same development starts, 75/96 trials had flight and landing. Both
versions passed the full jump criteria and held stance for two seconds in
48/96. With the same dedicated knee controller both passed knee rise,
two-second hold and subsequent walking in 62/144. Every successful handoff
was retained. These scores include the fixed specialists.
Maximum drift during the knee hold increased from 6.18 cm to 9.06 cm.
The jump criterion includes a foot load of at least 10% body weight.
The knee check uses sole contact, height, upright orientation and drift.
[Handoff results](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/pm01-stand-handoff-20261224)
