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
