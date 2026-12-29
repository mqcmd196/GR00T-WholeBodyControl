# PM01 simulated input checks · 29 December 2026

Keep the research controller (400798/500) for the integrated demo. The full-data student (641573/8000, evaluated in 643889) gained one intact five-point completion but lost 20 virtual PICO completions. The student used a 30,000-update teacher and 8,000 distillation updates. The walking check stopped it before controller PPO.

## Same recordings and 60 ms lookahead

Each cell shows **research → student** completions in SDK MuJoCo. Fifteen recordings from 13 known validation people ran for up to ten seconds under two damping settings. Column times are added command delays. All inputs came from motion recordings. PICO uses simulated SMPL-24 packets, while five-point tracking uses head, hands and ankles. No physical headset, live transport or independent test was evaluated.

| Input | 0 ms / 30 | 20 ms / 30 | 40 ms / 30 | Total / 90 | Gained / lost |
| --- | ---: | ---: | ---: | ---: | ---: |
| SMPL, hold last observed pose | 22 → 14 | 20 → 14 | 20 → 12 | 62 → 40 | 2 / 24 |
| Virtual PICO, adaptive prediction | 30 → 23 | 27 → 21 | 26 → 19 | 83 → 63 | 0 / 20 |
| Head and hands | 16 → 17 | 18 → 16 | 14 → 14 | 48 → 47 | 3 / 4 |
| Head, hands and ankles | 23 → 24 | 24 → 24 | 24 → 24 | 71 → 72 | 1 / 0 |
| Five points, alternating ankle outages | 23 → 22 | 22 → 22 | 23 → 22 | 68 → 66 | 4 / 6 |

Both bundles used the research bundle’s 60 ms tracker estimators and arm feedback. SMPL and PICO bypass arm feedback and use each bundle’s own input models. On frames both controllers reached, intact five-point ankle RMSE rose from 5.60 to 6.65 cm. With outages, all six student losses against its own intact runs occurred on one stooping recording before both ankles returned at 2.18 s. An [experimental support estimate](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/pm01-tracker-reconnect-20261224) reached 69/90 on each system but lost previously successful trials at 40 ms and increased arm error. It stays disabled.

## Other validation people at 60 ms

Only the research controller has matched results here. These two groups share no people with each other or the 64-recording panel. Bilateral loss lasts up to two seconds. One recording lacks paired SMPL data.

| People / recordings | Three points | Five points | Alternating outages | Both ankles lost | Virtual PICO |
| --- | ---: | ---: | ---: | ---: | ---: |
| 7 / 12 | 24/72 | 42/72 | 37/72 | 25/72 | 47/72 |
| 9 / 9 | 21/54 | 32/54 | 21/54 | 10/54 | 32/48 |

## Full recipe and command limits

The [student panel](README.md#comparing-the-integrated-student-with-earlier-controllers) spans 64 recordings from 27 people. The recipe trains separate **180 ms** three- and five-point estimators (175/384 and 246/384). VR with recorded legs completed 267/384, falling to 41/384 with planner legs. Adapted SMPL completed 284/372 on 62 paired recordings. Adaptive PICO at 60 ms completed 274/372, including the same 90 trials above.

For the controllers before arm feedback, archived validation overlaps on 16 recordings from 11 people. Matching recording, mode, damping and command delay gives robot reference 62 → 52/96, adapted SMPL 63 → 59/90, VR with recorded legs 50 → 44/96 and head and hands using past history 19 → 23/96. These archived runs used different software revisions.

With the original G1 planner, both completed 6/6 at 0.8 m/s and 0/6 at 2.2 m/s. Measured forward medians over seconds 3–9 at the lower request ranged from 0.727–0.754 m/s for research and 0.696–0.800 m/s for the student. Dedicated running references use a separate path. In the 0.65 m/s hand-lift check, both stayed upright at all three delays and lifted the left hand about 20 cm. Forward speed during the gesture fell from 0.575–0.636 to 0.430–0.596 m/s.

## Reproduce the paired comparison

From the repository root, follow the [two SDK replay commands](README.md#replaying-the-60-ms-input-comparison). Set `RESULTS` to the directory containing their baseline and candidate reports. To [recompute the comparison](https://wandb.ai/obinata-the-university-of-tokyo/GEAR_SONIC_PM01_EDU/runs/pm01-full-modes-regression-20261223) from saved reports, use a fresh output name.

```bash
python -m pm01.input_regression compare --baseline "$RESULTS/baseline" \
  --candidate "$RESULTS/candidate" --output "$RESULTS/paired.json"
```
