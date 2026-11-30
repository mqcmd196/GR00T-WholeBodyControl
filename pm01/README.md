# PM01 EDU simulation

Run from this repository with its GEAR-SONIC training environment (Isaac Lab, Isaac Sim, CUDA and PyTorch). The data conversion and serial-SDK evaluation additionally use MuJoCo, Mink, DAQP, SciPy, joblib and the pinned EngineAI GMR Python dependencies. Provide the BONES G1 CSV directory and the original LAFAN1 ZIP under their respective licenses.

```bash
python -m pm01 --profile smoke --work /scratch/pm01-smoke \
  --bones /datasets/bones --lafan /datasets/lafan1.zip
```

Use a fresh directory and `--profile full` for the larger recipe. Both recipes fetch the pinned public G1 weights, robot description and SDK, retarget the original motions, train the PM01 teacher with PPO, distill on simulated trajectories into the G1-initialized SONIC, refine the decoder with PPO and compare the resulting policies on held-out subjects in the official serial MuJoCo model. The smoke profile runs two updates per stage and exercises the interfaces. Full defaults are 48,000 / 8,000 / 6,000 updates with 1,024 environments. These are new training runs and their performance must be measured. The physics, assets and data partitions are part of the recipe. Past job directories are unnecessary.

`--through prepare` runs the CPU data stage only. Reuse the same arguments and work directory to continue under a new allocation. The last saved optimizer state resumes within a stage with fresh simulator episodes. The working directory must be shared across allocations. Set `--save-every` for checkpoint frequency. Configure W&B credentials in your environment. The three learning stages and the SDK evaluation use one W&B group. Use `--no-wandb` for a local run. The resulting TorchScript controller is `WORK/evaluation/pm01.pt`. Validation results include delay, damping, completion, survival time and the first tracking failure for each clip.
