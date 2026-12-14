"""Replay identical SDK floor commands with implicit and torque PD in paired PhysX environments."""

import argparse
from pathlib import Path

import numpy as np

from pm01.paths import digest, read, write


def compare_states(expected, actual):
    """Return position, rotation and joint errors for matching physical samples."""
    actual = {k: np.asarray(v, dtype=float) for k, v in actual.items()}
    expected = {k: np.asarray([s[k] for s in expected], dtype=float) for k in actual}
    for k, values in actual.items():
        if (
            values.shape != expected[k].shape
            or not np.isfinite(values).all()
            or not np.isfinite(expected[k]).all()
        ):
            raise ValueError(f"Invalid physical state field {k}")

    def normalized(q):
        norms = np.linalg.norm(q, axis=-1, keepdims=True)
        if not np.allclose(norms, 1, atol=1e-4):
            raise ValueError("Non-unit base quaternion")
        return q / norms

    prod = (normalized(expected["quat"]) * normalized(actual["quat"])).sum(axis=-1)
    return dict(
        root_m=np.linalg.norm(actual["root"] - expected["root"], axis=-1).tolist(),
        angle_deg=np.rad2deg(2 * np.arccos(np.clip(abs(prod), 0, 1))).tolist(),
        joint_rms_rad=np.sqrt(np.mean((actual["joint"] - expected["joint"]) ** 2, axis=-1)).tolist(),
        landmark_max_m=np.linalg.norm(actual["landmarks"] - expected["landmarks"], axis=-1)
        .max(axis=-1)
        .tolist(),
    )


def replay(trace, output, dt):
    from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
    import isaaclab.sim as sim_utils
    from isaaclab.terrains import TerrainImporterCfg
    from isaaclab.utils import configclass
    import torch

    from pm01.robot import PM01_CFG

    @configclass
    class FloorScene(InteractiveSceneCfg):
        terrain = TerrainImporterCfg(
            prim_path="/World/ground",
            terrain_type="plane",
            collision_group=-1,
            physics_material=sim_utils.RigidBodyMaterialCfg(
                friction_combine_mode="multiply",
                restitution_combine_mode="multiply",
                static_friction=1.0,
                dynamic_friction=1.0,
            ),
            visual_material=None,
        )
        robot = PM01_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")

    if output.exists():
        raise FileExistsError(output)
    data = read(trace)
    cases = data["cases"]
    names = data["joint_names"]
    n = len(cases)
    substeps = round(data["dt"] / dt)
    if n < 1 or data["independent_test_used"] or abs(dt * substeps - 0.02) > 1e-8:
        raise ValueError("Expected a 50 Hz training-only command trace")
    if any(len(c["targets"]) != 10 or len(c["states"]) != 11 for c in cases):
        raise ValueError("Expected ten complete command ticks")
    sim = sim_utils.SimulationContext(
        sim_utils.SimulationCfg(dt=dt, device="cuda:0", render_interval=substeps)
    )
    scene = InteractiveScene(FloorScene(num_envs=2 * n, env_spacing=4.0))
    sim.reset()
    robot = scene["robot"]
    dev = robot.device

    def tensor(v):
        return torch.as_tensor(np.asarray(v), device=dev, dtype=torch.float32)

    if set(robot.joint_names) != set(names) or len(names) != 24:
        raise ValueError("Joint name mismatch")
    order = [names.index(k) for k in robot.joint_names]
    inverse = [robot.joint_names.index(k) for k in names]

    def drive(k):
        return tensor(data[k])[order].expand(2 * n, -1).clone()

    view = robot.root_physx_view
    kp, kd, passive, effort = map(drive, ("kp", "kd", "passive", "torque_limit"))
    # Both arms have the SDK-clamped damping and passive viscosity used in training.
    # In the torque arm each physics substep evaluates the same clipped PD law as the SDK.
    torch.testing.assert_close(view.get_dof_stiffnesses().to(dev), kp)
    torch.testing.assert_close(view.get_dof_armatures().to(dev), drive("armature"), atol=1e-6, rtol=0)
    torch.testing.assert_close(view.get_dof_max_forces().to(dev), effort)
    stiffness = kp.clone()
    damping = kd.clone()
    stiffness[n:] = 0
    damping[n:] = 0
    robot.write_joint_stiffness_to_sim(stiffness)
    robot.write_joint_damping_to_sim(damping)
    robot.write_joint_viscous_friction_coefficient_to_sim(passive)
    for got, want in (
        (view.get_dof_stiffnesses(), stiffness),
        (view.get_dof_dampings(), damping),
        (view.get_dof_friction_properties()[:, :, 2], passive),
    ):
        torch.testing.assert_close(got.to(dev), want, rtol=0, atol=1e-6)
    ids = [robot.body_names.index(k) for k in data["landmarks"]]
    base = robot.body_names.index(data["base"])
    starts = [c["states"][0] for c in cases] * 2
    origin = scene.env_origins.clone()
    # Translate each scene so its first base XY lies at the environment origin.
    origin[:, :2] -= tensor([s["root"][:2] for s in starts])
    poses = tensor([s["root"] + s["quat"] for s in starts])
    poses[:, :3] += origin
    joints = tensor([s["joint"] for s in starts])[:, order]
    robot.write_root_link_pose_to_sim(poses)
    robot.write_root_velocity_to_sim(torch.zeros((2 * n, 6), device=dev))
    robot.write_joint_state_to_sim(joints, torch.zeros_like(joints))
    scene.reset()
    robot.set_joint_position_target(joints)
    robot.set_joint_velocity_target(torch.zeros_like(joints))
    robot.set_joint_effort_target(torch.zeros_like(joints))
    scene.write_data_to_sim()
    sim.forward()
    scene.update(dt)
    torch.testing.assert_close(view.get_dof_positions().to(dev), joints, atol=1e-5, rtol=0)
    measured_start_velocity = max(
        view.get_root_velocities().abs().max().item(), view.get_dof_velocities().abs().max().item()
    )
    torch.testing.assert_close(
        view.get_root_velocities().to(dev), torch.zeros((2 * n, 6), device=dev), atol=1e-5, rtol=0
    )
    torch.testing.assert_close(view.get_dof_velocities().to(dev), torch.zeros_like(joints), atol=1e-5, rtol=0)
    history = {k: [] for k in ("root", "quat", "joint", "landmarks")}

    def sample():
        # The PhysX link tensor stores xyzw and link origins rather than centers of mass.
        links = view.get_link_transforms().to(dev)
        history["root"].append((links[:, base, :3] - origin).cpu().numpy().copy())
        history["quat"].append(links[:, base, [6, 3, 4, 5]].cpu().numpy().copy())
        history["joint"].append(view.get_dof_positions().to(dev)[:, inverse].cpu().numpy().copy())
        history["landmarks"].append((links[:, ids, :3] - origin[:, None]).cpu().numpy().copy())

    sample()
    targets = tensor([c["targets"] for c in cases] * 2)[:, :, order]
    clipped = torch.zeros(n, dtype=torch.long, device=dev)
    for tick in range(10):
        target = targets[:, tick]
        robot.set_joint_position_target(target)
        for _ in range(substeps):
            q = view.get_dof_positions().to(dev)[n:]
            dq = view.get_dof_velocities().to(dev)[n:]
            torque = kp[n:] * (target[n:] - q) - kd[n:] * dq
            clipped += (torque.abs() > effort[n:]).sum(-1)
            robot.set_joint_effort_target(
                torch.cat((torch.zeros_like(torque), torque.clamp(-effort[n:], effort[n:])))
            )
            scene.write_data_to_sim()
            sim.step(render=False)
            scene.update(dt)
        sample()
    histories = {k: np.stack(v, axis=1) for k, v in history.items()}
    result = []
    for i, c in enumerate(cases):
        arms = {}
        for label, j in (("implicit", i), ("explicit", i + n)):
            states = {k: values[j] for k, values in histories.items()}
            errors = compare_states(c["states"], states)
            if any(
                errors[k][0] > lim
                for k, lim in (
                    ("joint_rms_rad", 1e-5),
                    ("angle_deg", 0.01),
                    ("root_m", 1e-4),
                    ("landmark_max_m", 0.001),
                )
            ):
                raise ValueError(
                    f"Initial SDK and PhysX pose mismatch for {c['key']}: { {k: v[0] for k, v in errors.items()} }"
                )
            arms[label] = dict(errors=errors, states={k: v.tolist() for k, v in states.items()})
        result.append(
            dict(
                key=c["key"],
                group=c["group"],
                source=c["source"],
                delay_ms=c["delay_ms"],
                torque_clipped_joint_substeps=int(clipped[i]),
                **arms,
            )
        )
    write(
        output,
        dict(
            trace=digest(trace),
            cases=result,
            physics_dt=dt,
            substeps=substeps,
            command_dt=data["dt"],
            modes=["implicit", "explicit"],
            named_joints=robot.joint_names,
            landmarks=data["landmarks"],
            max_start_velocity=measured_start_velocity,
            parameter_readback=True,
            independent_test_used=False,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dt", type=float, required=True, choices=(0.005, 0.002))
    args = parser.parse_args()
    from isaaclab.app import AppLauncher

    app = AppLauncher(headless=True).app
    try:
        replay(args.trace, args.output, args.dt)
    except Exception:
        import traceback

        traceback.print_exc()
        raise
    finally:
        app.close(wait_for_replicator=False, skip_cleanup=True)
