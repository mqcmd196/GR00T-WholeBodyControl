"""Drive a single SONIC actor from changing body-relative walking commands in the official PM01 simulation."""

import argparse
import json
from pathlib import Path
import sys
import time

import joblib
import mujoco
import numpy as np
from omegaconf import OmegaConf
from scipy.spatial.transform import Rotation
import torch

from pm01.direct_teacher_observations import root_trajectory_features
from pm01.evaluate import OfficialStand, SDKWalk, settings, simulate, stand_pose
from pm01.modalities import load_actor
from pm01.paths import SDK, digest, read, write
from pm01.plant import advance
from pm01.run_course import rotate_trajectory

GAITS = ("forward", "backward", "left", "right")


def mirror_stride(clip, sdk):
    """Reflect a training stride across the sagittal plane using the official EDU joint axes."""
    reflect = np.array([1.0, -1.0, 1.0])
    names = [n.split("_", 1)[1] for n in sdk.names]
    data = mujoco.MjData(sdk.m)
    mujoco.mj_forward(sdk.m, data)
    ids = [sdk.m.joint(n).id for n in sdk.names]
    axes = data.xaxis[ids]
    opposite = [
        names.index(n[:-2] + "_R" if n.endswith("_L") else n[:-2] + "_L" if n.endswith("_R") else n) for n in names
    ]
    # An angular axis transforms as an axial vector under a reflection.
    cosines = (axes * (-reflect * axes[opposite])).sum(-1)
    if not np.allclose(abs(cosines), 1.0, atol=0.002):
        raise ValueError("The official left and right EDU joint axes do not match under reflection")
    mirror = clip.copy()
    mirror[:, :3] *= reflect
    mirror[:, 3:7] *= [1.0, -1.0, 1.0, -1.0]
    mirror[:, 7:] = clip[:, 7:][:, opposite] * np.sign(cosines)
    return mirror


def build_bank(library, catalog, output, manifest=None):
    """Extract periodic, velocity-matched strides from the named training records."""
    spec = read(catalog)
    data = joblib.load(library, mmap_mode="r")
    manifest = manifest or library.with_name("manifest.json")
    rows = read(manifest)["clips"]
    allowed = {r["key"] for r in rows if r["split"] == "train"}
    held = {r["key"] for r in rows if r["split"] != "train"}
    if not set(r["key"] for r in spec["motions"].values()) <= allowed - held:
        raise ValueError("Walking stride catalog must use named training records")
    cfg = settings()
    from pm01.paths import ASSETS

    order = read(ASSETS / "model.json")["joints_mujoco"]
    joint_names = list(cfg.algo.config.actor.backbone.joint_names)
    indices = [order.index(k) for k in joint_names]
    geometry = TransitionGeometry(joint_names)
    packed = {}
    if set(spec["motions"]) != set(GAITS):
        raise ValueError("Supply all four trained walking directions")
    for name, row in spec["motions"].items():
        source = data[row["key"]]
        start = row["frame"]
        window = slice(start, start + 200)
        if start < 0 or start + 200 > len(source["dof"]) or source["fps"] != 50:
            raise ValueError("A stride requires 200 consecutive frames at 50 Hz")
        item = {k: np.array(source[k][window]) for k in ("dof", "root_trans_offset", "pose_aa", "root_rot")}
        item = rotate_trajectory(item, np.full(len(item["dof"]), -row["yaw"]))
        root = item["root_trans_offset"]
        q = item["dof"][:, indices]
        quat = item["root_rot"]
        rv = Rotation.from_quat(quat, scalar_first=True).as_rotvec()
        features = np.c_[q, np.gradient(q, axis=0) * 4, rv, root[:, 2] * 4, np.gradient(root, axis=0) * 5]
        matches = []
        for a in range(0, len(q) - 65):
            b = np.arange(a + 50, min(a + 145, len(q) - 7))
            if len(b):
                loss = np.square(features[b[:, None] + np.arange(6)] - features[a : a + 6]).mean((1, 2))
                best = np.argmin(loss)
                matches.append((loss[best], a, b[best]))
        _, a, b = min(matches)
        # Blend the end of the observed stride into its next cycle, preserving its net displacement.
        clip = np.c_[root, quat, q][a:b].astype(float)
        displacement = root[b, :2] - root[a, :2]
        lead = np.c_[root, quat, q][b : b + 6].copy()
        lead[:, :2] -= displacement
        clip[:6] = blend(lead, clip[:6], np.linspace(0, 1, 6)[:, None])
        clip[:, :2] -= clip[0, :2].copy()
        if row.get("reflect", False):
            clip = mirror_stride(clip, SDKWalk(cfg))
            displacement *= [1.0, -1.0]
        checked = geometry.audit.check(
            dict(fps=50, dof=clip[:, 7:][:, geometry.order], root_rot=clip[:, 3:7], root_trans_offset=clip[:, :3])
        )
        if not checked["accepted"]:
            raise ValueError(f"{name} stride failed geometry checks: {checked['rejection_reasons']}")
        packed[name] = clip
        packed[name + "_xy"] = displacement
    packed["metadata"] = json.dumps(
        dict(
            joints=joint_names,
            source=digest(library),
            manifest=digest(manifest),
            catalog=digest(catalog),
            motions=spec["motions"],
        )
    )
    with output.open("wb") as f:
        np.savez_compressed(f, **packed)


def blend(a, b, fraction):
    weight = np.clip(fraction, 0, 1)
    weight = weight * weight * (3 - 2 * weight)
    value = a * (1 - weight) + b * weight
    quats = b[:, 3:7] * np.where((a[:, 3:7] * b[:, 3:7]).sum(1, keepdims=True) < 0, -1, 1)
    r = a[:, 3:7] * (1 - weight) + quats * weight
    value[:, 3:7] = r / np.linalg.norm(r, axis=1, keepdims=True)
    return value


class TransitionGeometry:
    """Check blended robot poses against the training collision model, including the sole meshes."""

    def __init__(self, joint_names):
        from pm01.multimotion_audit import MotionAudit

        self.audit = MotionAudit()
        self.order = [joint_names.index(self.audit.model.joint(i).name) for i in range(1, 25)]

    def project(self, poses):
        audit = self.audit
        data = audit.data
        for pose in poses:
            data.qpos[:7] = pose[:7]
            data.qpos[7:] = pose[7:][self.order]
            mujoco.mj_fwdPosition(audit.model, data)
            lift = 0.0
            for c in data.contact:
                if c.dist >= -0.0002:
                    continue
                if all(audit.model.geom_bodyid[g] != 0 for g in c.geom):
                    return False
                lift = max(lift, -c.dist)
            pose[2] += lift
        return True


class WalkingReference:
    def __init__(self, sdk, cfg, path, duration):
        self.sdk = sdk
        self.geometry = TransitionGeometry(sdk.names)
        self.bridge = None
        self.model = sdk.m
        self.data = mujoco.MjData(sdk.m)
        self.bodies = [sdk.m.body(n).id for n in cfg.manager_env.commands.motion.body_names]
        with np.load(path, allow_pickle=False) as archive:
            meta = json.loads(str(archive["metadata"]))
            if meta["joints"] != list(sdk.names):
                raise ValueError("Walking bank joint order does not match SONIC")
            self.poses = {k: archive[k].copy() for k in GAITS}
            self.displacements = {k: archive[k + "_xy"].copy() for k in GAITS}
        seed = dict(
            root_pos_w=np.array([[0.0, 0.0, 0.8]]),
            root_quat_w=np.array([[1, 0, 0, 0.0]]),
            dof_pos=np.zeros((1, 24)),
            dof_vel=np.zeros((1, 24)),
            body_lin_vel_w=np.zeros((1, 1, 3)),
            body_ang_vel_w=np.zeros((1, 1, 3)),
        )
        # OfficialStand initializes from the manufacturer's neutral pose and actual support.
        init = sdk.init(seed)
        neutral = np.r_[init.qpos[:7], init.qpos[sdk.q]]
        self.poses["stand"] = neutral[None, :]
        self.displacements["stand"] = np.zeros(2)
        self.name = "stand"
        self.facing = 0.0
        self.origin = np.zeros(2)
        self.switched = 0
        self.phase = 0
        self.transition = 30
        n = duration + 47
        self.ref = dict(
            root_pos_w=np.tile(neutral[:3], (n, 1)).astype("f"),
            root_quat_w=np.tile(neutral[3:7], (n, 1)).astype("f"),
            dof_pos=np.tile(neutral[7:], (n, 1)).astype("f"),
            dof_vel=np.zeros((n, 24), "f"),
            body_pos_w=np.zeros((n, len(self.bodies), 3), "f"),
            root_features=np.zeros((n, 90), "f"),
            future=np.minimum(np.arange(n)[:, None] + 5 * np.arange(10), n - 1),
        )
        self.ref["body_pos_w"][:] = init.xpos[self.bodies]
        self.ref["body_lin_vel_w"] = seed["body_lin_vel_w"]
        self.ref["body_ang_vel_w"] = seed["body_ang_vel_w"]

    def rollout(self, ticks):
        frame = self.phase + ticks - self.switched
        bank = self.poses[self.name]
        n = len(bank)
        pose = bank[frame % n].copy()
        xy = pose[:, :2] + (frame // n)[:, None] * self.displacements[self.name]
        angle = np.deg2rad(self.facing)
        c = np.cos(angle)
        s = np.sin(angle)
        pose[:, :2] = xy @ np.array([[c, s], [-s, c]]) + self.origin
        pose[:, 3:7] = (
            Rotation.from_euler("z", angle) * Rotation.from_quat(pose[:, 3:7], scalar_first=True)
        ).as_quat(scalar_first=True)
        return pose

    def sample(self, ticks):
        poses = self.rollout(ticks)
        if self.bridge is not None:
            age = ticks - self.switched
            mask = (age >= 0) & (age < len(self.bridge))
            poses[mask] = self.bridge[age[mask]]
        return poses

    def command(self, tick, name, facing):
        if self.name == "stand" or name == "stand" or self.name == name:
            return self._switch(tick, name, facing)
        # Settle onto stationary support before accelerating across the previous direction.
        old = (self.name, self.facing, self.switched, self.phase, self.origin, self.bridge)
        if not self._switch(tick, "stand", self.facing):
            return self._switch(tick, name, facing)
        pivot = tick + len(self.bridge) + 12
        prefix = self.sample(np.arange(tick, pivot))
        if self._switch(pivot, name, facing):
            self.phase -= pivot - tick
            self.switched = tick
            self.bridge = np.concatenate((prefix, self.bridge))
            return True
        self.name, self.facing, self.switched, self.phase, self.origin, self.bridge = old
        return self._switch(tick, name, facing)

    def _switch(self, tick, name, facing):
        if name not in self.poses or not np.isfinite(facing):
            raise ValueError("Unknown gait or nonfinite facing")
        if (name, facing) == (self.name, self.facing):
            return True
        # Search support phases while both the old command and incoming command are available.
        # Continue the outgoing stride briefly when interpolation would cross the legs.
        outgoing = self.sample(tick + np.arange(self.transition + 26))
        bank = self.poses[name]
        delta = np.roll(bank[:, 7:], -1, axis=0) - bank[:, 7:]
        old = (self.name, self.facing, self.switched, self.phase, self.origin, self.bridge)
        self.name = name
        self.facing = facing
        for wait in (0, 6, 12, 18, 24):
            start = outgoing[wait]
            vel = outgoing[wait + 1, 7:] - start[7:]
            cost = ((bank[:, 7:] - start[7:]) ** 2 + 16 * (delta - vel) ** 2).mean(1)
            for phase in np.argsort(cost)[: min(8, len(bank))]:
                self.switched = tick + wait
                self.phase = int(phase)
                self.origin = np.zeros(2)
                self.origin = start[:2] - self.rollout(np.array([self.switched]))[0, :2]
                ticks = np.arange(self.transition + 1)
                target = self.rollout(self.switched + ticks)
                bridge = blend(outgoing[wait : wait + len(ticks)], target, ticks[:, None] / self.transition)
                if self.geometry.project(bridge):
                    self.phase -= wait
                    self.switched = tick
                    self.bridge = np.concatenate((outgoing[:wait], bridge))
                    return True
        # Keep executing the current feasible stride if no transition satisfies collision limits.
        self.name, self.facing, self.switched, self.phase, self.origin, self.bridge = old
        return False

    def update(self, t):
        p = self.sample(t + np.arange(47))
        ref = self.ref
        sl = slice(t, t + 46)
        ref["root_pos_w"][sl] = p[:-1, :3]
        ref["root_quat_w"][sl] = p[:-1, 3:7]
        ref["dof_pos"][sl] = p[:-1, 7:]
        ref["dof_vel"][sl] = np.diff(p[:, 7:], axis=0) * 50
        future = ref["future"][t]
        ref["root_features"][t] = (
            root_trajectory_features(
                torch.from_numpy(ref["root_pos_w"][future])[None],
                torch.from_numpy(ref["root_quat_w"][future])[None],
            )
            .flatten()
            .numpy()
        )
        self.data.qpos[:7] = p[0, :7]
        self.data.qpos[self.sdk.q] = p[0, 7:]
        mujoco.mj_kinematics(self.model, self.data)
        ref["body_pos_w"][t] = self.data.xpos[self.bodies]
        return ref


class RunTargetRamp:
    """Interpolate running targets within a control tick at zero external command delay."""

    def __init__(self, actor, planner, nominal_kd):
        self.actor = actor
        self.planner = planner
        self.nominal_kd = nominal_kd
        self.previous_target = None
        self.ramped_ticks = 0

    def at(self, obs, ref, t, data, sdk):
        action = self.actor(obs)
        if self.planner.name == "run":
            compensation = (sdk.kd - self.nominal_kd) * data.qvel[sdk.dq] / sdk.kp
            action = action.clone()
            action.reshape(-1).add_(torch.from_numpy(compensation.clip(-0.14, 0.14) / sdk.scale))
        return action

    def step(self, sdk, data, action, fifo):
        if len(fifo):
            raise ValueError("The running target ramp requires zero external command delay")
        start = self.previous_target if self.planner.name == "run" else None
        advance(sdk, data, action, fifo, interpolate_from=start)
        self.previous_target = sdk.offset + sdk.scale * action
        self.ramped_ticks += int(start is not None)


@torch.inference_mode()
def drive(a, lines):
    if a.frames < 1:
        raise ValueError("Expected a positive number of 50 Hz frames")
    torch.set_num_threads(1)
    cfg = settings()
    sdk = OfficialStand(cfg, stand_pose(SDKWalk(cfg).names))
    if getattr(a, "seed", None) is not None:
        from pm01.fast_command import VariedStandingStart

        sdk = VariedStandingStart(cfg, stand_pose(sdk.names))
        sdk.seed = a.seed
    nominal_kd = sdk.kd.copy()
    if a.damping == "sdk":
        clamp = OmegaConf.load(
            SDK / "assets/config/pm01_edu/joint_motor_transform_runner/default.yaml"
        ).joint_override_converter_param.damping_clamp
        sdk.kd = sdk.kd.clip(*clamp)
    running = getattr(a, "run_reference", None)
    calibration = getattr(a, "run_calibration", None)
    ramp_requested = getattr(a, "run_target_ramp", False)
    single_support = getattr(a, "single_support_run", None)
    if single_support is None:
        single_support = running is not None and not ramp_requested
    steer = getattr(a, "steer_while_running", None)
    if steer is None:
        steer = running is not None
    use_ramp = ramp_requested or single_support
    nominal_ramp = getattr(a, "ramp_nominal_run", None)
    if nominal_ramp is None:
        nominal_ramp = single_support and a.damping == "nominal" and a.delay_ms == 0
    sdk_zero = a.damping == "sdk" and a.delay_ms == 0
    if (running is None) != (calibration is None):
        raise ValueError("Supply both the running reference and its course calibration")
    if (use_ramp or steer or nominal_ramp) and running is None:
        raise ValueError("Running options require a running reference")
    if running is None:
        planner = WalkingReference(sdk, cfg, a.bank, a.frames)
    else:
        from pm01.walk_run_reference import WalkRunReference

        planner = WalkRunReference(
            sdk, cfg, a.bank, a.frames, a.policy, running, calibration,
            single_support=single_support and sdk_zero, steer_while_running=steer,
        )
    changes = []
    heights = []
    yaws = []
    timings = []
    errors = sdk.errors

    def measure(data, ref, t):
        heights.append(float(data.xpos[sdk.base, 2]))
        yaws.append(float(np.arctan2(data.xmat[sdk.base, 3], data.xmat[sdk.base, 0])))
        return errors(data, ref, t)

    sdk.errors = measure

    def next_tick(t):
        try:
            packet = json.loads(next(lines))
        except StopIteration as exc:
            raise ValueError(f"Command stream ended before frame {t}") from exc
        if packet.get("frame") != t:
            raise ValueError("Expected contiguous 50 Hz input frames")
        started = time.perf_counter()
        if "gait" in packet or "facing_deg" in packet or t == 0:
            name = packet.get("gait", planner.name)
            face = float(packet.get("facing_deg", planner.facing))
            if not changes or changes[-1][1:3] != (name, face):
                accepted = planner.command(t, name, face)
                changes.append((t, name, face, accepted))
        result = planner.update(t)
        timings.append(time.perf_counter() - started)
        return result

    actor = load_actor(a.policy)
    ramp = None
    if (use_ramp and sdk_zero) or (nominal_ramp and a.damping == "nominal" and a.delay_ms == 0):
        ramp = RunTargetRamp(actor, planner, nominal_kd)
        actor = ramp
    r = simulate(
        sdk,
        cfg,
        actor,
        planner.ref,
        a.delay_ms // 20,
        steps=a.frames,
        record_root=True,
        measure_tick=True,
        reference_for_tick=next_tick,
        advance_step=ramp.step if ramp else None,
    )
    xy = np.asarray(r.pop("root_xy_m"))
    r.pop("velocity_xy_m_s")
    segments = []
    for j, (start, name, face, accepted) in enumerate(changes):
        end = changes[j + 1][0] if j + 1 < len(changes) else a.frames
        w = slice(max(start, end - 100), end)
        segment = dict(
            start=start,
            end=end,
            gait=name,
            facing_deg=face,
            accepted=accepted,
            command_tick_ms=1000 * timings[start],
            finished=len(xy) > end,
        )
        if segment["finished"]:
            measured = np.diff(xy, axis=0)[w].mean(0) * 50
            if end - start >= 25:
                # Consecutive half-second displacements include the middle of a heading change.
                spans = xy[start + 25 : end + 1] - xy[start : end - 24]
                segment["min_half_second_speed_mps"] = float(np.linalg.norm(spans, axis=1).min() / 0.5)
            delta = np.deg2rad(face)
            c, s = np.cos(delta), np.sin(delta)
            body = measured @ np.array([[c, -s], [s, c]])
            heading = np.angle(np.exp(1j * (np.array(yaws[w]) - delta)).mean())
            segment.update(
                body_velocity_mps=body.tolist(),
                world_velocity_mps=measured.tolist(),
                facing_error_deg=float(np.rad2deg(heading)),
                min_root_m=min(heights[w]),
            )
        segments.append(segment)
    write(
        a.out,
        dict(
            **r,
            segments=segments,
            bank_sha256=digest(a.bank),
            policy_sha256=digest(a.policy),
            **(dict(run_sha256=digest(running), calibration_sha256=digest(calibration)) if running else {}),
            requested_frames=a.frames,
            received_frames=len(timings),
            reference_ms_p99=1000 * float(np.quantile(timings, 0.99)),
            delay_ms=a.delay_ms,
            damping=a.damping,
            physical_seed=getattr(a, "seed", None),
            **({"ramped_ticks": ramp.ramped_ticks if ramp else 0} if use_ramp or nominal_ramp else {}),
            **({"single_support_entry": sdk_zero} if single_support else {}),
            **({"running_turns": planner.running_turns} if steer else {}),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sp = p.add_subparsers(dest="mode", required=True)
    bank = sp.add_parser("build")
    live = sp.add_parser("drive")
    bank.add_argument("--manifest", type=Path, help="Dataset split manifest alongside the training library")
    bank.add_argument("--catalog", type=Path, default=Path(__file__).with_name("config") / "walking_strides.json")
    for key in ("library", "output"):
        bank.add_argument("--" + key, type=Path, required=True)
    for key in ("policy", "bank", "out"):
        live.add_argument("--" + key, type=Path, required=True)
    live.add_argument("--run-reference", type=Path, help="Enable the run gait with this packed 2.2 m/s reference")
    live.add_argument("--run-calibration", type=Path, help="Course calibration for the policy and run reference")
    live.add_argument(
        "--run-target-ramp", action="store_true", help="Ramp running targets over 20 ms at zero SDK delay"
    )
    live.add_argument(
        "--single-support-run", action=argparse.BooleanOptionalAction, default=None,
        help="Use one standing transfer and ramp the target at zero SDK delay (default with a running reference)",
    )
    live.add_argument(
        "--steer-while-running", action=argparse.BooleanOptionalAction, default=None,
        help="Keep the stride through running heading updates (default with a running reference)",
    )
    live.add_argument("--frames", type=int, required=True)
    live.add_argument(
        "--ramp-nominal-run", action=argparse.BooleanOptionalAction, default=None,
        help="Interpolate running targets at nominal damping and zero delay (default for a running reference)",
    )
    live.add_argument("--input", type=argparse.FileType("r"), default=sys.stdin)
    live.add_argument("--delay-ms", type=int, choices=(0, 20, 40), default=20)
    live.add_argument("--seed", type=int, help="Perturb the initial physical standing pose")
    live.add_argument("--damping", choices=("sdk", "nominal"), default="sdk")
    args = p.parse_args()
    if args.mode == "build":
        build_bank(args.library, args.catalog, args.output, args.manifest)
    else:
        drive(args, iter(args.input))
