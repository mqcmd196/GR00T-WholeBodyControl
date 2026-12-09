"""Request forward locomotion from the ordinary SONIC after a measured knee-rise hold."""

import numpy as np
from scipy.spatial.transform import Rotation

from pm01.directional_commands import WalkingReference
from pm01.evaluate import OfficialStand, simulate, stand_pose
from pm01.floor_stand_handoff import hold_metrics

WALK_TICKS = 150


class WalkAfterRise:
    def __init__(self, cfg, joint_names, hold_reference, bank):
        self.onset = len(hold_reference["future"])
        total = self.onset + WALK_TICKS
        self.stand = {
            k: np.concatenate((v, np.repeat(v[-1:], WALK_TICKS, axis=0))) for k, v in hold_reference.items()
        }
        pose = np.r_[
            hold_reference["root_pos_w"][-1], hold_reference["root_quat_w"][-1], hold_reference["dof_pos"][-1]
        ]
        yaw = Rotation.from_quat(pose[3:7], scalar_first=True).as_euler("ZYX", degrees=True)[0]
        self.heading = np.array([np.cos(np.deg2rad(yaw)), np.sin(np.deg2rad(yaw))])
        # The bank checks transitions in its own model. The robot carrying the controller is never reset here.
        planner = WalkingReference(OfficialStand(cfg, stand_pose(joint_names)), cfg, bank, total)
        planner.poses["stand"] = pose[None, :]
        self.accepted = planner.command(self.onset, "forward", yaw)
        if self.accepted:
            for tick in range(self.onset, total):
                planner.update(tick)
        self.walk = planner.ref
        self.target = self.walk["root_pos_w"][total - 1, :2] - self.walk["root_pos_w"][self.onset, :2]

    def measure(self, sdk, cfg, controller, delay_ms):
        reached_command = False
        walking = False

        def requested_reference(tick):
            nonlocal reached_command, walking
            if tick == self.onset:
                reached_command = True
                walking = self.accepted and hold_metrics(sdk, controller, True)["strict_hold"]
            return self.walk if walking else self.stand

        result = simulate(
            sdk,
            cfg,
            controller,
            self.stand,
            delay_ms // 20,
            reference_for_tick=requested_reference,
            record_root=True,
        )
        xy = np.asarray(result["root_xy_m"])
        elapsed = max(0, len(xy) - self.onset - 1) if walking else 0
        real = xy[-1] - xy[self.onset] if elapsed else np.zeros(2)
        forward = float(real @ self.heading)
        planned = float(self.target @ self.heading)
        lateral_error = float(abs((real - self.target) @ [-self.heading[1], self.heading[0]]))
        complete = bool(walking and result["completed"] and elapsed == WALK_TICKS)
        return dict(
            **hold_metrics(sdk, controller, reached_command),
            survival_s=result["survival_s"],
            first_failure=result["first_failure"],
            accepted_bridge=bool(self.accepted),
            walk_commanded=bool(walking),
            walk_completed=complete,
            walk_ticks=elapsed,
            planned_forward_m=planned if self.accepted else None,
            forward_m=forward if walking else None,
            lateral_error_m=lateral_error if walking else None,
            walk_passed=complete and planned >= 0.30 and forward >= 0.5 * planned and lateral_error <= 0.30,
        )
