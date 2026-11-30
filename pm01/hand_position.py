"""Track calibrated hand displacement in the simulated robot's root frame."""

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from pm01.headset import TO_ROBOT


class HandPosition:
    def __init__(self, sdk, scale):
        self.sdk = sdk
        self.scale = scale
        self.data = mujoco.MjData(sdk.m)
        self.rest = None
        self.arms = []
        self.geom = []
        for side in ("L", "R"):
            arm = [
                i
                for i, n in enumerate(sdk.names)
                if n.endswith("_" + side) and ("SHOULDER" in n or "ELBOW" in n)
            ]
            if len(arm) != 5:
                raise ValueError("Expected five EDU arm joints per side")
            self.arms.append(np.array(arm))
            body = sdk.m.body("LINK_ELBOW_END_" + side).id
            self.geom.append(np.flatnonzero(sdk.m.geom_bodyid == body).item())
        self.integral = np.zeros((2, 3))
        self.jac = np.empty((3, sdk.m.nv))
        self.limits = sdk.m.jnt_range[sdk.m.dof_jntid[sdk.dq]]

    def command(self, actual, posture, positions, xyzw):
        sdk, data = self.sdk, self.data
        relative = Rotation.from_quat(xyzw[2]).inv().apply(np.asarray(positions)[:2] - positions[2])
        hand = TO_ROBOT.apply(relative) * self.scale
        # Evaluate Cartesian hand positions in the root frame of the current
        # robot, including its measured waist position.
        data.qpos[:3] = 0
        data.qpos[3:7] = [1, 0, 0, 0]
        data.qpos[sdk.q] = actual.qpos[sdk.q]
        mujoco.mj_fwdPosition(sdk.m, data)
        actual_hands = data.geom_xpos[self.geom].copy()
        if self.rest is None:
            self.rest = hand.copy()
            self.initial_hands = actual_hands
            self.last_target = actual.qpos[sdk.q].copy()
        targets = self.initial_hands + (hand - self.rest)
        self.integral = np.clip(self.integral + 0.02 * (targets - actual_hands), -0.06, 0.06)
        goals = targets + self.integral
        for arm in self.arms:
            # The posture encoder provides an elbow configuration when a
            # straight arm has a singular position Jacobian.
            warm = 0.95 * self.last_target[arm] + 0.05 * (
                sdk.offset[arm] + sdk.scale[arm] * posture[arm]
            )
            data.qpos[sdk.q[arm]] = warm.clip(*self.limits[arm].T)
        for _ in range(8):
            mujoco.mj_fwdPosition(sdk.m, data)
            for side, arm in enumerate(self.arms):
                geom = self.geom[side]
                mujoco.mj_jacGeom(sdk.m, data, self.jac, None, geom)
                jac = self.jac[:, sdk.dq[arm]]
                err = goals[side] - data.geom_xpos[geom]
                step = jac.T @ np.linalg.solve(jac @ jac.T + 0.001 * np.eye(3), err)
                data.qpos[sdk.q[arm]] = (data.qpos[sdk.q[arm]] + step.clip(-0.16, 0.16)).clip(
                    *self.limits[arm].T
                )
        command = posture.copy()
        for arm in self.arms:
            step = data.qpos[sdk.q[arm]] - self.last_target[arm]
            target = (self.last_target[arm] + step.clip(-0.05, 0.05)).clip(*self.limits[arm].T)
            self.last_target[arm] = target
            command[arm] = (target - sdk.offset[arm]) / sdk.scale[arm]
        return command.clip(-20, 20)
