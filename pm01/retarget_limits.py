"""Collision constraints that also recover small nonlinear IK penetrations."""

import mink
import mujoco
import numpy as np


class RecoveringCollisionLimit(mink.CollisionAvoidanceLimit):
    def compute_qp_inequalities(self, configuration, dt):
        constraint = super().compute_qp_inequalities(configuration, dt)
        # Mink's velocity damper prevents further approach inside its safety
        # margin, but does not require an already penetrating pose to separate.
        # Finite IK steps can cross the nonlinear surface. Require separation
        # on the next solve, and still check the exact geometry after integration.
        for index in np.flatnonzero(np.isfinite(constraint.h)):
            a, b = self.geom_id_pairs[index]
            distance = mujoco.mj_geomDistance(
                self.model, configuration.data, a, b, self.collision_detection_distance, None
            )
            if distance < self.minimum_distance_from_collisions:
                constraint.h[index] = -self.gain * (
                    self.minimum_distance_from_collisions - distance
                )
        return constraint
