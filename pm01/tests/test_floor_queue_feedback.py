from collections import deque
from types import SimpleNamespace

import mujoco
import numpy as np

from pm01.floor_queue_feedback import advance_pending, compare_applications
from pm01.plant import advance


def test_propagation_uses_only_targets_already_in_flight():
    bodies = "".join(
        f'<body pos="{i} 0 0"><joint name="q{i}" type="hinge"/>'
        '<geom type="box" size=".02 .02 .02" mass="1"/></body>'
        for i in range(24)
    )
    motors = "".join(f'<motor joint="q{i}" ctrllimited="true" ctrlrange="-2 2"/>' for i in range(24))
    m = mujoco.MjModel.from_xml_string(
        f"<mujoco><worldbody>{bodies}</worldbody><actuator>{motors}</actuator></mujoco>"
    )
    sdk = SimpleNamespace(
        m=m,
        offset=np.zeros(24),
        scale=np.ones(24),
        act=np.arange(24),
        q=np.arange(24),
        dq=np.arange(24),
        kp=np.ones(24),
        kd=np.ones(24) * 0.01,
    )
    actual = mujoco.MjData(m)
    shadow = mujoco.MjData(m)
    mujoco.mj_forward(m, actual)
    pending = deque([np.full(24, 0.03), np.full(24, -0.01)])
    advance_pending(sdk, actual, shadow, pending)
    assert len(pending) == 2 and not actual.qpos.any()
    for issued in (0.15, -0.20):
        advance(sdk, actual, np.full(24, issued), pending)
    np.testing.assert_array_equal(shadow.qpos, actual.qpos)
    np.testing.assert_array_equal(shadow.qvel, actual.qvel)
    assert actual.qpos.any()


def test_delayed_holds_count_distinct_people_and_veto_single_lost_case():
    def row(p, s, before, after):
        return dict(
            subject=p,
            source=s,
            checks=[
                dict(seed=seed, delay_ms=40, linear=dict(task_hold=before), predict=dict(task_hold=after))
                for seed in (5553311, 5553312)
            ],
        )

    rows = {"a": row("p1", "s1", False, True), "b": row("p1", "s2", False, True)}
    assert not compare_applications(rows, "predict", ["linear"])["eligible"]
    rows["c"] = row("p2", "s3", False, True)
    assert compare_applications(rows, "predict", ["linear"])["eligible"]
    rows["d"] = row("p3", "s4", True, True)
    rows["d"]["checks"][0]["predict"]["task_hold"] = False
    assert not compare_applications(rows, "predict", ["linear"])["eligible"]
