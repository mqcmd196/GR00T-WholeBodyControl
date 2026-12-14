from types import SimpleNamespace

import mujoco
import numpy as np


def test_contact_linearization_predicts_gap_change(tmp_path, monkeypatch):
    monkeypatch.setenv("PM01_WORK", str(tmp_path))
    from pm01.floor_arm_clearance import contact_rows

    m = mujoco.MjModel.from_xml_string("""
    <mujoco><worldbody>
      <geom type="sphere" size=".1" pos="0 0 1"/>
      <body pos="0 0 1"><freejoint/><inertial pos="0 0 0" mass=".1" diaginertia=".001 .001 .001"/>
        <body pos=".19 0 0"><joint name="slide" type="slide" axis="1 0 0"/><geom type="sphere" size=".1"/></body>
      </body>
    </worldbody></mujoco>
    """)
    audit = SimpleNamespace(model=m, data=mujoco.MjData(m))
    item = dict(root_trans_offset=[[0, 0, 1]], root_rot=[[1, 0, 0, 0]], dof=np.array([[0.0]]))
    rows, distance, worst = contact_rows(audit, item, np.array([m.joint("slide").id]))
    assert 0.009 < worst < 0.011
    item["dof"][0, 0] += 0.001
    _, moved, _ = contact_rows(audit, item, np.array([m.joint("slide").id]))
    np.testing.assert_allclose(distance + rows.toarray()[:, 0] * 0.001, moved, atol=1e-8)
