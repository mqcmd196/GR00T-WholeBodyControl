from types import SimpleNamespace
import numpy as np
import pytest
import torch

from pm01.floor_contact_state import GROUPS, SDKContactState, IsaacContactState, region


def small_model(xml):
    import mujoco
    m = mujoco.MjModel.from_xml_string('<mujoco><worldbody>' + xml + '</worldbody></mujoco>')
    data = mujoco.MjData(m)
    return mujoco, m, data


def test_sdk_ground_support_and_airborne_internal_contacts():
    mujoco, m, data = small_model("""
        <geom type="plane" size="1 1 .1"/>
        <body name="LINK_FOOT_L" pos="0 0 .11"><freejoint/><geom type="sphere" size=".1" mass="2"/></body>
    """)
    for _ in range(1000):
        mujoco.mj_step(m, data)
    np.testing.assert_allclose(SDKContactState(m).fractions(m, data), [0, 0, 1, 0, 0], atol=1e-4)
    mujoco, m, data = small_model("""
        <body name="LINK_FOOT_R" pos="0 0 1"><freejoint/><geom type="sphere" size=".1" mass="1"/></body>
        <body name="LINK_ELBOW_END_L" pos="0 0 1.18"><freejoint/><geom type="sphere" size=".1" mass="1"/></body>
    """)
    mujoco.mj_forward(m, data)
    values = SDKContactState(m).fractions(m, data)
    assert values[0] > 0 and values[3] < 0 and abs(values.sum()) < 1e-10


def test_isaac_uses_sensor_order_and_per_robot_weight():
    names = ["LINK_ELBOW_END_R", "LINK_BASE", "LINK_FOOT_R", "LINK_SHOULDER_PITCH_L", "LINK_KNEE_PITCH_L"]
    assert [region(n) for n in names] == [1,4,3,0,2]
    with pytest.raises(ValueError):
        region("UNKNOWN")
    robot = SimpleNamespace(device="cpu", body_names=names[::-1],
                            root_physx_view=SimpleNamespace(get_masses=lambda:torch.tensor([[1.]*5,[2.]*5])))
    class Scene(dict):
        sensors = {"contact_forces": SimpleNamespace(body_names=names)}
    env = SimpleNamespace(scene=Scene(robot=robot), sim=SimpleNamespace(cfg=SimpleNamespace(gravity=(0,0,-10))))
    forces = torch.zeros(2,5,3)
    forces[...,2] = torch.tensor([10,-10,5,20,25.])
    sensor = IsaacContactState(env)
    torch.testing.assert_close(sensor.fractions(forces),torch.tensor([[.4,.2,.5,.1,-.2],[.2,.1,.25,.05,-.1]]))


def test_zero_insert_preserves_pelvis_inputs_and_adam_history(tmp_path, monkeypatch):
    monkeypatch.setenv("PM01_WORK",str(tmp_path))
    from pm01.prepare_floor_contact_state import add_contact_inputs
    from pm01.prepare_pelvis_teacher import FIRST
    weight=torch.randn(13,1412); first=torch.randn_like(weight)
    state={"policy":{FIRST:weight,"actor_module.twist_heading_version":torch.tensor(1),
                     "actor_module.pelvis_state_version":torch.tensor(1)}, "updates":0,
           "optimizer":{"state":{2:{"step":60,"exp_avg":first,"exp_avg_sq":first.square()}}}}
    add_contact_inputs(state)
    after=state["policy"][FIRST]; x=torch.randn(7,1412)
    widened=torch.cat((x[:,:-2],torch.randn(7,len(GROUPS)),x[:,-2:]),dim=1)
    torch.testing.assert_close(x@weight.T,widened@after.T)
    slot=state["optimizer"]["state"][2]
    for a,b in ((after,weight),(slot["exp_avg"],first),(slot["exp_avg_sq"],first.square())):
        torch.testing.assert_close(a[:,:-7],b[:,:-2],rtol=0,atol=0)
        torch.testing.assert_close(a[:,-2:],b[:,-2:],rtol=0,atol=0)
        assert a[:,-7:-2].count_nonzero()==0
    assert slot["step"]==60
    with pytest.raises(ValueError):
        add_contact_inputs(state)


def test_tokenizer_declares_teacher_contact_observation():
    # Hydra passes each configured term to the Isaac configclass constructor.
    # Check the declaration in the CPU suite, which runs without Isaac Kit.
    import ast
    from pathlib import Path

    path = Path(__file__).resolve().parents[2] / "gear_sonic/envs/manager_env/mdp/observations.py"
    group = next(node for node in ast.parse(path.read_text()).body
                 if isinstance(node, ast.ClassDef) and node.name == "TokenizerCfg")
    optional_terms = {target.id for entry in group.body if isinstance(entry, ast.Assign)
                      and isinstance(entry.value, ast.Constant) and entry.value.value is None
                      for target in entry.targets if isinstance(target, ast.Name)}
    assert "measured_contact_loads" in optional_terms
