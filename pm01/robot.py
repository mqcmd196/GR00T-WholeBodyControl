"""PM01 EDU simulation configuration. Body gains follow EngineAI engineai_amp.
Head gains are initial simulation values; real hardware deployment needs validation.
"""

from pathlib import Path
import json
import xml.etree.ElementTree as ET
import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg
from isaaclab.actuators import ImplicitActuatorCfg
from pm01.paths import ASSETS

meta = json.loads((ASSETS / "model.json").read_text())
urdf = ET.parse(meta["urdf"]).getroot()
joints = [j for j in urdf.findall("joint") if j.get("type") != "fixed"]
kp = {}
kd = {}
effort = {}
vel = {}
armature = {}
pose = {}
for j in joints:
    n = j.get("name")
    kind = n[4:].removesuffix("_L").removesuffix("_R")
    kp[n] = {
        "HIP_PITCH": 110,
        "HIP_ROLL": 70,
        "HIP_YAW": 70,
        "KNEE_PITCH": 110,
        "ANKLE_PITCH": 30,
        "ANKLE_ROLL": 30,
        "HEAD_YAW": 10,
    }.get(kind, 50)
    kd[n] = {
        "HIP_PITCH": 5,
        "HIP_ROLL": 3,
        "HIP_YAW": 3,
        "KNEE_PITCH": 5,
        "WAIST_YAW": 3,
        "HEAD_YAW": 1,
    }.get(kind, 0.3)
    effort[n] = float(j.find("limit").get("effort"))
    vel[n] = float(j.find("limit").get("velocity"))
    armature[n] = 0.045325 if kind in ("HIP_PITCH", "HIP_ROLL", "KNEE_PITCH") else 0.039175
    pose[n] = {
        "HIP_PITCH": -0.06,
        "KNEE_PITCH": 0.12,
        "ANKLE_PITCH": -0.06,
        "ELBOW_PITCH": -0.25,
    }.get(kind, 0.0)
    if kind == "SHOULDER_ROLL":
        pose[n] = 0.15 if n.endswith("_L") else -0.15
PM01_CFG = ArticulationCfg(
    spawn=sim_utils.UrdfFileCfg(
        asset_path=meta["urdf"],
        fix_base=False,
        merge_fixed_joints=True,
        # Capsule conversion expands the hip collision shapes and creates persistent
        # HIP_PITCH/HIP_YAW contact forces (~20 kN). Preserve the official cylinders.
        replace_cylinders_with_capsules=False,
        activate_contact_sensors=True,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            retain_accelerations=False,
            linear_damping=0.0,
            angular_damping=0.0,
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
            max_depenetration_velocity=1.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=True,
            solver_position_iteration_count=8,
            solver_velocity_iteration_count=4,
        ),
        joint_drive=sim_utils.UrdfConverterCfg.JointDriveCfg(
            gains=sim_utils.UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=0, damping=0)
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0, 0, 0.82), joint_pos=pose, joint_vel={".*": 0.0}
    ),
    soft_joint_pos_limit_factor=0.9,
    actuators={
        "body": ImplicitActuatorCfg(
            joint_names_expr=[".*"],
            stiffness=kp,
            damping=kd,
            effort_limit_sim=effort,
            velocity_limit_sim=vel,
            armature=armature,
        )
    },
)
PM01_ACTION_SCALE = {n: 0.25 * effort[n] / kp[n] for n in kp}
mapping_file = Path(__file__).with_name("config") / "ordering.json"
PM01_ISAACLAB_TO_MUJOCO_MAPPING = (
    json.loads(mapping_file.read_text()) if mapping_file.exists() else {}
)
