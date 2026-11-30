"""Prepare SONIC FK model from the exact official EDU URDF used in simulation."""

from pathlib import Path
import xml.etree.ElementTree as ET
import json
import mujoco
from pm01.paths import ASSETS as out, DESCRIPTION

src = DESCRIPTION / "pm01_edu"
out.mkdir(parents=True, exist_ok=True)
tree = ET.parse(src / "urdf/serial_pm01_edu.urdf")
r = tree.getroot()
for m in r.iter("mesh"):
    name = m.attrib["filename"]
    p = (src / "meshes" / Path(name).name).with_suffix(".obj")
    assert p.exists(), p
    m.set("filename", str(p))
# Keep static root when importing; add freejoint to exported model below.
ext = ET.SubElement(r, "mujoco")
ET.SubElement(ext, "compiler", {"discardvisual": "false", "fusestatic": "true"})
urdf = out / "pm01_edu.urdf"
tree.write(urdf)
ET.SubElement(r, "link", {"name": "world"})
floating = ET.SubElement(r, "joint", {"name": "root", "type": "floating"})
ET.SubElement(floating, "parent", {"link": "world"})
ET.SubElement(floating, "child", {"link": "LINK_BASE"})
floating_urdf = out / "pm01_floating.urdf"
tree.write(floating_urdf)
m = mujoco.MjModel.from_xml_path(str(floating_urdf))
xml = out / "pm01_edu.xml"
mujoco.mj_saveLastXML(str(xml), m)
t = ET.parse(xml)
x = t.getroot()
a = ET.SubElement(x, "actuator")
for j in x.findall(".//worldbody//joint"):
    if j.get("type") == "free":
        j.tag = "freejoint"
        j.attrib.pop("type")
        continue
    j.attrib.pop("type", None)
    j.set("axis", j.get("axis", "0 0 1"))
    ET.SubElement(a, "motor", {"name": j.get("name"), "joint": j.get("name")})
for mesh in x.findall(".//mesh"):
    if mesh.get("file") and not Path(mesh.get("file")).is_absolute():
        mesh.set("file", str(src / "meshes" / Path(mesh.get("file")).name))
t.write(xml)
m = mujoco.MjModel.from_xml_path(str(xml))
joints = [m.joint(i).name for i in range(1, m.njnt)]
bodies = [m.body(i).name for i in range(1, m.nbody)]
assert len(joints) == 24, joints
(out / "model.json").write_text(
    json.dumps(
        {"joints_mujoco": joints, "bodies_mujoco": bodies, "urdf": str(urdf), "mjcf": str(xml)},
        indent=2,
    )
)
print("Prepared EDU model:", m.nq, m.nv, "bodies", len(bodies), joints)
