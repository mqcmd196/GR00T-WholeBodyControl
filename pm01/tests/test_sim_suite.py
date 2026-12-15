import hashlib
from pathlib import Path

import pytest

from pm01 import sim_suite as suite


@pytest.fixture
def inputs(tmp_path, monkeypatch):
    base = tmp_path / "base"
    sdk = base / suite.SDK
    files = {
        "controller/last.pt": b"ordinary",
        suite.KNEE: b"knee",
        suite.GETUP: b"getup",
        suite.PICO: b"forecast",
        suite.MODEL: b'{"urdf":"/old/machine/file","bodies_mujoco":[],"joints_mujoco":[]}',
        suite.XML: b'<mujoco><asset><mesh file="/old/machine/arm.obj"/></asset></mujoco>',
        suite.URDF: b'<robot><link><visual><geometry><mesh filename="/elsewhere/arm.obj"/></geometry></visual></link></robot>',
        "data/ignored.pkl": b"training",
    }
    for name, value in files.items():
        path = base / name
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(value)
    files[suite.MODEL] = suite._json(dict(joints_mujoco=[], bodies_mujoco=[]))
    files[suite.XML] = (
        b'<mujoco><asset><mesh file="../sources/sdk/assets/resource/robot/pm01_edu/meshes/arm.obj" />'
        b'</asset></mujoco>\n'
    )
    files[suite.URDF] = (
        b'<robot><link><visual><geometry><mesh filename="../sources/sdk/assets/resource/robot/pm01_edu/meshes/arm.obj" />'
        b'</geometry></visual></link></robot>\n'
    )
    mesh = "assets/resource/robot/pm01_edu/meshes/arm.obj"
    (sdk / mesh).parent.mkdir(parents=True)
    (sdk / mesh).write_bytes(b"abc")
    blobs = {mesh: hashlib.sha1(b"blob 3\0abc").hexdigest()}
    pins = {k: hashlib.sha256(v).hexdigest() for k, v in files.items() if not k.startswith("data/")}
    monkeypatch.setattr(suite, "_pins", lambda: (pins, blobs))
    return base, base / suite.KNEE, base / suite.GETUP, base / suite.PICO


def test_suite_moves_without_training_tree(inputs, tmp_path):
    stage = tmp_path / "stage"
    destination = tmp_path / "installed"
    manifest = suite.pack(*inputs, stage)
    stage.rename(destination)
    inputs[0].rename(tmp_path / "offline")
    assert suite.verify(destination) == manifest
    assert not (destination / "data").exists()
    assert all(b"/old/machine" not in path.read_bytes() for path in destination.rglob("*") if path.is_file())
    with pytest.raises(FileExistsError):
        suite.pack(*inputs, destination)


def test_swapped_actor_or_wrong_sdk_does_not_publish(inputs, tmp_path):
    target = tmp_path / "bad"
    base, knee, getup, predictor = inputs
    with pytest.raises(ValueError, match="Wrong SIM artifact"):
        suite.pack(base, getup, knee, predictor, target)
    assert not target.exists()
    next((base / suite.SDK).rglob("*.obj")).write_bytes(b"def")
    with pytest.raises(ValueError, match="Wrong SDK blob"):
        suite.pack(*inputs, target)
    assert not target.exists()


@pytest.mark.parametrize("fault", ["forged", "link", "missing", "extra", "role"])
def test_verify_uses_code_pins_not_local_receipt(inputs, tmp_path, fault):
    work = tmp_path / "install"
    receipt = suite.pack(*inputs, work)
    path = work / suite.KNEE
    if fault == "forged":
        path.write_bytes(b"other")
        receipt["sha256"][suite.KNEE] = suite._hash(path)
    elif fault == "link":
        path.unlink()
        path.symlink_to(inputs[1])
    elif fault == "missing":
        path.unlink()
    elif fault == "extra":
        (work / "extra").touch()
    else:
        receipt["ordinary"] = suite.KNEE
    (work / "manifest.json").write_bytes(suite._json(receipt))
    with pytest.raises(ValueError):
        suite.verify(work)


def test_snapshot_paths_and_required_roles():
    artifacts, sdk = suite._pins()
    assert {suite.GETUP, suite.PICO, suite.KNEE, "controller/last.pt", suite.MODEL, suite.XML, suite.URDF} <= artifacts.keys()
    assert len({artifacts[name] for name in (suite.GETUP, suite.KNEE, "controller/last.pt")}) == 3
    assert "assets/resource/pm01_edu.xml" in sdk
    for name in (*artifacts, *sdk):
        assert not Path(name).is_absolute() and ".." not in Path(name).parts

def test_mjcf_resolves_relative_and_absolute_meshes_before_string_compilation(tmp_path, monkeypatch):
    from pm01.multimotion_audit import read_pm01_mjcf

    assets = tmp_path / "suite/assets"
    assets.mkdir(parents=True)
    model = assets / "pm01_edu.xml"
    model.write_text(
        '<mujoco><asset><mesh file="../sdk/test.obj"/><mesh file="/existing/mesh.obj"/>'
        '<mesh name="inline"/></asset></mujoco>'
    )
    monkeypatch.chdir(tmp_path)
    xml = read_pm01_mjcf(model)
    assert [m.get("file") for m in xml.iter("mesh")] == [
        str(tmp_path / "suite/sdk/test.obj"), "/existing/mesh.obj", None
    ]
    assert "../sdk/test.obj" in model.read_text()
