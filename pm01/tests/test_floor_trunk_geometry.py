import mujoco
import numpy as np

from pm01.floor_trunk_geometry import TRUNK, training_trunk
from pm01.prepare_floor_trunk import geometry, replace_primitives


def trunk_xml(radius):
    # Explicit inertials keep the shape intervention independent of mass and inertia.
    bodies = "".join(
        f'<body name="{name}" pos="{index} 0 1"><freejoint/>'
        '<inertial pos="0 0 0" mass="1" diaginertia=".02 .02 .02"/>'
        f'<geom type="sphere" size="{radius}" pos=".01 0 .02"/></body>'
        for index, name in enumerate(TRUNK)
    )
    return '<mujoco><worldbody><geom type="plane" size="2 2 .1"/>' + bodies + '</worldbody></mujoco>'


def test_exchange_only_selected_physical_shapes(tmp_path):
    sdk_xml, training_xml = tmp_path / "sdk.xml", tmp_path / "train.xml"
    sdk_xml.write_text(trunk_xml(.10))
    training_xml.write_text(trunk_xml(.08))
    sdk = mujoco.MjModel.from_xml_path(str(sdk_xml))
    training = mujoco.MjModel.from_xml_path(str(training_xml))
    variant = training_trunk(sdk, training, sdk_xml)
    assert geometry(variant) == geometry(training)
    np.testing.assert_array_equal(variant.geom_size[0], sdk.geom_size[0])
    np.testing.assert_array_equal(variant.body_inertia, sdk.body_inertia)
    generated = tmp_path / "matched.xml"
    replace_primitives(training_xml, generated, geometry(training), geometry(sdk))
    assert geometry(mujoco.MjModel.from_xml_path(str(generated))) == geometry(sdk)


def test_scaled_usd_collision_uses_primitive_dimensions():
    import pytest
    pytest.importorskip("pxr.Usd")
    from pxr import Gf, Usd, UsdGeom, UsdPhysics
    from pm01.floor_trunk_bounds import read_shapes, validate

    stage = Usd.Stage.CreateInMemory()
    link = UsdGeom.Xform.Define(stage, "/Robot/LINK_TORSO_YAW")
    UsdPhysics.RigidBodyAPI.Apply(link.GetPrim())
    cube = UsdGeom.Cube.Define(stage, "/Robot/LINK_TORSO_YAW/lower")
    UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
    cube.GetSizeAttr().Set(1.)
    cube.AddTranslateOp().Set(Gf.Vec3d(0, 0, .04))
    cube.AddScaleOp().Set(Gf.Vec3f(.15, .17, .08))
    # The URDF importer authors a display extent that already includes the scale.
    cube.GetExtentAttr().Set([(-.075, -.085, -.04), (.075, .085, .04)])
    shapes = read_shapes(stage, "/Robot", ["LINK_TORSO_YAW"])
    validate(shapes, {"LINK_TORSO_YAW": [{"pos": [0., 0., .04], "size": [.075, .085, .04]}]})
    with pytest.raises(AssertionError):
        validate(shapes, {"LINK_TORSO_YAW": [{"pos": [0., 0., .04], "size": [.09, .085, .04]}]})
