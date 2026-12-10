"""Read the dimensions used by USD collision primitives in link coordinates."""

import numpy as np


def read_shapes(stage, root_path, names):
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    cache = UsdGeom.XformCache()
    root = stage.GetPrimAtPath(root_path)
    if not root:
        raise ValueError(f"Missing simulation root {root_path}")
    result = {}
    for link in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
        name = link.GetName()
        if name not in names or not link.HasAPI(UsdPhysics.RigidBodyAPI):
            continue
        if name in result:
            raise ValueError(f"Ambiguous link {name}")
        shapes = result[name] = []
        for prim in Usd.PrimRange(link, Usd.TraverseInstanceProxies()):
            if not prim.HasAPI(UsdPhysics.CollisionAPI) or not prim.IsA(UsdGeom.Gprim):
                continue
            owner = prim
            while owner != link and not owner.HasAPI(UsdPhysics.RigidBodyAPI):
                owner = owner.GetParent()
            if owner != link:
                continue
            xform, _ = cache.ComputeRelativeTransform(prim, link)
            center = np.asarray(xform.Transform(Gf.Vec3d(0.)))
            # Each column is one transformed local unit vector, including the USD scale op.
            axes = np.column_stack([xform.TransformDir(Gf.Vec3d.Axis(i)) for i in range(3)])
            if prim.IsA(UsdGeom.Cube):
                size = float(UsdGeom.Cube(prim).GetSizeAttr().Get())
                half = (.5 * size) * np.abs(axes).sum(axis=1)
            elif prim.IsA(UsdGeom.Sphere):
                size = float(UsdGeom.Sphere(prim).GetRadiusAttr().Get())
                half = size * np.linalg.norm(axes, axis=1)
            else:
                raise ValueError(f"Unexpected trunk collider type at {prim.GetPath()}: {prim.GetTypeName()}")
            authored = UsdGeom.Boundable(prim).GetExtentAttr().Get()
            shapes.append(dict(path=str(prim.GetPath()), primitive=prim.GetTypeName(), size_or_radius=size,
                               local_to_link_axes=axes.tolist(), center_m=center.tolist(),
                               authored_extent=None if authored is None else [list(v) for v in authored],
                               bounds_m=[(center - half).tolist(), (center + half).tolist()]))
    return result


def validate(shapes, expected):
    if shapes.keys() != expected.keys():
        raise ValueError(f"Missing trunk links {expected.keys() - shapes.keys()}")
    for name, primitives in expected.items():
        required = []
        for p in primitives:
            center, size = np.array(p["pos"]), np.array(p["size"])
            required.append(((center - size).tolist(), (center + size).tolist()))
        bounds = [s["bounds_m"] for s in shapes[name]]
        np.testing.assert_allclose(sorted(bounds, key=lambda b: b[1][2]),
                                   sorted(required, key=lambda b: b[1][2]), atol=.001, rtol=0,
                                   err_msg=f"Collision dimensions on {name}")
