"""Batched PM01 SDK dynamics and state features for a direct get-up command."""

import ctypes
import os
from pathlib import Path
import subprocess
import sysconfig

import mujoco
import numpy as np

from pm01.paths import digest
from pm01.roll_support_search import contact_region, support

GROUPS = ("knee", "arm", "leg", "trunk", "foot")


def features(sdk, data, previous):
    return np.r_[
        data.qpos[sdk.q] - sdk.offset,
        data.qvel[sdk.dq] / 8.0,
        previous * sdk.scale,
        data.xmat[sdk.base, 6:9],
        data.qvel[3:6] / 5.0,
        data.xpos[sdk.base, 2],
        data.qvel[2],
    ].astype(np.float32)


def measurements(sdk, data):
    contacts = sdk.floor_bodies(data)
    loads = support(sdk, data)
    return np.array(
        [*[loads[k] for k in GROUPS], bool(contacts and contacts <= sdk.feet), np.linalg.norm(data.qvel[:2])],
        np.float32,
    )


def build(cache):
    src = Path(__file__).with_name("sdk_getup_step.cc")
    lib = Path(mujoco.__file__).parent
    so = lib / ("libmujoco.so." + mujoco.__version__)
    key = digest(src)[:16] + "-" + digest(so)[:12] + "-" + sysconfig.get_platform()
    cache.mkdir(parents=True, exist_ok=True)
    obj = cache / (key + ".so")
    if not obj.exists():
        tmp = cache / (key + f".{os.getpid()}.so")
        subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-O2",
                "-g1",
                "-ffp-contract=off",
                "-fopenmp",
                "-fPIC",
                "-shared",
                str(src),
                "-I" + str(lib / "include"),
                str(so),
                "-Wl,-rpath," + str(lib),
                "-o",
                str(tmp),
            ],
            check=True,
        )
        tmp.replace(obj)
    return obj


class SDKBatch:
    def __init__(self, sdk, n, threads, cache, *, include_planar=False, include_contacts=False):
        self.sdk = sdk
        self.lib = ctypes.CDLL(str(build(cache)))
        self.stepper = self.lib.pm01_step
        ptr = ctypes.c_void_p
        self.stepper.argtypes = [
            ptr,
            ptr,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ptr,
            ptr,
            ptr,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_double,
            ptr,
            ptr,
            ptr,
        ]
        self.stepper.restype = ctypes.c_int
        self.threads = threads
        self.data = [mujoco.MjData(sdk.m) for _ in range(n)]
        self.addrs = (ptr * n)(*[d._address for d in self.data])
        self.ids = np.asarray([sdk.q, sdk.dq, sdk.act], np.int32, order="C")
        self.drives = np.asarray([sdk.offset, sdk.scale, sdk.kp, sdk.kd], np.float64, order="C")
        self.regions = np.zeros(sdk.m.nbody, np.int32)
        for b in range(1, sdk.m.nbody):
            self.regions[b] = GROUPS.index("foot" if b in sdk.feet else contact_region(sdk.m.body(b).name))
        self.previous = np.zeros((n, 24))
        if include_contacts and include_planar:
            raise ValueError("Specify one extended observation layout")
        self.contact_groups = None
        if include_contacts:
            groups = np.ascontiguousarray(sdk.contact_state.geom_group, dtype=np.int32)
            if groups.shape != (sdk.m.ngeom,) or (groups < -1).any() or (groups >= 5).any():
                raise ValueError("Expected one bilateral contact group per SDK geometry")
            self.contact_groups = groups
        self.out = np.zeros((n, 95 if include_contacts else 90), np.float32)
        self.columns = 95 if include_contacts else 90 if include_planar else 87

    def reset_one(self, i, qpos, qvel, previous):
        data = self.data[i]
        mujoco.mj_resetData(self.sdk.m, data)
        data.qpos[:] = qpos
        data.qvel[:] = qvel
        self.previous[i] = previous
        mujoco.mj_forward(self.sdk.m, data)

    def step(self, action=None):
        if action is not None:
            action = np.asarray(action, dtype=np.float64)
            if (
                action.shape != self.previous.shape
                or not np.isfinite(action).all()
                or np.abs(action).max() > 20.00001
            ):
                raise ValueError("Invalid SDK batch action")
            self.previous[:] = action
        s = self.sdk
        failed = self.stepper(
            s.m._address,
            self.addrs,
            len(self.data),
            self.threads,
            0 if action is None else 10,
            self.ids.ctypes.data,
            self.drives.ctypes.data,
            self.regions.ctypes.data,
            s.base,
            s.floor,
            s.weight_n,
            self.previous.ctypes.data,
            self.contact_groups.ctypes.data if self.contact_groups is not None else None,
            self.out.ctypes.data,
        )
        if failed & 2:
            raise ValueError("Invalid rigid SDK contact or constraint range (see simulator log)")
        if failed:
            raise FloatingPointError("Invalid native SDK state or interrupted simulation clock")
        return self.out[:, : self.columns].copy()
