"""Exercise the loader dispatch before any robot-specific motion conversion."""

from types import SimpleNamespace

import numpy as np
import pytest


@pytest.mark.parametrize(
    ("count", "parallel", "expect_manager"), [(1, True, False), (129, False, False), (129, True, True)]
)
def test_inline_motions_do_not_create_a_manager_socket(count, parallel, expect_manager, monkeypatch):
    import torch

    from gear_sonic.utils.motion_lib import motion_lib_base as lib

    class ManagerStarted(Exception):
        pass

    class LoadedInline(Exception):
        pass

    def unexpected_socket():
        raise ManagerStarted

    def inline(*args):
        assert args[-2:] == (None, 0)
        assert len(args[0]) == count
        raise LoadedInline

    monkeypatch.setattr(lib.mp, "cpu_count", lambda: 32)
    monkeypatch.setattr(lib.mp, "Manager", unexpected_socket)
    monkeypatch.setattr(lib.resource, "getrlimit", lambda *_: (1048576, 1048576))
    monkeypatch.setattr(torch, "set_num_threads", lambda *_: None)
    stub = SimpleNamespace(
        skeleton_tree=SimpleNamespace(node_names=["root"]),
        num_envs=count,
        use_adaptive_sampling=False,
        _num_unique_motions=count,
        _device="cpu",
        _motion_data_keys=np.arange(count),
        _motion_data_list=np.arange(count),
        _sampling_prob=torch.ones(count),
        smpl_data=None,
        object_data=None,
        soma_data=None,
        multi_thread=parallel,
        randomize_upper_body_poses=False,
        fix_height=None,
        load_motion_with_skeleton=inline,
    )
    with pytest.raises(ManagerStarted if expect_manager else LoadedInline):
        lib.MotionLibBase.load_motions(stub, random_sample=False)
