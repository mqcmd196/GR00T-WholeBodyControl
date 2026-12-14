"""Fine-tune the two output layers of SONIC while retaining parent actions on old motions."""

import copy
import os

import torch

from pm01.learning import StageCallback, Trainer
from pm01.paths import WORK, read, write
from pm01.walk_sampling import install_counts


class RetainedTrainer(Trainer):
    def create_optimizer(self):
        if self.optimizer is not None:
            return super().create_optimizer()
        self.spec = read(WORK / "daily.json")
        initial = torch.load(WORK / "distill/last.pt", weights_only=True, map_location="cpu", mmap=True)
        self.model.value_model.load_state_dict(initial["critic"], strict=True)
        self.model.policy.requires_grad_(False)
        decoder = self.model.policy.actor_module.decoders["g1_dyn"].module
        scope = self.spec.get("decoder_scope", "output")
        if scope not in ("output", "all"):
            raise ValueError("Expected output or all for decoder_scope")
        if scope == "all":
            decoder.requires_grad_(True)
        for layer in (decoder[-3], decoder[-1]):
            if not isinstance(layer, torch.nn.Linear):
                raise ValueError("Unexpected SONIC output layers")
            layer.requires_grad_(True)
        # The base trainer restores the supplied SONIC actor before optimizer construction.
        optimizer = super().create_optimizer()
        self.parent = copy.deepcopy(self.model.policy).eval().requires_grad_(False)
        self.existing = None
        self.new_keys = set(self.spec["new_activities"])
        return optimizer

    def _rollout_step(self, model, obs_dict):
        self.original_frames = []
        return super()._rollout_step(model, obs_dict)

    def policy_step(self, policy_model, obs_dict, cur_dones=None):
        command = self.env.motion_command
        if self.existing is None:
            names = command.motion_lib.curr_motion_keys
            if not self.new_keys.issubset(names):
                raise ValueError("New training recordings missing in motion sampler")
            self.existing = torch.tensor(
                [key not in self.new_keys for key in names], device=command.motion_ids.device
            )
        self.original_frames.append(self.existing[command.motion_ids])
        return super().policy_step(policy_model, obs_dict, cur_dones)

    @torch.no_grad()
    def _get_rollout_data(self, obs_keys):
        data = super()._get_rollout_data(obs_keys)
        old = torch.stack(self.original_frames, dim=1)
        if old.shape != data["padding_mask"].shape:
            raise ValueError("Motion identity does not align with the PPO rollout")
        self.parent.to(old.device)
        obs = data["all_obs_dict"]
        labels = []
        for start in range(0, len(old), 128):
            chunk = {k: obs[k][start : start + 128] for k in ("tokenizer", "actor_obs")}
            labels.append(self.parent(chunk))
        data["parent_actions"] = torch.cat(labels)
        data["original_frames"] = old
        self.loss_sum = torch.zeros((), device=old.device)
        self.batches = 0
        return data

    def _get_mb_rollout_data(self, rollout_data, micro_batch_inds):
        mb = super()._get_mb_rollout_data(rollout_data, micro_batch_inds)
        for name in ("parent_actions", "original_frames"):
            mb[name] = rollout_data[name][micro_batch_inds]
        return mb

    def _compute_loss(self, forward_results, mb_rollout_data):
        results = super()._compute_loss(forward_results, mb_rollout_data)
        policy = forward_results["policy_results"]
        mask = mb_rollout_data["original_frames"] & ~mb_rollout_data["mb_padding_mask"]
        err = (policy["action_mean"] - mb_rollout_data["parent_actions"]) / policy["action_std"].detach()
        if err.shape[:-1] != mask.shape:
            raise ValueError("Parent labels do not match policy output")
        loss = err.square().mean(dim=-1).masked_fill(~mask, 0).sum() / mask.sum().clamp_min(1)
        results["loss"] = results["loss"] + self.spec["retention_weight"] * loss
        self.loss_sum += loss.detach()
        self.batches += 1
        return results

    def append_to_log_dict(self, log_dict):
        super().append_to_log_dict(log_dict)
        log_dict["daily/parent_action_mse_normalized"] = (self.loss_sum / self.batches).item()


class ActivityCallback(StageCallback):
    def on_train_begin(self, args, state, control, **kw):
        super().on_train_begin(args, state, control, **kw)
        keys = read(WORK / "daily.json")["new_activities"]
        self.counts = install_counts(kw["env"], keys)
        self.keys = sorted(keys)
        previous = self.out / f"activity-{self.offset}.json"
        if self.offset:
            saved = read(previous)
            if saved["keys"] != self.keys:
                raise ValueError("Training motion list changed during resume")
            self.counts.copy_(self.counts.new_tensor(saved["counts"]))

    def on_step_end(self, args, state, control, **kw):
        step = self.offset + state.global_step
        if step == 1 or step % int(os.environ["PM01_SAVE_EVERY"]) == 0:
            totals = self.counts.tolist()
            write(
                self.out / f"activity-{step}.json",
                dict(keys=self.keys, counts=totals, columns="baseline pool, followed by sorted keys"),
            )
            self.run.log(dict(update=step, new_draws=sum(totals[0][1:]), new_frames=sum(totals[1][1:])))
        return super().on_step_end(args, state, control, **kw)


class FloorStartCallback(ActivityCallback):
    def on_train_begin(self, args, state, control, **kw):
        from pm01.stationary_floor_sampling import StationaryFloorStarts

        super().on_train_begin(args, state, control, **kw)
        command = kw["env"].motion_command
        lib = command.motion_lib
        plan = read(WORK / "floor_resets.json")
        keys = list(lib.curr_motion_keys)
        device = command.motion_ids.device
        lengths = lib.get_motion_num_steps(torch.arange(len(keys), device=device)).tolist()
        if command.cfg.use_paired_motions or command._multi_object_mode or command.cfg.start_from_first_frame:
            raise ValueError("Stationary floor sampling needs the ordinary training motion sampler")
        self.rest = StationaryFloorStarts(keys, lengths, plan["phases"], plan["probability"], device)
        self.reset_phases = plan["phases"]
        if self.offset:
            prior = read(self.out / f"floor-resets-{self.offset}.json")
            if (
                prior["keys"] != keys
                or prior["phases"] != self.reset_phases
                or prior["probability"] != self.rest.probability
            ):
                raise ValueError("Stationary floor reset recipe differs from the resumed checkpoint")
            self.rest.counts.copy_(self.rest.counts.new_tensor(prior["counts"]))
            self.rest.verified = prior["physics_checks"]
        command.stationary_start_sampler = self.rest

    def on_step_end(self, args, state, control, **kw):
        step = self.offset + state.global_step
        if step == 1 or step % int(os.environ["PM01_SAVE_EVERY"]) == 0:
            applied = int(self.rest.counts.sum().item())
            if step > 1 and (not applied or self.rest.check_next_write):
                raise RuntimeError("No verified stationary floor reset in the last training interval")
            write(
                self.out / f"floor-resets-{step}.json",
                dict(
                    keys=self.rest.keys,
                    phases=self.reset_phases,
                    probability=self.rest.probability,
                    counts=self.rest.counts.tolist(),
                    physics_checks=self.rest.verified,
                    applied=applied,
                ),
            )
            self.run.log(dict(update=step, stationary_floor_resets=applied))
            self.rest.check_next_write = True
        return super().on_step_end(args, state, control, **kw)


class FloorSupportCallback(FloorStartCallback):
    def on_train_begin(self, args, state, control, **kw):
        super().on_train_begin(args, state, control, **kw)
        self.previous_support_counts = None
        if self.offset:
            self.previous_support_counts = read(self.out / f"floor-support-{self.offset}.json")

    def on_step_end(self, args, state, control, **kw):
        step = self.offset + state.global_step
        if step == 1 or step % int(os.environ["PM01_SAVE_EVERY"]) == 0:
            support = kw["env"].motion_command.pm01_floor_support
            if self.previous_support_counts is not None:
                if self.previous_support_counts["bodies"] != support.names:
                    raise ValueError("Support body ordering changed during resume")
                support.counts += support.counts.new_tensor(self.previous_support_counts["counts"])
                self.previous_support_counts = None
            counts = support.counts.tolist()
            write(self.out / f"floor-support-{step}.json", dict(
                bodies=support.names, rows=["expected", "near", "credited"], counts=counts,
            ))
            self.run.log(dict(update=step, support_reference=sum(counts[0]), support_credited=sum(counts[2])))
        return super().on_step_end(args, state, control, **kw)


class PelvisFloorCallback(FloorSupportCallback):
    """Read back the measured floor teacher inputs and the weights they update."""

    def on_step_end(self, args, state, control, **kw):
        step = self.offset + state.global_step
        if step == 1 or step % int(os.environ["PM01_SAVE_EVERY"]) == 0:
            from pm01.direct_teacher_observations import measured_pelvis_vertical

            env = kw["env"].env
            actor = kw["model"].policy.actor_module
            if actor.specs["measured_pelvis_vertical"][2] != (2,):
                raise RuntimeError("The physical pelvis state is missing from the training tokenizer")
            measured = measured_pelvis_vertical(env)
            robot = env.scene["robot"]
            z = robot.root_physx_view.get_root_transforms()[:, 2] - env.scene.env_origins[:, 2]
            torch.testing.assert_close(measured[:, 0], z, rtol=0, atol=1e-5)
            norms = actor.network[0].weight[:, -2:].detach().norm(dim=0)
            if not torch.isfinite(measured).all() or not torch.isfinite(norms).all() or (norms <= 0).any():
                raise RuntimeError("Missing physical values or learned pelvis input weights")
            record = dict(update=step, environments=len(z), ranges=[measured.amin(0).tolist(), measured.amax(0).tolist()],
                          input_weight_norms=norms.tolist(), physical_height_verified=True)
            write(self.out / f"pelvis-state-{step}.json", record)
            self.run.log(dict(update=step, pelvis_height_weight=norms[0].item(), pelvis_speed_weight=norms[1].item()))
        return super().on_step_end(args, state, control, **kw)


class FadingPelvisSupportCallback(PelvisFloorCallback):
    """Give the low-pose teacher a temporary physical aid, then train it without the aid."""

    def on_train_begin(self, args, state, control, **kw):
        from pm01.floor_assistance import TrainingPelvisSupport

        super().on_train_begin(args, state, control, **kw)
        rows = read(WORK / "lying-training-panel.json")["motions"]
        if not rows or any(r["split"] != "train" or r["family"] != "floor" for r in rows):
            raise ValueError("Virtual support requires an exclusively floor-training panel")
        self.support = TrainingPelvisSupport(kw["env"], {row["key"] for row in rows}, self.offset + 1)
        self.support.install()
        self.support_start = self.offset

    def on_step_end(self, args, state, control, **kw):
        from pm01.floor_assistance import assistance_scale

        step = self.offset + state.global_step
        # Also record the last assisted rollout and the first fully unassisted one.
        if step in (1, 1199, 1200) or step % int(os.environ["PM01_SAVE_EVERY"]) == 0:
            s = self.support.receipt()
            s.update(update=step, counts_since_update=self.support_start)
            write(self.out / f"assistance-{step}.json", s)
            self.run.log(dict(update=step, pelvis_assistance_scale=s["scale"],
                              pelvis_assisted_frames=s["applied_frames"]))
        self.support.scale = assistance_scale(step + 1)
        # At the release boundary confirm that the preceding substep's force has cleared.
        self.support.capture_readback = True
        return super().on_step_end(args, state, control, **kw)


class FloorLiftCallback(FadingPelvisSupportCallback):
    """Record the actual COM ascent on low, rising training frames."""

    def on_step_end(self, args, state, control, **kw):
        step = self.offset + state.global_step
        if step == 1 or step % int(os.environ["PM01_SAVE_EVERY"]) == 0:
            tracker = kw["env"].motion_command.pm01_floor_lift
            active, descending, credited, reached = tracker.counts.tolist()
            actual, reference, reward = tracker.sums.tolist()
            if (not 0 < credited <= active or descending + credited > active or reached > active - descending
                    or tracker.readback is None or not (0 < reward <= credited + .01)):
                raise RuntimeError("Unexpected physically applied floor lift credit")
            write(self.out / f"floor-lift-{step}.json", dict(update=step, active=active, descending=descending,
                  credited=credited, reached=reached, actual_vz_sum=actual, reference_vz_sum=reference,
                  reward_sum=reward, exercise_active_and_credited=tracker.exercise_counts.tolist(),
                  velocity_readback_max_error=tracker.readback, since_update=self.offset))
            self.run.log(dict(update=step, floor_lift_active_frames=active, floor_lift_credit=reward / active))
        return super().on_step_end(args, state, control, **kw)


class FloorClearanceCallback(FloorLiftCallback):
    """Measure collision clearance before and after stationary training resets."""

    def on_train_begin(self, args, state, control, **kw):
        # Collision queries use MuJoCo geometry only. Kit may bundle a different
        # CFFI version from the system GLFW renderer.
        os.environ.setdefault("MUJOCO_GL", "disable")
        from pm01.floor_clearance_reset import FloorClearanceReset

        super().on_train_begin(args, state, control, **kw)
        self.rest.clearance = FloorClearanceReset(kw["env"].motion_command)

    def on_step_end(self, args, state, control, **kw):
        step = self.offset + state.global_step
        if step == 1 or step % int(os.environ["PM01_SAVE_EVERY"]) == 0:
            clearance = self.rest.clearance
            receipt = clearance.receipt()
            if not receipt["aligned"] or not receipt["readbacks"] or clearance.check_next:
                raise RuntimeError("Missing physical readback of the stationary reset height")
            write(self.out / f"clearance-{step}.json", dict(update=step, since_update=self.offset, **receipt))
            self.run.log(dict(update=step, aligned_floor_resets=receipt["aligned"],
                              resets_with_penetration_over_5mm=receipt["raw_below_minus_5mm"]))
            clearance.check_next = True
        return super().on_step_end(args, state, control, **kw)


class FloorPlacementCallback(FloorClearanceCallback):
    def on_step_end(self, args, state, control, **kw):
        step = self.offset + state.global_step
        if step == 1 or step % int(os.environ["PM01_SAVE_EVERY"]) == 0:
            placement = kw["env"].motion_command.pm01_rise_placement
            record = placement.receipt()
            write(self.out / f"floor-placement-{step}.json", dict(update=step, **record))
            self.run.log(dict(update=step, floor_com_ankle_rms_m=record["rms_error_m"],
                              floor_placement_rising_frames=record["active"]))
            placement.check_next = True
        return super().on_step_end(args, state, control, **kw)


class FloorContactStateCallback(FloorClearanceCallback):
    """Count observed contact loads once per physical control tick."""

    def on_train_begin(self, args, state, control, **kw):
        from pm01.floor_contact_state import GROUPS, measured_contact_loads

        super().on_train_begin(args, state, control, **kw)
        env = kw["env"].env
        term = env.action_manager.get_term("joint_pos")
        original = term.process_actions
        self.loaded = torch.zeros(len(GROUPS), device=env.device, dtype=torch.long)
        self.clipped = torch.zeros_like(self.loaded)
        self.load_frames = 0
        self.load_checks = []
        self.check_contact = True

        def process(actions):
            loads = measured_contact_loads(env)
            self.loaded += (loads.abs() >= .1).sum(dim=0)
            self.clipped += (loads.abs() >= 2.).sum(dim=0)
            self.load_frames += len(loads)
            if self.check_contact:
                live = env.episode_length_buf > 0
                if live.any():
                    tracker = env.pm01_contact_state
                    view = tracker.sensor.contact_physx_view
                    forces = view.get_net_contact_forces(dt=env.physics_dt).reshape(len(loads), -1, 3)
                    physical = tracker.fractions(forces).clamp(-2, 2)
                    error = (physical[live] - loads[live]).abs().amax().item()
                    if not 0 <= error < 1e-4:
                        raise RuntimeError(f"PhysX regional contact discrepancy {error} body weights")
                    self.load_checks.append(error)
                    self.check_contact = False
            original(actions)

        term.process_actions = process

    def on_step_end(self, args, state, control, **kw):
        from pm01.floor_contact_state import GROUPS

        step = self.offset + state.global_step
        if step == 1 or step % int(os.environ["PM01_SAVE_EVERY"]) == 0:
            actor = kw["model"].policy.actor_module
            if actor.specs["measured_contact_loads"][2] != (len(GROUPS),):
                raise RuntimeError("The physical contact observation is missing from the actor input")
            norm = actor.network[0].weight[:, -2-len(GROUPS):-2].detach().norm(dim=0)
            if not self.load_checks or not torch.isfinite(norm).all() or (norm <= 0).any():
                raise RuntimeError("Missing contact readback or untrained contact weights")
            receipt = dict(update=step, groups=GROUPS, control_frames=self.load_frames,
                           loaded_frames=self.loaded.tolist(), clipped_frames=self.clipped.tolist(),
                           readback_errors_bw=self.load_checks, weight_norms=norm.tolist())
            write(self.out / f"regional-loads-{step}.json", receipt)
            self.run.log(dict(update=step, regional_contact_control_frames=self.load_frames,
                              regional_contact_min_weight=norm.min().item()))
            self.check_contact = True
        return super().on_step_end(args, state, control, **kw)


class FloorTrunkGeometryCallback(FloorContactStateCallback):
    """Read the four training collision bounds from the live stage once before rollouts."""

    def on_train_begin(self, args, state, control, **kw):
        super().on_train_begin(args, state, control, **kw)
        from pm01.floor_trunk_bounds import read_shapes, validate

        root = "/World/envs/env_0"
        expected = read(WORK / "trunk-geometry.json")["expected"]
        shapes = read_shapes(kw["env"].env.sim.stage, root, expected)
        write(self.out / "trunk-geometry-live.json", dict(shapes=shapes, environment=root,
              bounds_m={name: [s["bounds_m"] for s in group] for name, group in shapes.items()}))
        validate(shapes, expected)


class FloorNeighborStartsCallback(FloorTrunkGeometryCallback):
    """Broaden stationary resets only on donor recordings with verified physical rises."""

    def on_train_begin(self, args, state, control, **kw):
        from pm01.floor_transfer_resets import NeighborFloorStarts

        super().on_train_begin(args, state, control, **kw)
        self.rest.neighbor_starts = NeighborFloorStarts(kw["env"].motion_command, read(WORK / "neighbor-starts.json"))

    def on_step_end(self, args, state, control, **kw):
        step = self.offset + state.global_step
        if step == 1 or step % int(os.environ["PM01_SAVE_EVERY"]) == 0:
            sampler = self.rest.neighbor_starts
            receipt = sampler.receipt()
            used = sum(receipt["counts"])
            if step > 1 and (min(receipt["counts"]) == 0 or not receipt["readbacks"]
                             or used >= receipt["eligible"] or receipt["max_joint_change_rad"] == 0):
                raise RuntimeError("Neighbor starts lack exposure, original controls, or physical readback")
            write(self.out / f"neighbor-starts-{step}.json", dict(update=step, **receipt))
            self.run.log(dict(update=step, neighbor_selected=used, neighbor_eligible=receipt["eligible"]))
            sampler.check_next = True
        return super().on_step_end(args, state, control, **kw)


class FloorTiltRateCallback(FloorTrunkGeometryCallback):
    """Save actual tilt tracking credit and independently measured angular rates."""

    def on_train_begin(self, args, state, control, **kw):
        super().on_train_begin(args, state, control, **kw)
        command = kw["env"].motion_command
        if hasattr(command, "pm01_floor_tilt"):
            del command.pm01_floor_tilt

    def on_step_end(self, args, state, control, **kw):
        step = self.offset + state.global_step
        if step == 1 or step % int(os.environ["PM01_SAVE_EVERY"]) == 0:
            tracker = kw["env"].motion_command.pm01_floor_tilt
            receipt = tracker.receipt()
            active, slow, credited = map(sum, zip(*receipt["counts"], strict=True))
            if not (0 < active <= receipt["frames"] and slow <= active and 0 < credited <= active
                    and 0 < receipt["sums"][3] <= credited + .01 and receipt["readbacks"]):
                raise RuntimeError("Floor tilt-rate reward is missing its physical exposure or readback")
            write(self.out / f"tilt-rate-{step}.json", dict(update=step, **receipt))
            self.run.log(dict(update=step, floor_tilt_active=active, floor_tilt_slow=slow,
                              floor_tilt_mean_credit=receipt["sums"][3] / active))
            tracker.check_next = True
        return super().on_step_end(args, state, control, **kw)
