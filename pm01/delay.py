import torch


class TargetDelay:
    """Two stored commands per environment; resets affect only that environment."""

    def __init__(self, q, seed, *, uniform=False, count_frames=False):
        self.old = q.clone()
        self.older = q.clone()
        self.uninitialized = torch.ones_like(q[:, :1], dtype=torch.bool)
        self.ticks = torch.zeros_like(q[:, :1], dtype=torch.long)
        self.rng = torch.Generator(device=q.device).manual_seed(seed)
        self.mode = None
        self.thresholds = (1 / 3, 2 / 3) if uniform else (0.5, 0.8)
        self.frame_counts = torch.zeros(3, device=q.device, dtype=torch.long) if uniform or count_frames else None
        self.delay_bins = torch.arange(3, device=q.device) if self.frame_counts is not None else None

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self.uninitialized[ids] = True
        if self.mode is None:
            draws = torch.rand(self.ticks[ids].shape, device=self.ticks.device, generator=self.rng)
            first, second = self.thresholds
            self.ticks[ids] = (draws >= first).long() + (draws >= second).long()
        else:
            self.ticks[ids] = self.mode

    def apply(self, target, measured):
        if self.frame_counts is not None:
            self.frame_counts.add_((self.ticks == self.delay_bins).sum(dim=0))
        old = torch.where(self.uninitialized, measured, self.old)
        older = torch.where(self.uninitialized, measured, self.older)
        delayed = torch.where(self.ticks == 0, target, torch.where(self.ticks == 1, old, older))
        self.older.copy_(old)
        self.old.copy_(target)
        self.uninitialized.zero_()
        target.copy_(delayed)

    def install(self, env):
        term = env.env.action_manager.get_term("joint_pos")
        robot = env.env.scene["robot"]
        assert robot.joint_names == term._joint_names
        original_reset, original_process = term.reset, term.process_actions

        def reset(env_ids=None):
            result = original_reset(env_ids)
            self.reset(env_ids)
            return result

        def process(actions):
            original_process(actions)
            self.apply(term.processed_actions, robot.data.joint_pos)

        term.reset, term.process_actions = reset, process
        self.reset()
