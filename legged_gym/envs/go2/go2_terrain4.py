"""Extended-terrain Go2 task with dense foot-level stair progress shaping.

The 48D blind actor has to place its feet on higher treads before the trunk can
rise.  The base-only stair potential in Go2Terrain3 is therefore sparse on the
0.21-0.26 m risers of rows 16-23.  This subclass adds a second, foot-level
potential that rewards each foot reaching a higher (or, for stairs_down, lower)
tread while translating along the commanded direction.  Observation, action and
deployment interfaces are unchanged.
"""
import torch

from legged_gym.envs.go2.go2_terrain3 import Go2Terrain3


class Go2Terrain4(Go2Terrain3):
    def _init_buffers(self):
        super()._init_buffers()
        self._feet_stairs_potential_max = torch.zeros(
            (self.num_envs, self.feet_indices.shape[0]),
            device=self.device, dtype=torch.float32)
        self._feet_stairs_progress_delta = torch.zeros(
            self.num_envs, device=self.device, dtype=torch.float32)

    def reset_idx(self, env_ids):
        super().reset_idx(env_ids)
        self._feet_stairs_potential_max[env_ids] = 0.0
        self._feet_stairs_progress_delta[env_ids] = 0.0

    def _post_physics_step_callback(self):
        super()._post_physics_step_callback()
        ground = self._foot_ground_height()
        sign = (self._stairs_up_mask.float() -
                self._stairs_down_mask.float()).unsqueeze(1)
        stairs = self._stairs_mask.unsqueeze(1).float()
        potential = ground * sign * stairs
        increment = (potential - self._feet_stairs_potential_max).clamp(
            min=0.0) * stairs
        self._feet_stairs_potential_max = torch.maximum(
            self._feet_stairs_potential_max, potential)
        commands = self.commands[:, :2]
        norm = torch.norm(commands, dim=1)
        active_xy = norm > 0.1
        direction = commands / norm.clamp(min=1e-6).unsqueeze(1)
        along = (self.base_lin_vel[:, :2] * direction).sum(dim=1)
        gate = active_xy & (along > 0.05)
        self._feet_stairs_progress_delta[:] = (
            increment.mean(dim=1) * gate.float() / self.dt)

    def _reward_feet_stairs_progress(self):
        return self._feet_stairs_progress_delta
