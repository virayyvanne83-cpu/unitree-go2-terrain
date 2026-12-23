"""Terrain curriculum v3 for the Go2 blind actor.

Adds directed-progress and stair-climb curriculum criteria, stair-aware foot
clearance targets, a terrain-elevation progress reward, and low-difficulty
replay environments. The 48D observation and 12D action interfaces match
Go2Terrain so existing deployment and sim-to-sim tooling still applies.
"""
import torch

from legged_gym.envs.go2.go2_terrain import Go2Terrain


class Go2Terrain3(Go2Terrain):
    def _init_buffers(self):
        super()._init_buffers()
        atlas = self.terrain_atlas
        self._stairs_step_table = torch.tensor(
            [atlas.stairs_step_height(level) for level in range(atlas.num_rows)],
            device=self.device, dtype=torch.float32)
        names = [atlas.families[int(index)] for index in self.terrain_types.cpu().tolist()]
        self._stairs_up_mask = torch.tensor(
            [name == "stairs_up" for name in names], device=self.device, dtype=torch.bool)
        self._stairs_down_mask = torch.tensor(
            [name == "stairs_down" for name in names], device=self.device, dtype=torch.bool)
        self._stairs_mask = self._stairs_up_mask | self._stairs_down_mask
        self._episode_directed_progress = torch.zeros(self.num_envs, device=self.device)
        self._episode_xy_active_steps = torch.zeros(self.num_envs, device=self.device)
        self._stairs_max_potential = torch.zeros(self.num_envs, device=self.device)
        self._episode_stairs_climb = torch.zeros(self.num_envs, device=self.device)
        self._stairs_progress_delta = torch.zeros(self.num_envs, device=self.device)
        fraction = float(getattr(self.cfg.terrain, "curriculum_replay_fraction", 0.0))
        self._replay_envs = torch.zeros(self.num_envs, dtype=torch.bool,
                                        device=self.device)
        if fraction > 0.0:
            stride = max(1, int(round(1.0 / fraction)))
            self._replay_envs[::stride] = True

    @staticmethod
    def _empty_metrics():
        metrics = Go2Terrain._empty_metrics()
        metrics.update({
            "terrain_directed_progress_mean": 0.0,
            "terrain_stairs_progress_rate": 0.0,
            "terrain_replay_fraction": 0.0,
        })
        return metrics

    def _post_physics_step_callback(self):
        super()._post_physics_step_callback()
        commands = self.commands[:, :2]
        norm = torch.norm(commands, dim=1)
        active_xy = norm > 0.1
        direction = commands / norm.clamp(min=1e-6).unsqueeze(1)
        along = (self.base_lin_vel[:, :2] * direction).sum(dim=1)
        self._episode_directed_progress += along * self.dt * active_xy.float()
        self._episode_xy_active_steps += active_xy.float()

        ground = self._base_ground_height()
        sign = self._stairs_up_mask.float() - self._stairs_down_mask.float()
        potential = ground * sign * self._stairs_mask.float()
        increment = (potential - self._stairs_max_potential).clamp(min=0.0)
        increment = increment * self._stairs_mask.float()
        self._stairs_max_potential = torch.maximum(
            self._stairs_max_potential, potential)
        commanded_only = bool(getattr(
            self.cfg.terrain, "curriculum_stairs_commanded", True))
        if commanded_only:
            gate = active_xy & (along > 0.05)
        else:
            gate = torch.ones_like(active_xy)
        increment = increment * gate.float()
        self._episode_stairs_climb += increment
        self._stairs_progress_delta[:] = increment / self.dt

    def _update_curriculum(self, env_ids):
        terrain = self.cfg.terrain
        steps = self.episode_length_buf[env_ids].float()
        active = self.episode_active_steps[env_ids]
        active_safe = active.clamp(min=1.0)
        mean_lin = self.episode_track_lin_sum[env_ids] / active_safe
        mean_ang = self.episode_track_ang_sum[env_ids] / active_safe
        directed = self._episode_directed_progress[env_ids]
        stairs_progress = self._episode_stairs_climb[env_ids]
        valid = steps > 0
        had_xy_command = self._episode_xy_active_steps[env_ids] > 0
        timeout = self.time_out_buf[env_ids]
        boundary = self._boundary_buf[env_ids]
        fail = valid & self._physical_fail_buf[env_ids]
        completed = valid & timeout
        levels = self.terrain_levels[env_ids]
        flat = levels == 0
        lin_thresh = torch.where(
            flat,
            torch.full_like(mean_lin, float(terrain.curriculum_flat_lin_threshold)),
            torch.full_like(mean_lin, float(terrain.curriculum_terrain_lin_threshold)))
        ang_thresh = torch.where(
            flat,
            torch.full_like(mean_ang, float(terrain.curriculum_flat_ang_threshold)),
            torch.full_like(mean_ang, float(terrain.curriculum_terrain_ang_threshold)))
        min_steps = float(terrain.curriculum_min_episode_s) / self.dt
        min_active = float(terrain.curriculum_min_active_s) / self.dt
        success = (completed & (steps >= min_steps) &
                   (active >= min_active) & (mean_lin >= lin_thresh) &
                   (mean_ang >= ang_thresh) & (~fail))
        if getattr(terrain, "curriculum_min_travel", 0):
            # Pure-turn commands have no direction to make linear progress in.
            # Requiring travel for them made high-level pure-turn episodes
            # unable to ever count as success.
            needs_travel = (levels >= terrain.resume_level) & had_xy_command
            if getattr(terrain, "curriculum_directed_progress", True):
                travel_ok = directed >= float(terrain.curriculum_min_travel)
            else:
                travel_ok = self.max_excursion[env_ids] >= terrain.curriculum_min_travel
            success &= ~needs_travel | travel_ok

        stairs_valid = valid & self._stairs_mask[env_ids] & had_xy_command
        if getattr(terrain, "curriculum_stairs_min_steps", 0):
            step_height = self._stairs_step_table[levels]
            required_climb = float(terrain.curriculum_stairs_min_steps) * step_height
            stairs_ok = ((~self._stairs_mask[env_ids]) | (~had_xy_command) |
                         (stairs_progress >= required_climb))
            success &= stairs_ok
        else:
            stairs_ok = torch.ones_like(valid)

        required = int(terrain.curriculum_success_streak)
        zeros = torch.zeros_like(levels)
        old_streak = self.episode_success_streak[env_ids]
        replay_fraction = float(getattr(terrain, "curriculum_replay_fraction", 0.0))
        replay_selected = (self._replay_envs[env_ids] & valid & torch.tensor(
            terrain.curriculum, device=self.device, dtype=torch.bool)) if (
                terrain.curriculum and replay_fraction > 0.0) else torch.zeros_like(valid)
        streak = torch.where(
            success, old_streak + 1,
            torch.where(valid, zeros, old_streak))
        streak = torch.clamp(streak, max=max(1, required))
        can_promote = (success & (streak >= required) &
                       (levels < self.terrain_atlas.num_rows - 1) &
                       (~replay_selected))
        new_levels = levels
        promote = zeros.new_zeros(levels.shape, dtype=torch.bool)
        demote = zeros.new_zeros(levels.shape, dtype=torch.bool)
        if terrain.curriculum:
            new_levels = torch.where(can_promote, levels + 1, levels)
            demote = fail & (new_levels > 0) & bool(terrain.demote_on_failure) & (~replay_selected)
            new_levels = torch.where(demote, new_levels - 1, new_levels)
            if replay_selected.any():
                low_max = max(1, min(int(terrain.resume_level),
                                     self.terrain_atlas.num_rows))
                random_levels = torch.randint(
                    0, low_max, (int(replay_selected.sum().item()),),
                    device=self.device, dtype=torch.long)
                new_levels = new_levels.clone()
                new_levels[replay_selected] = random_levels
            streak = torch.where(can_promote | replay_selected, zeros, streak)
            self.terrain_levels[env_ids] = new_levels
            self.episode_success_streak[env_ids] = streak
            self._update_env_origins(env_ids)
        promote = can_promote & bool(terrain.curriculum)
        valid_count = valid.float().sum().clamp(min=1.0)
        level_after = self.terrain_levels[env_ids].float()
        valid_lin = torch.where(valid, mean_lin, torch.zeros_like(mean_lin))
        valid_ang = torch.where(valid, mean_ang, torch.zeros_like(mean_ang))
        valid_directed = torch.where(valid, directed, torch.zeros_like(directed))
        stairs_valid_count = stairs_valid.float().sum().clamp(min=1.0)
        stairs_reached = (stairs_valid & stairs_ok).float().sum()
        self._last_curriculum_metrics = {
            "terrain_level_mean": float(level_after.mean().item()),
            "terrain_level_max": float(level_after.max().item()),
            "terrain_flat_fraction": float((level_after == 0).float().mean().item()),
            "terrain_success_rate": float(success.float().sum().item() / valid_count.item()),
            "terrain_failure_rate": float(fail.float().sum().item() / valid_count.item()),
            "terrain_boundary_rate": float((valid & boundary).float().sum().item() / valid_count.item()),
            "terrain_promotion_rate": float(promote.float().sum().item() / valid_count.item()),
            "terrain_demotion_rate": float(demote.float().sum().item() / valid_count.item()),
            "terrain_tracking_lin": float(valid_lin.sum().item() / valid_count.item()),
            "terrain_tracking_ang": float(valid_ang.sum().item() / valid_count.item()),
            "terrain_directed_progress_mean": float(valid_directed.sum().item() / valid_count.item()),
            "terrain_stairs_progress_rate": float(stairs_reached.item() / stairs_valid_count.item()),
            "terrain_replay_fraction": float(replay_selected.float().sum().item() / valid_count.item()),
        }

    def reset_idx(self, env_ids):
        env_ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        if len(env_ids) == 0:
            return
        super().reset_idx(env_ids)
        self._episode_directed_progress[env_ids] = 0.0
        self._episode_xy_active_steps[env_ids] = 0.0
        self._stairs_max_potential[env_ids] = 0.0
        self._episode_stairs_climb[env_ids] = 0.0
        self._stairs_progress_delta[env_ids] = 0.0

    def _reward_stairs_progress(self):
        return self._stairs_progress_delta

    def _reward_feet_clearance(self):
        # The 48D blind actor cannot tell a riser ahead from flat ground, so a
        # terrain-dependent target creates an unobservable conflict. Use one
        # terrain-independent ramp: reward swinging each foot up to the high
        # clearance target and never penalize lifting higher. This gives a
        # usable gradient for front-foot swing even at 0.18 m risers.
        feet_z = self.rigid_body_states[:, self.feet_indices, 2]
        foot_ground = self._foot_ground_height()
        clearance = (feet_z - foot_ground -
                     float(self.cfg.rewards.foot_radius))
        contact = self.contact_forces[:, self.feet_indices, 2] > 1.0
        target = max(float(self.cfg.rewards.feet_clearance_target), 1e-3)
        height_reward = (clearance / target).clamp(min=0.0, max=1.0) * (~contact)
        return height_reward.sum(dim=1) * self._gait_command_active()
