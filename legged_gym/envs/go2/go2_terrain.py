"""Blind 48D Go2 terrain curriculum task.

Extends Go2FlatV2 with a deterministic trimesh terrain atlas, local
ground-height queries, terrain-aware rewards, and a per-environment
difficulty curriculum. The observation/action interface is unchanged from
flat v2 so exported policies deploy with the existing MuJoCo controller.
"""
import numpy as np
import torch
from isaacgym import gymapi, gymtorch
from isaacgym.torch_utils import torch_rand_float

from legged_gym.envs.go2.go2_flat_v2 import Go2FlatV2
from legged_gym.utils.terrain_curriculum import TerrainAtlas


class Go2Terrain(Go2FlatV2):
    def create_sim(self):
        self.up_axis_idx = 2
        self.sim = self.gym.create_sim(self.sim_device_id, self.graphics_device_id,
                                       self.physics_engine, self.sim_params)
        if self.sim is None:
            raise ValueError("Failed to create terrain simulation")
        self.terrain_atlas = TerrainAtlas(self.cfg,
                                          seed=getattr(self.cfg.terrain, "seed", 0))
        vertices, triangles = self.terrain_atlas.build_mesh()
        mesh_params = gymapi.TriangleMeshParams()
        mesh_params.nb_vertices = vertices.shape[0]
        mesh_params.nb_triangles = triangles.shape[0]
        mesh_params.transform.p.x = 0.0
        mesh_params.transform.p.y = 0.0
        mesh_params.transform.p.z = 0.0
        mesh_params.static_friction = self.cfg.terrain.static_friction
        mesh_params.dynamic_friction = self.cfg.terrain.dynamic_friction
        mesh_params.restitution = self.cfg.terrain.restitution
        self.gym.add_triangle_mesh(self.sim,
                                   vertices.flatten().astype(np.float32),
                                   triangles.flatten().astype(np.uint32),
                                   mesh_params)
        self._create_envs()

    def _get_env_origins(self):
        self.custom_origins = True
        self.env_origins = torch.zeros(self.num_envs, 3, device=self.device,
                                       requires_grad=False)
        atlas = self.terrain_atlas
        fixed_family = getattr(self.cfg.terrain, "fixed_family", None)
        if fixed_family is not None:
            family = atlas.family_index(fixed_family)
            self.terrain_types = torch.full((self.num_envs,), family,
                                            dtype=torch.long, device=self.device)
        else:
            self.terrain_types = torch.arange(self.num_envs, device=self.device,
                                              dtype=torch.long) % atlas.num_cols
        fixed_level = getattr(self.cfg.terrain, "fixed_level", None)
        if fixed_level is not None:
            level = int(fixed_level)
            if not 0 <= level < atlas.num_rows:
                raise ValueError(f"Terrain level out of range: {level}")
            self.terrain_levels = torch.full((self.num_envs,), level,
                                             dtype=torch.long, device=self.device)
        else:
            level = int(np.clip(getattr(self.cfg.terrain, "init_level", 0),
                                0, atlas.num_rows - 1))
            self.terrain_levels = torch.full((self.num_envs,), level,
                                             dtype=torch.long, device=self.device)
        self._update_env_origins(torch.arange(self.num_envs, device=self.device))

    def _update_env_origins(self, env_ids):
        atlas = self.terrain_atlas
        rows = self.terrain_levels[env_ids].float()
        cols = self.terrain_types[env_ids].float()
        self.env_origins[env_ids, 0] = rows * atlas.tile_length + atlas.tile_length / 2
        self.env_origins[env_ids, 1] = cols * atlas.tile_width + atlas.tile_width / 2
        self.env_origins[env_ids, 2] = 0.0

    def _init_buffers(self):
        super()._init_buffers()
        atlas = self.terrain_atlas
        self._heights_flat = torch.from_numpy(atlas.heights.reshape(-1)).to(
            self.device).float()
        self._boundary_buf = torch.zeros(self.num_envs, dtype=torch.bool,
                                         device=self.device)
        self._physical_fail_buf = torch.zeros(self.num_envs, dtype=torch.bool,
                                              device=self.device)
        self.episode_track_lin_sum = torch.zeros(self.num_envs, device=self.device)
        self.episode_track_ang_sum = torch.zeros(self.num_envs, device=self.device)
        self.episode_active_steps = torch.zeros(self.num_envs, device=self.device)
        if getattr(self.cfg.terrain, "curriculum_min_travel", 0):
            self.max_excursion = torch.zeros(self.num_envs, device=self.device)
        self.episode_success_streak = torch.zeros(self.num_envs, dtype=torch.long,
                                                  device=self.device)
        self._last_curriculum_metrics = self._empty_metrics()

    @staticmethod
    def _empty_metrics():
        return {
            "terrain_level_mean": 0.0,
            "terrain_level_max": 0.0,
            "terrain_flat_fraction": 0.0,
            "terrain_success_rate": 0.0,
            "terrain_failure_rate": 0.0,
            "terrain_boundary_rate": 0.0,
            "terrain_promotion_rate": 0.0,
            "terrain_demotion_rate": 0.0,
            "terrain_tracking_lin": 0.0,
            "terrain_tracking_ang": 0.0,
        }

    def _tile_ids(self):
        return (self.terrain_levels * self.terrain_atlas.num_cols +
                self.terrain_types).long()

    def _ground_height(self, xy, tile_ids):
        atlas = self.terrain_atlas
        nx, ny, cols = atlas.nx, atlas.ny, atlas.num_cols
        length, width, scale = atlas.tile_length, atlas.tile_width, atlas.h
        row = (tile_ids // cols).float()
        col = (tile_ids % cols).float()
        u = (xy[:, 0] - row * length) / scale
        v = (xy[:, 1] - col * width) / scale
        u = torch.clamp(u, 0.0, nx - 1.0 - 1e-4)
        v = torch.clamp(v, 0.0, ny - 1.0 - 1e-4)
        i0 = torch.floor(u).long()
        j0 = torch.floor(v).long()
        i1 = i0 + 1
        j1 = j0 + 1
        fx = u - i0.float()
        fy = v - j0.float()
        base = tile_ids.long() * (nx * ny)
        flat = self._heights_flat
        h00 = flat[base + i0 * ny + j0]
        h10 = flat[base + i1 * ny + j0]
        h01 = flat[base + i0 * ny + j1]
        h11 = flat[base + i1 * ny + j1]
        return ((h00 * (1.0 - fx) + h10 * fx) * (1.0 - fy) +
                (h01 * (1.0 - fx) + h11 * fx) * fy)

    def _base_ground_height(self):
        return self._ground_height(self.root_states[:, :2], self._tile_ids())

    def _foot_ground_height(self):
        feet_xy = self.rigid_body_states[:, self.feet_indices, :2]
        num_feet = feet_xy.shape[1]
        flat_xy = feet_xy.reshape(-1, 2)
        tiles = self._tile_ids().unsqueeze(1).expand(-1, num_feet).reshape(-1)
        return self._ground_height(flat_xy, tiles).view(self.num_envs, num_feet)

    def _reset_root_states(self, env_ids):
        env_ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        if len(env_ids) == 0:
            return
        if not self.custom_origins:
            super()._reset_root_states(env_ids)
            return
        self.root_states[env_ids] = self.base_init_state
        self.root_states[env_ids, :3] += self.env_origins[env_ids]
        jitter = float(getattr(self.cfg.terrain, "spawn_jitter", 0.15))
        if jitter > 0.0:
            self.root_states[env_ids, :2] += torch_rand_float(
                -jitter, jitter, (len(env_ids), 2), device=self.device)
        ground = self._ground_height(self.root_states[env_ids, :2],
                                     self._tile_ids()[env_ids])
        self.root_states[env_ids, 2] = ground + self.base_init_state[2]
        self.root_states[env_ids, 7:13] = torch_rand_float(
            -0.5, 0.5, (len(env_ids), 6), device=self.device)
        env_ids_int32 = env_ids.to(dtype=torch.int32)
        self.gym.set_actor_root_state_tensor_indexed(
            self.sim, gymtorch.unwrap_tensor(self.root_states),
            gymtorch.unwrap_tensor(env_ids_int32), len(env_ids_int32))

    def _post_physics_step_callback(self):
        super()._post_physics_step_callback()
        sigma = float(self.cfg.rewards.tracking_sigma)
        lin_error = torch.sum(
            torch.square(self.commands[:, :2] - self.base_lin_vel[:, :2]), dim=1)
        ang_error = torch.square(self.commands[:, 2] - self.base_ang_vel[:, 2])
        lin_score = torch.exp(-lin_error / sigma)
        ang_score = torch.exp(-ang_error / sigma)
        active = self._gait_command_active().float()
        self.episode_track_lin_sum += lin_score * active
        self.episode_track_ang_sum += ang_score * active
        self.episode_active_steps += active
        if hasattr(self, "max_excursion"):
            distance = (self.root_states[:, :2] - self.env_origins[:, :2]).abs().amax(dim=1)
            torch.maximum(self.max_excursion, distance, out=self.max_excursion)

    def check_termination(self):
        super().check_termination()
        physical_fail = self.reset_buf & (~self.time_out_buf)
        boundary = self._out_of_bounds()
        self._boundary_buf[:] = boundary
        self._physical_fail_buf[:] = physical_fail
        # Leaving the tile is a timeout-like reset, not a physical failure.
        self.time_out_buf |= boundary
        self.reset_buf |= boundary

    def _out_of_bounds(self):
        atlas = self.terrain_atlas
        margin = float(getattr(self.cfg.terrain, "boundary_margin", 0.6))
        center_x = self.terrain_levels.float() * atlas.tile_length + atlas.tile_length / 2
        center_y = self.terrain_types.float() * atlas.tile_width + atlas.tile_width / 2
        rel_x = self.root_states[:, 0] - center_x
        rel_y = self.root_states[:, 1] - center_y
        return ((rel_x.abs() > atlas.tile_length / 2 - margin) |
                (rel_y.abs() > atlas.tile_width / 2 - margin))

    def _update_curriculum(self, env_ids):
        terrain = self.cfg.terrain
        steps = self.episode_length_buf[env_ids].float()
        active = self.episode_active_steps[env_ids]
        active_safe = active.clamp(min=1.0)
        mean_lin = self.episode_track_lin_sum[env_ids] / active_safe
        mean_ang = self.episode_track_ang_sum[env_ids] / active_safe
        valid = steps > 0
        timeout = self.time_out_buf[env_ids]
        boundary = self._boundary_buf[env_ids]
        fail = valid & self._physical_fail_buf[env_ids]
        # A completed episode is either a full timeout or a clean boundary
        # traversal (leaving the tile is treated as a timeout-like reset).
        # Both can count as curriculum progress; physical failures cannot.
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
                   (mean_ang >= ang_thresh))
        if getattr(terrain, "curriculum_min_travel", 0):
            # A well-tracked turn on the spawn pad cannot clear an advanced tile.
            needs_travel = (levels >= terrain.resume_level) & (self.terrain_types[env_ids] != 0)
            success &= ~fail & (~needs_travel | (self.max_excursion[env_ids] >= terrain.curriculum_min_travel))
        required = int(terrain.curriculum_success_streak)
        zeros = torch.zeros_like(levels)
        old_streak = self.episode_success_streak[env_ids]
        streak = torch.where(
            success, old_streak + 1,
            torch.where(valid, zeros, old_streak))
        streak = torch.clamp(streak, max=max(1, required))
        can_promote = (success & (streak >= required) &
                       (levels < self.terrain_atlas.num_rows - 1))
        new_levels = levels
        promote = zeros.new_zeros(levels.shape, dtype=torch.bool)
        demote = zeros.new_zeros(levels.shape, dtype=torch.bool)
        if terrain.curriculum:
            new_levels = torch.where(can_promote, levels + 1, levels)
            demote = fail & (new_levels > 0) & bool(terrain.demote_on_failure)
            new_levels = torch.where(demote, new_levels - 1, new_levels)
            streak = torch.where(can_promote, zeros, streak)
            self.terrain_levels[env_ids] = new_levels
            self.episode_success_streak[env_ids] = streak
            self._update_env_origins(env_ids)
        promote = can_promote & bool(terrain.curriculum)
        valid_count = valid.float().sum().clamp(min=1.0)
        level_after = self.terrain_levels[env_ids].float()
        valid_lin = torch.where(valid, mean_lin, torch.zeros_like(mean_lin))
        valid_ang = torch.where(valid, mean_ang, torch.zeros_like(mean_ang))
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
        }

    def reset_idx(self, env_ids):
        env_ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        if len(env_ids) == 0:
            return
        self._update_curriculum(env_ids)
        super().reset_idx(env_ids)
        self.episode_track_lin_sum[env_ids] = 0.0
        self.episode_track_ang_sum[env_ids] = 0.0
        self.episode_active_steps[env_ids] = 0.0
        if hasattr(self, "max_excursion"):
            self.max_excursion[env_ids] = 0.0
        self._boundary_buf[env_ids] = False
        self._physical_fail_buf[env_ids] = False
        episode_extras = self.extras.setdefault("episode", {})
        for key, value in self._last_curriculum_metrics.items():
            episode_extras[key] = value

    def _reward_base_height(self):
        ground = self._base_ground_height()
        error = ((self.root_states[:, 2] - ground -
                  self.cfg.rewards.base_height_target) *
                 self.cfg.rewards.height_error_scale)
        return error.square()

    def _reward_feet_clearance(self):
        clearance = (self.rigid_body_states[:, self.feet_indices, 2] -
                     self._foot_ground_height() - float(self.cfg.rewards.foot_radius))
        contact = self.contact_forces[:, self.feet_indices, 2] > 1.0
        target = float(self.cfg.rewards.feet_clearance_target)
        sigma = float(self.cfg.rewards.feet_clearance_sigma)
        height_reward = torch.exp(-((clearance - target) / sigma).square()) * (~contact)
        return height_reward.sum(dim=1) * self._gait_command_active()
