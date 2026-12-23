"""Flat Go2 locomotion with foot-clearance, slip and diagonal-gait rewards.

The original ``go2`` task is intentionally left unchanged as the baseline.
This task keeps the same 48D observation and 12D action interface so a trained
policy remains directly compatible with the MuJoCo deployment controller.
"""
import torch
from isaacgym import gymtorch
from isaacgym.torch_utils import torch_rand_float

from legged_gym.envs.base.legged_robot import LeggedRobot


class Go2FlatV2(LeggedRobot):
    def _init_buffers(self):
        super()._init_buffers()
        rigid_body_states = self.gym.acquire_rigid_body_state_tensor(self.sim)
        self.rigid_body_states = gymtorch.wrap_tensor(rigid_body_states).view(
            self.num_envs, -1, 13)
        self.last_last_actions = torch.zeros_like(self.actions)
        self.fixed_command = None

        # Resolve the FL/FR/RL/RR order instead of assuming feet_indices order.
        self._foot_positions = {}
        for name in ('FL_foot', 'FR_foot', 'RL_foot', 'RR_foot'):
            body_index = self.gym.find_actor_rigid_body_handle(
                self.envs[0], self.actor_handles[0], name)
            matches = (self.feet_indices == body_index).nonzero(as_tuple=False).flatten()
            if len(matches) != 1:
                raise ValueError(f'Could not uniquely map foot {name} to feet_indices')
            self._foot_positions[name] = int(matches[0].item())

    def reset_idx(self, env_ids):
        if len(env_ids) == 0:
            return
        super().reset_idx(env_ids)
        self.last_last_actions[env_ids] = 0.0
        self.last_contacts[env_ids] = False

    def post_physics_step(self):
        # Preserve the action from two policy steps ago for smoothness rewards.
        previous_actions = self.last_actions.clone()
        super().post_physics_step()
        self.last_last_actions[:] = previous_actions
        self.last_last_actions[self.reset_buf.bool()] = 0.0

    def _post_physics_step_callback(self):
        super()._post_physics_step_callback()
        self.gym.refresh_rigid_body_state_tensor(self.sim)

    def _resample_commands(self, env_ids):
        env_ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        if len(env_ids) == 0:
            return
        if self.fixed_command is not None:
            fixed = torch.as_tensor(self.fixed_command, device=self.device, dtype=torch.float)
            # A fall can reset only one of the parallel terrain evaluations.
            self.commands[env_ids, :3] = fixed.expand(self.num_envs, 3)[env_ids]
            return
        if self.cfg.commands.heading_command:
            super()._resample_commands(env_ids)
            return

        num = len(env_ids)

        def sample(key):
            low, high = self.command_ranges[key]
            return torch_rand_float(low, high, (num, 1), device=self.device).squeeze(1)

        vx = sample('lin_vel_x')
        vy = sample('lin_vel_y')
        yaw = sample('ang_vel_yaw')

        sampling = self.cfg.commands.sampling
        pure_turn_p = float(sampling.pure_turn)
        pure_planar_p = float(sampling.pure_planar)
        pure_lateral_p = float(sampling.pure_lateral)
        pure_backward_p = float(getattr(sampling, 'pure_backward', 0.0))
        if pure_turn_p + pure_planar_p + pure_lateral_p + pure_backward_p > 1.0:
            raise ValueError('Command sampling probabilities must sum to at most 1')

        selector = torch.rand(num, device=self.device)
        pure_turn = selector < pure_turn_p
        pure_planar = (selector >= pure_turn_p) & (selector < pure_turn_p + pure_planar_p)
        pure_lateral = ((selector >= pure_turn_p + pure_planar_p) &
                        (selector < pure_turn_p + pure_planar_p + pure_lateral_p))
        pure_backward = ((selector >= pure_turn_p + pure_planar_p + pure_lateral_p) &
                         (selector < pure_turn_p + pure_planar_p + pure_lateral_p + pure_backward_p))

        vx = torch.where(pure_turn | pure_lateral, torch.zeros_like(vx), vx)
        vy = torch.where(pure_turn | pure_planar | pure_backward, torch.zeros_like(vy), vy)
        yaw = torch.where(pure_planar | pure_lateral | pure_backward, torch.zeros_like(yaw), yaw)
        vx = torch.where(pure_backward, -vx.abs(), vx)

        self.commands[env_ids, 0] = vx
        self.commands[env_ids, 1] = vy
        self.commands[env_ids, 2] = yaw
        self.commands[env_ids, 3] = 0.0
        self.commands[env_ids, :2] *= (
            torch.norm(self.commands[env_ids, :2], dim=1) > 0.2).unsqueeze(1)

    def _gait_command_active(self):
        return ((torch.norm(self.commands[:, :2], dim=1) > 0.1) |
                (self.commands[:, 2].abs() > 0.1))

    def _reward_feet_air_time(self):
        contact = self.contact_forces[:, self.feet_indices, 2] > 1.0
        contact_filt = torch.logical_or(contact, self.last_contacts)
        first_contact = (self.feet_air_time > 0.0) & contact_filt
        self.feet_air_time += self.dt

        target = float(self.cfg.rewards.air_time_target)
        air_reward = torch.clamp(
            1.0 - torch.abs(self.feet_air_time - target) / target, min=0.0
        ) * first_contact
        reward = air_reward.sum(dim=1) * self._gait_command_active()

        self.feet_air_time *= ~contact_filt
        self.last_contacts[:] = contact
        return reward

    def _reward_feet_clearance(self):
        clearance = (self.rigid_body_states[:, self.feet_indices, 2] -
                     float(self.cfg.rewards.foot_radius))
        contact = self.contact_forces[:, self.feet_indices, 2] > 1.0
        target = float(self.cfg.rewards.feet_clearance_target)
        sigma = float(self.cfg.rewards.feet_clearance_sigma)
        height_reward = torch.exp(-((clearance - target) / sigma).square()) * (~contact)
        return height_reward.sum(dim=1) * self._gait_command_active()

    def _reward_feet_slip(self):
        contact = self.contact_forces[:, self.feet_indices, 2] > 1.0
        velocity = self.rigid_body_states[:, self.feet_indices, 7:9]
        return (velocity.square().sum(dim=-1) * contact).sum(dim=1)

    def _reward_feet_stumble(self):
        return self._reward_stumble().float()

    def _reward_diagonal_gait(self):
        contact = (self.contact_forces[:, self.feet_indices, 2] > 1.0).float()
        fl = contact[:, self._foot_positions['FL_foot']]
        fr = contact[:, self._foot_positions['FR_foot']]
        rl = contact[:, self._foot_positions['RL_foot']]
        rr = contact[:, self._foot_positions['RR_foot']]
        # Reward a diagonal support pair while the opposite diagonal pair is
        # swinging. Partial swing receives partial credit; four-foot stance and
        # four-foot flight both score zero, avoiding a standing-shortcut.
        trot_a = fl * rr * (1.0 - 0.5 * (fr + rl))
        trot_b = fr * rl * (1.0 - 0.5 * (fl + rr))
        return (trot_a + trot_b) * self._gait_command_active()

    def _reward_joint_power(self):
        return (self.dof_vel * self.torques).abs().sum(dim=1)

    def _reward_smoothness(self):
        return (self.actions - 2.0 * self.last_actions +
                self.last_last_actions).square().sum(dim=1)

    def _reward_base_height(self):
        error = ((self.root_states[:, 2] - self.cfg.rewards.base_height_target) *
                 self.cfg.rewards.height_error_scale)
        return error.square()
