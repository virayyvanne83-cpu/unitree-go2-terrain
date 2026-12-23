from .go2_config import GO2RoughCfg, GO2RoughCfgPPO


class GO2FlatV2Cfg(GO2RoughCfg):
    """Flat Go2 task with gait-quality rewards and deployment-like commands."""

    class commands(GO2RoughCfg.commands):
        # The MuJoCo keyboard controller sends yaw velocity directly.
        heading_command = False

        class sampling:
            # Remaining probability mass is sampled on the full (vx, vy, yaw) box.
            pure_turn = 0.20
            pure_planar = 0.20
            pure_lateral = 0.10
            pure_backward = 0.0

    class rewards(GO2RoughCfg.rewards):
        only_positive_rewards = False
        base_height_target = 0.30
        height_error_scale = 10.0
        air_time_target = 0.25
        foot_radius = 0.022
        feet_clearance_target = 0.05
        feet_clearance_sigma = 0.025

        class scales(GO2RoughCfg.rewards.scales):
            tracking_lin_vel = 1.0
            tracking_ang_vel = 1.0
            lin_vel_z = -2.0
            ang_vel_xy = -0.05
            orientation = -0.5
            base_height = -0.5
            torques = -0.0002
            joint_power = -0.00002
            dof_acc = -2.5e-7
            action_rate = -0.01
            smoothness = -0.005
            feet_air_time = 0.25
            feet_slip = -0.1
            feet_clearance = 0.3
            diagonal_gait = 0.3
            feet_stumble = -0.1
            termination = -2.0


class GO2FlatV2CfgPPO(GO2RoughCfgPPO):
    class runner(GO2RoughCfgPPO.runner):
        experiment_name = 'go2_flat_v2'
