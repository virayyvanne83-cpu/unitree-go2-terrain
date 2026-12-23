from legged_gym.terrain_curriculum import TerrainGeometry
from .go2_flat_v2_config import GO2FlatV2Cfg, GO2FlatV2CfgPPO


class GO2TerrainCfg(GO2FlatV2Cfg):
    """Blind 48D Go2 terrain curriculum built from the flat-v2 gait rewards."""

    class commands(GO2FlatV2Cfg.commands):
        resampling_time = 5.0

    class terrain(TerrainGeometry, GO2FlatV2Cfg.terrain):
        mesh_type = "trimesh"
        curriculum = True
        measure_heights = False
        max_init_terrain_level = 0
        init_level = 0
        fixed_level = None
        fixed_family = None
        boundary_margin = 0.6
        spawn_jitter = 0.15
        # Curriculum promotion/demotion settings.
        curriculum_success_streak = 3
        curriculum_min_episode_s = 3.0
        curriculum_min_active_s = 1.5
        curriculum_flat_lin_threshold = 0.70
        curriculum_flat_ang_threshold = 0.60
        curriculum_terrain_lin_threshold = 0.55
        curriculum_terrain_ang_threshold = 0.45
        demote_on_failure = True
        static_friction = 1.0
        dynamic_friction = 1.0
        restitution = 0.0

    class rewards(GO2FlatV2Cfg.rewards):
        only_positive_rewards = False
        base_height_target = 0.30
        height_error_scale = 10.0
        air_time_target = 0.25
        foot_radius = 0.022
        feet_clearance_target = 0.055
        feet_clearance_sigma = 0.028

        class scales(GO2FlatV2Cfg.rewards.scales):
            tracking_lin_vel = 1.5
            tracking_ang_vel = 0.75
            lin_vel_z = -1.0
            ang_vel_xy = -0.05
            orientation = -0.3
            base_height = -0.5
            torques = -0.00015
            joint_power = -0.00002
            dof_acc = -2.5e-7
            action_rate = -0.015
            smoothness = -0.005
            feet_air_time = 0.2
            feet_slip = -0.15
            feet_clearance = 0.25
            diagonal_gait = 0.2
            feet_stumble = -0.15
            termination = -2.0


class GO2TerrainCfgPPO(GO2FlatV2CfgPPO):
    class runner(GO2FlatV2CfgPPO.runner):
        experiment_name = "go2_terrain"
