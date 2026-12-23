from legged_gym.terrain_curriculum import Terrain2Geometry
from .go2_terrain2_config import GO2Terrain2Cfg, GO2Terrain2CfgPPO


class GO2Terrain3Cfg(GO2Terrain2Cfg):
    """Terrain2 atlas with directional/stairs curriculum and stair-aware rewards."""

    class terrain(GO2Terrain2Cfg.terrain):
        # Advanced success must travel along the commanded direction instead of
        # merely leaving the spawn area in any direction.
        curriculum_directed_progress = True
        # A stair episode only counts as a success after climbing this many risers.
        curriculum_stairs_min_steps = 2.0
        # Keep a stable subset of environments on low-difficulty replay tiles.
        curriculum_replay_fraction = 0.10
        # Only count stair elevation gain that happens while translating along
        # the commanded direction, so climbing opposite to the command cannot
        # satisfy the stair curriculum.
        curriculum_stairs_commanded = True

    class rewards(GO2Terrain2Cfg.rewards):
        # Blind actor: do not make the clearance target depend on terrain height
        # ahead (the policy cannot observe it). Reward a high, terrain-independent
        # swing clearance with a one-sided ramp up to this target instead.
        feet_clearance_target = 0.18
        feet_clearance_sigma = 0.028

        class scales(GO2Terrain2Cfg.rewards.scales):
            feet_clearance = 0.35
            feet_air_time = 0.25
            stairs_progress = 4.0


class GO2Terrain3CfgPPO(GO2Terrain2CfgPPO):
    class runner(GO2Terrain2CfgPPO.runner):
        experiment_name = "go2_terrain3"
        max_iterations = 1000
