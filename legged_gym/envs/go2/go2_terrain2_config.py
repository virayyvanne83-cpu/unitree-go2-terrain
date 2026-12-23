from legged_gym.terrain_curriculum import Terrain2Geometry
from .go2_terrain_config import GO2TerrainCfg, GO2TerrainCfgPPO


class GO2Terrain2Cfg(GO2TerrainCfg):
    """Same blind actor and PD controller, extended traversal curriculum."""
    class env(GO2TerrainCfg.env):
        num_envs = 1024

    class sim(GO2TerrainCfg.sim):
        class physx(GO2TerrainCfg.sim.physx):
            default_buffer_size_multiplier = 8

    class terrain(Terrain2Geometry, GO2TerrainCfg.terrain):
        resume_level = 7
        curriculum_min_travel = 2.1
        curriculum_success_streak = 2

    class commands(GO2TerrainCfg.commands):
        class sampling(GO2TerrainCfg.commands.sampling):
            pure_turn = 0.10
            pure_planar = 0.40


class GO2Terrain2CfgPPO(GO2TerrainCfgPPO):
    class runner(GO2TerrainCfgPPO.runner):
        experiment_name = "go2_terrain2"
