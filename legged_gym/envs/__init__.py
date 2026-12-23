from legged_gym import LEGGED_GYM_ROOT_DIR, LEGGED_GYM_ENVS_DIR

from legged_gym.envs.go2.go2_config import GO2RoughCfg, GO2RoughCfgPPO
from legged_gym.envs.h1.h1_config import H1RoughCfg, H1RoughCfgPPO
from legged_gym.envs.h1.h1_env import H1Robot
from legged_gym.envs.h1_2.h1_2_config import H1_2RoughCfg, H1_2RoughCfgPPO
from legged_gym.envs.h1_2.h1_2_env import H1_2Robot
from legged_gym.envs.g1.g1_config import G1RoughCfg, G1RoughCfgPPO
from legged_gym.envs.g1.g1_env import G1Robot
from .base.legged_robot import LeggedRobot

from legged_gym.utils.task_registry import task_registry

task_registry.register( "go2", LeggedRobot, GO2RoughCfg(), GO2RoughCfgPPO())
task_registry.register( "h1", H1Robot, H1RoughCfg(), H1RoughCfgPPO())
task_registry.register( "h1_2", H1_2Robot, H1_2RoughCfg(), H1_2RoughCfgPPO())
task_registry.register( "g1", G1Robot, G1RoughCfg(), G1RoughCfgPPO())

from .go2.go2_terrain_config import GO2TerrainCfg, GO2TerrainCfgPPO
from .go2.go2_terrain import Go2Terrain
task_registry.register("go2_terrain", Go2Terrain, GO2TerrainCfg(), GO2TerrainCfgPPO())
from .go2.go2_terrain2_config import GO2Terrain2Cfg, GO2Terrain2CfgPPO
task_registry.register("go2_terrain2", Go2Terrain, GO2Terrain2Cfg(), GO2Terrain2CfgPPO())
from .go2.go2_terrain3_config import GO2Terrain3Cfg, GO2Terrain3CfgPPO
from .go2.go2_terrain3 import Go2Terrain3
task_registry.register("go2_terrain3", Go2Terrain3, GO2Terrain3Cfg(), GO2Terrain3CfgPPO())
from .go2.go2_terrain4_config import GO2Terrain4Cfg, GO2Terrain4CfgPPO
from .go2.go2_terrain4 import Go2Terrain4
task_registry.register("go2_terrain4", Go2Terrain4, GO2Terrain4Cfg(), GO2Terrain4CfgPPO())

from .go2.go2_flat_v2_config import GO2FlatV2Cfg, GO2FlatV2CfgPPO
from .go2.go2_flat_v2 import Go2FlatV2
task_registry.register("go2_flat_v2", Go2FlatV2, GO2FlatV2Cfg(), GO2FlatV2CfgPPO())

from .go2.go2_flat_v2_nodiag_config import GO2FlatV2NoDiagCfg, GO2FlatV2NoDiagCfgPPO
task_registry.register("go2_flat_v2_nodiag", Go2FlatV2, GO2FlatV2NoDiagCfg(), GO2FlatV2NoDiagCfgPPO())
