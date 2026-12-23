from legged_gym.terrain_curriculum import Terrain3Geometry
from .go2_terrain3_config import GO2Terrain3Cfg, GO2Terrain3CfgPPO


class GO2Terrain4Cfg(GO2Terrain3Cfg):
    """24-row extended terrain atlas for probing the blind omni-directional limit.

    Rows 0-15 are identical to terrain2/terrain3.  Rows 16-23 hold all
    non-stair families at terrain2's hardest settings and extend only the
    stair riser from 0.18 m to 0.26 m with a fixed 0.30 m tread.  Rewards
    and the 48D blind observation interface stay unchanged.
    """

    class terrain(Terrain3Geometry, GO2Terrain3Cfg.terrain):
        resume_level = 7
        # Resume from the selection run at a high but not extreme level so the
        # first iterations revisit known terrain before pushing into new rows.
        curriculum_resume_init_level = 12

    class commands(GO2Terrain3Cfg.commands):
        class sampling(GO2Terrain3Cfg.commands.sampling):
            # Rebalance toward pure lateral/turn and full-box commands to keep
            # exposing all omni-directional directions at high difficulty. The
            # v7 experiment adds backward-only commands (negative vx, vy=yaw=0)
            # so high-stair practice also covers walking away from the stairs.
            pure_turn = 0.12
            pure_planar = 0.20
            pure_lateral = 0.18
            pure_backward = 0.20

    class rewards(GO2Terrain3Cfg.rewards):
        # 0.28 m covers the highest 0.26 m riser (L23). The v5 experiment with
        # 0.24 m did not preserve backward stair climbing, so keep the full target.
        feet_clearance_target = 0.28

        class scales(GO2Terrain3Cfg.rewards.scales):
            # v3 showed that dense foot-height progress rewards hurt survival on
            # tall risers; keep the term disabled and rely on stairs_progress.
            feet_stairs_progress = 0.0


class GO2Terrain4CfgPPO(GO2Terrain3CfgPPO):
    class runner(GO2Terrain3CfgPPO.runner):
        experiment_name = "go2_terrain4"
        max_iterations = 1000
