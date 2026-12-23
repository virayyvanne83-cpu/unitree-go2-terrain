from .go2_flat_v2_config import GO2FlatV2Cfg, GO2FlatV2CfgPPO


class GO2FlatV2NoDiagCfg(GO2FlatV2Cfg):
    """Ablation of go2_flat_v2 with the diagonal_gait reward disabled."""

    class rewards(GO2FlatV2Cfg.rewards):
        class scales(GO2FlatV2Cfg.rewards.scales):
            diagonal_gait = 0.0


class GO2FlatV2NoDiagCfgPPO(GO2FlatV2CfgPPO):
    class runner(GO2FlatV2CfgPPO.runner):
        experiment_name = 'go2_flat_v2_nodiag'
