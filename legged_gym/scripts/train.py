import os
import numpy as np
from datetime import datetime
import sys

import isaacgym
from legged_gym.envs import *
from legged_gym.utils import get_args, task_registry
import torch

def train(args):
    cfg, train_cfg = task_registry.get_cfgs(args.task)
    if args.task in ('go2_terrain2', 'go2_terrain3', 'go2_terrain4') and args.resume:
        cfg.terrain.init_level = getattr(
            cfg.terrain, 'curriculum_resume_init_level', cfg.terrain.resume_level)
    if args.seed is not None:
        cfg.seed = train_cfg.seed = args.seed
        if hasattr(cfg, 'terrain'):
            cfg.terrain.seed = args.seed
    env, env_cfg = task_registry.make_env(name=args.task, args=args)
    ppo_runner, train_cfg = task_registry.make_alg_runner(env=env, name=args.task, args=args)
    if args.task in ('go2_terrain2', 'go2_terrain3', 'go2_terrain4') and args.resume:
        # Match the adaptive PPO scheduler to the Adam state restored by rsl_rl.
        ppo_runner.alg.learning_rate = ppo_runner.alg.optimizer.param_groups[0]['lr']
        train_cfg.algorithm.learning_rate = ppo_runner.alg.learning_rate
    if args.task in ('go2_terrain', 'go2_terrain2', 'go2_terrain3', 'go2_terrain4'):
        import json
        from pathlib import Path
        from legged_gym.utils.helpers import class_to_dict
        destination = Path(ppo_runner.log_dir)
        destination.mkdir(parents=True, exist_ok=True)
        (destination / 'config_snapshot.json').write_text(json.dumps(
            {'env': class_to_dict(env_cfg), 'train': class_to_dict(train_cfg),
             'dof_names': env.dof_names,
             'task': args.task, 'initial_iteration': ppo_runner.current_learning_iteration,
             'provenance': 'Resumed' if args.resume else 'Fresh'}, indent=2))
    ppo_runner.learn(num_learning_iterations=train_cfg.runner.max_iterations, init_at_random_ep_len=True)
    if args.task in ('go2_terrain2', 'go2_terrain3', 'go2_terrain4'):
        from deploy.deploy_mujoco.export_go2_policy import export_policy
        name = f'model_{ppo_runner.current_learning_iteration}'
        export_policy(destination / f'{name}.pt', destination / 'exported' / name / 'policy_1.pt')

if __name__ == '__main__':
    args = get_args()
    train(args)
