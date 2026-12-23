"""Terrain-curriculum playback and fixed-command evaluation.

Usage:
    python legged_gym/scripts/play.py --task go2_terrain --terrain-level 2 \
        --terrain-family rough --cmd-vx 0.4 --cmd-vy 0.0 --cmd-yaw 0.0 \
        --play-duration 10 --headless --report report.json
"""
import json
import os

import numpy as np
import torch

from legged_gym.utils import get_args, task_registry


def _summary(values):
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return None
    return {
        "mean": float(arr.mean()),
        "std": float(arr.std()),
        "min": float(arr.min()),
        "p5": float(np.percentile(arr, 5)),
        "p95": float(np.percentile(arr, 95)),
        "max": float(arr.max()),
    }


def run_playback(args):
    env_cfg, train_cfg = task_registry.get_cfgs(name=args.task)
    env_cfg.env.num_envs = int(args.num_envs) if args.num_envs is not None else 1
    env_cfg.terrain.curriculum = False
    env_cfg.terrain.fixed_level = (int(args.terrain_level) if args.terrain_level is not None
                                   else int(env_cfg.terrain.init_level))
    env_cfg.terrain.fixed_family = args.terrain_family or "flat"
    if args.terrain_seed is not None:
        env_cfg.terrain.seed = int(args.terrain_seed)
    env_cfg.env.test = False
    env_cfg.noise.add_noise = False
    for attr in ("randomize_friction", "randomize_base_mass", "push_robots"):
        if hasattr(env_cfg.domain_rand, attr):
            setattr(env_cfg.domain_rand, attr, False)

    env, _ = task_registry.make_env(name=args.task, args=args, env_cfg=env_cfg)
    if any(v is not None for v in (args.cmd_vx, args.cmd_vy, args.cmd_yaw)):
        command = torch.tensor(
            [[float(args.cmd_vx or 0.0), float(args.cmd_vy or 0.0),
              float(args.cmd_yaw or 0.0)]], device=env.device)
        env.fixed_command = command.repeat(env.num_envs, 1)
    train_cfg.runner.resume = True
    ppo_runner, train_cfg = task_registry.make_alg_runner(
        env=env, name=args.task, args=args, train_cfg=train_cfg)
    policy = ppo_runner.get_inference_policy(device=env.device)
    if not args.headless:
        center = env.env_origins[0].detach().cpu().numpy().astype(np.float64)
        try:
            env.set_camera(position=center + np.array([2.5, -2.5, 1.5]),
                           lookat=center + np.array([0.0, 0.0, 0.3]))
        except Exception as exc:  # camera is best-effort in headless environments
            print(f"Camera setup skipped: {exc}")
    obs = env.get_observations()
    total_steps = max(1, int(round(float(args.play_duration) / env.dt)))
    stats = {key: [] for key in (
        "vx", "vy", "yaw", "height", "height_above_ground", "tilt",
        "foot_clearance", "swing_clearance", "contact_fraction", "slip")}
    gait_counts = {"diag_a": 0, "diag_b": 0, "all4": 0, "flight": 0, "other": 0}
    foot_index = {name: int(index) for name, index in env._foot_positions.items()}
    resets = 0
    done_physical = 0
    done_boundary = 0
    for _ in range(total_steps):
        with torch.no_grad():
            actions = policy(obs.detach())
        obs, _, rews, dones, _ = env.step(actions.detach())
        with torch.no_grad():
            lin = env.base_lin_vel[:, :2].detach().cpu().numpy()
            ang = env.base_ang_vel[:, 2].detach().cpu().numpy()
            height = env.root_states[:, 2].detach().cpu().numpy()
            ground = env._base_ground_height().detach().cpu().numpy()
            rpy = env.rpy.detach().cpu().numpy()
            foot_clearance = (env.rigid_body_states[:, env.feet_indices, 2] -
                              env._foot_ground_height() -
                              float(env.cfg.rewards.foot_radius)).detach().cpu().numpy()
            contact = (env.contact_forces[:, env.feet_indices, 2] > 1.0)
            contact_np = contact.detach().cpu().numpy()
            foot_velocity = env.rigid_body_states[:, env.feet_indices, 7:9]
            slip = torch.sqrt(foot_velocity.square().sum(dim=-1))
            slipping = slip[contact].detach().cpu().numpy()
            clearance_swing = foot_clearance[~contact_np]
            fl = contact[:, foot_index['FL_foot']]
            fr = contact[:, foot_index['FR_foot']]
            rl = contact[:, foot_index['RL_foot']]
            rr = contact[:, foot_index['RR_foot']]
            masks = {
                'diag_a': fl & rr & (~fr) & (~rl),
                'diag_b': fr & rl & (~fl) & (~rr),
                'all4': fl & fr & rl & rr,
                'flight': (~fl) & (~fr) & (~rl) & (~rr),
            }
            masks['other'] = ~(masks['diag_a'] | masks['diag_b'] | masks['all4'] | masks['flight'])
            for key, mask in masks.items():
                gait_counts[key] += int(mask.sum().item())
        stats["vx"].extend(lin[:, 0].tolist())
        stats["vy"].extend(lin[:, 1].tolist())
        stats["yaw"].extend(ang.tolist())
        stats["height"].extend(height.tolist())
        stats["height_above_ground"].extend((height - ground).tolist())
        stats["tilt"].extend(np.abs(rpy[:, :2]).max(axis=1).tolist())
        stats["foot_clearance"].extend(foot_clearance.reshape(-1).tolist())
        stats["swing_clearance"].extend(clearance_swing.reshape(-1).tolist())
        stats["contact_fraction"].extend(contact_np.reshape(-1).astype(np.float64).tolist())
        stats["slip"].extend(slipping.reshape(-1).tolist())
        if bool(dones.bool().any()):
            n_resets = int(dones.bool().sum().item())
            resets += n_resets
            timeout = env.time_out_buf.detach().cpu().numpy().astype(bool)
            done_np = dones.detach().cpu().numpy().astype(bool)
            done_boundary += int((done_np & timeout).sum())
            done_physical += int((done_np & (~timeout)).sum())
    report = {
        "task": args.task,
        "terrain_level": int(env_cfg.terrain.fixed_level),
        "terrain_family": env_cfg.terrain.fixed_family,
        "terrain_seed": int(env_cfg.terrain.seed),
        "policy": str(getattr(args, "checkpoint", None)),
        "load_run": str(getattr(args, "load_run", None)),
        "command": {
            "vx": None if args.cmd_vx is None else float(args.cmd_vx),
            "vy": None if args.cmd_vy is None else float(args.cmd_vy),
            "yaw": None if args.cmd_yaw is None else float(args.cmd_yaw),
        },
        "duration_s": float(total_steps * env.dt),
        "num_envs": int(env.num_envs),
        "steps": total_steps,
        "resets": resets,
        "physical_terminations": done_physical,
        "timeout_or_boundary_resets": done_boundary,
        "metrics": {key: _summary(value) for key, value in stats.items()},
        "gait_counts": gait_counts,
        "gait_fractions": {
            key: (value / max(1, total_steps * int(env.num_envs)))
            for key, value in gait_counts.items()
        },
    }
    if args.report:
        os.makedirs(os.path.dirname(os.path.abspath(args.report)), exist_ok=True)
        with open(args.report, "w") as f:
            json.dump(report, f, indent=2)
        print(f"Wrote playback report: {args.report}")
    print(json.dumps(report, indent=2))
    return report


def main():
    args = get_args()
    if args.task not in ("go2_terrain", "go2_terrain2", "go2_terrain3", "go2_terrain4"):
        raise ValueError("Use --task go2_terrain, go2_terrain2, go2_terrain3 or go2_terrain4")
    return run_playback(args)


if __name__ == "__main__":
    main()
