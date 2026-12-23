"""Evaluate an exported Go2 terrain policy in Isaac Gym across terrain families.

The terrain task assigns one environment per terrain family when
`terrain.fixed_family=None` and `num_envs == num_cols`, so eight environments
cover flat, rough, slopes, stairs, obstacles and stepping stones simultaneously.
Levels and fixed commands are swept in-process without retraining.

Example:
    ./bin/run python verification/validate_go2_terrain_isaac.py \
        --policy logs/go2_terrain/<run>/exported/model_1300/policy_1.pt \
        --levels 0,3,6,7 --duration 3 \
        --output logs/go2_terrain/validation/isaac_summary.json
"""
import argparse
import json
from pathlib import Path
import sys
import time

import isaacgym  # noqa: F401  (must precede torch)
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from legged_gym.envs import *  # noqa: E402,F401  (registers tasks before utils)
from legged_gym.utils import get_args, task_registry  # noqa: E402

GAIT_KEYS = ("diag_a", "diag_b", "all4", "flight", "other")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("go2_terrain", "go2_terrain2", "go2_terrain3", "go2_terrain4"),
                        default="go2_terrain")
    parser.add_argument("--policy", type=Path, required=True,
                        help="Exported TorchScript policy_1.pt")
    parser.add_argument("--levels", type=str, default="0,3,6,7")
    parser.add_argument("--commands", type=str,
                        default="0.4,0,0;0,0,0.8;-0.2,0,0")
    parser.add_argument("--duration", type=float, default=3.0)
    parser.add_argument("--warmup", type=float, default=0.5)
    parser.add_argument("--terrain-seed", type=int, default=0)
    parser.add_argument("--num-threads", type=int, default=4)
    parser.add_argument("--output", type=Path)
    return parser.parse_args(argv)


def parse_commands(text):
    commands = []
    for chunk in text.split(";"):
        chunk = chunk.strip()
        if not chunk:
            continue
        values = [float(value) for value in chunk.split(",")]
        if len(values) != 3:
            raise ValueError(f"Expected vx,vy,yaw triple, got: {chunk}")
        commands.append(values)
    if not commands:
        raise ValueError("No commands provided")
    return commands


def _make_env(num_threads, terrain_seed, task):
    old_argv = sys.argv
    sys.argv = [
        "validate_go2_terrain_isaac.py",
        "--task", task,
        "--num_envs", "8",
        "--headless",
        "--num_threads", str(int(num_threads)),
        "--terrain-seed", str(int(terrain_seed)),
    ]
    try:
        cli_args = get_args()
    finally:
        sys.argv = old_argv
    env_cfg, _ = task_registry.get_cfgs(name=task)
    env_cfg.env.num_envs = 8
    env_cfg.env.test = False
    env_cfg.terrain.curriculum = False
    env_cfg.terrain.fixed_level = None
    env_cfg.terrain.fixed_family = None
    env_cfg.terrain.seed = int(terrain_seed)
    env_cfg.noise.add_noise = False
    for attr in ("randomize_friction", "randomize_base_mass", "push_robots"):
        if hasattr(env_cfg.domain_rand, attr):
            setattr(env_cfg.domain_rand, attr, False)
    env, _ = task_registry.make_env(name=task, args=cli_args, env_cfg=env_cfg)
    return env


def _empty_stats(num_envs):
    zeros = lambda: np.zeros(num_envs, dtype=np.float64)
    return {
        "samples": zeros(),
        "vx_sum": zeros(), "vy_sum": zeros(), "yaw_sum": zeros(),
        "height_sum": zeros(),
        "ground_gain_max": zeros(),
        "ground_gain_min": zeros(),
        "tilt_max": zeros(),
        "slip_sum": zeros(), "slip_count": zeros(),
        "contact_sum": zeros(),
        "clearance_max": np.zeros((num_envs, 4), dtype=np.float64),
        "swing_sum": np.zeros((num_envs, 4), dtype=np.float64),
        "swing_count": np.zeros((num_envs, 4), dtype=np.float64),
        "gait": {key: zeros() for key in GAIT_KEYS},
        "active": np.ones(num_envs, dtype=bool),
        "failure": [None] * num_envs,
    }


def run_episode(env, policy, level, command, duration, warmup):
    num_envs = env.num_envs
    all_ids = torch.arange(num_envs, device=env.device, dtype=torch.long)
    env.terrain_levels[:] = int(level)
    env.terrain_types[:] = all_ids % env.terrain_atlas.num_cols
    env._update_env_origins(all_ids)
    env.fixed_command = torch.tensor(
        [command], device=env.device, dtype=torch.float).repeat(num_envs, 1)
    obs, _ = env.reset()
    warmup_steps = int(round(max(0.0, warmup) / env.dt))
    for _ in range(warmup_steps):
        with torch.no_grad():
            actions = policy(obs.detach())
        obs, _, _, _, _ = env.step(actions.detach())
    stats = _empty_stats(num_envs)
    start_xy = env.root_states[:, :2].cpu().numpy().copy()
    start_ground = env._base_ground_height().detach().cpu().numpy().copy()
    last_xy = start_xy.copy()
    last_ground = start_ground.copy()
    foot_index = {name: int(index) for name, index in env._foot_positions.items()}
    total_steps = max(1, int(round(max(0.0, duration) / env.dt)))
    for _ in range(total_steps):
        with torch.no_grad():
            actions = policy(obs.detach())
        obs, _, _, dones, _ = env.step(actions.detach())
        dones_np = dones.detach().cpu().numpy().astype(bool)
        timeout_np = env.time_out_buf.detach().cpu().numpy().astype(bool)
        newly_failed = stats["active"] & dones_np
        for index in np.nonzero(newly_failed)[0]:
            stats["failure"][index] = "boundary" if timeout_np[index] else "physical"
        stats["active"] &= ~newly_failed
        mask = stats["active"]
        if not mask.any():
            continue
        last_xy[mask] = env.root_states[:, :2].cpu().numpy()[mask]
        with torch.no_grad():
            lin = env.base_lin_vel[:, :2].detach().cpu().numpy()
            ang = env.base_ang_vel[:, 2].detach().cpu().numpy()
            height = (env.root_states[:, 2] - env._base_ground_height()
                      ).detach().cpu().numpy()
            ground = env._base_ground_height().detach().cpu().numpy()
            rpy = env.rpy.detach().cpu().numpy()
            clearance = (env.rigid_body_states[:, env.feet_indices, 2]
                         - env._foot_ground_height()
                         - float(env.cfg.rewards.foot_radius)).detach().cpu().numpy()
            contact = (env.contact_forces[:, env.feet_indices, 2] > 1.0)
            contact_np = contact.detach().cpu().numpy()
            foot_velocity = env.rigid_body_states[:, env.feet_indices, 7:9]
            slip = torch.sqrt(foot_velocity.square().sum(dim=-1))
            slip_np = slip.detach().cpu().numpy()
            fl = contact[:, foot_index["FL_foot"]]
            fr = contact[:, foot_index["FR_foot"]]
            rl = contact[:, foot_index["RL_foot"]]
            rr = contact[:, foot_index["RR_foot"]]
            masks = {
                "diag_a": fl & rr & (~fr) & (~rl),
                "diag_b": fr & rl & (~fl) & (~rr),
                "all4": fl & fr & rl & rr,
                "flight": (~fl) & (~fr) & (~rl) & (~rr),
            }
            masks["other"] = ~(masks["diag_a"] | masks["diag_b"] |
                               masks["all4"] | masks["flight"])
            gait_np = {key: value.detach().cpu().numpy() for key, value in masks.items()}
        stats["samples"][mask] += 1.0
        stats["vx_sum"][mask] += lin[mask, 0]
        stats["vy_sum"][mask] += lin[mask, 1]
        stats["yaw_sum"][mask] += ang[mask]
        stats["height_sum"][mask] += height[mask]
        ground_gain = ground[mask] - start_ground[mask]
        stats["ground_gain_max"][mask] = np.maximum(
            stats["ground_gain_max"][mask], ground_gain)
        stats["ground_gain_min"][mask] = np.minimum(
            stats["ground_gain_min"][mask], ground_gain)
        last_ground[mask] = ground[mask]
        stats["tilt_max"][mask] = np.maximum(
            stats["tilt_max"][mask],
            np.degrees(np.abs(rpy[mask, :2]).max(axis=1)))
        stats["contact_sum"][mask] += contact_np[mask].mean(axis=1)
        for foot in range(4):
            foot_contact = contact_np[:, foot]
            stats["clearance_max"][mask, foot] = np.maximum(
                stats["clearance_max"][mask, foot], clearance[mask, foot])
            swing = mask & (~foot_contact)
            stats["swing_sum"][swing, foot] += clearance[swing, foot]
            stats["swing_count"][swing, foot] += 1.0
            touching = mask & foot_contact
            stats["slip_sum"][touching] += slip_np[touching, foot]
            stats["slip_count"][touching] += 1.0
        for key in GAIT_KEYS:
            stats["gait"][key][mask] += gait_np[key][mask]
    families = list(env.terrain_atlas.families)
    results = []
    command_norm = float(np.linalg.norm(command[:2]))
    if command_norm > 1e-6:
        direction = np.asarray(command[:2], dtype=np.float64) / command_norm
    else:
        direction = None
    step_heights = {family: float(env.terrain_atlas.stairs_step_height(level, family))
                    if family in ("stairs_up", "stairs_down") else 0.0
                    for family in families}
    for index, family in enumerate(families):
        n = max(1.0, stats["samples"][index])
        contact_fraction = stats["contact_sum"][index] / n
        swing_clearance = [
            float(stats["swing_sum"][index, foot] / stats["swing_count"][index, foot])
            if stats["swing_count"][index, foot] > 0 else None for foot in range(4)
        ]
        gait_fraction = {key: float(stats["gait"][key][index] / n) for key in GAIT_KEYS}
        net_forward = None
        if direction is not None:
            net_forward = float(np.dot(last_xy[index] - start_xy[index], direction))
        gain_max = float(stats["ground_gain_max"][index])
        gain_min = float(stats["ground_gain_min"][index])
        if family == "stairs_down":
            gain_max_signed = -gain_min
        elif family == "stairs_up":
            gain_max_signed = gain_max
        else:
            gain_max_signed = gain_max
        step_height = step_heights[family]
        result = {
            "family": family,
            "survived": bool(stats["active"][index]),
            "failure": stats["failure"][index],
            "samples": int(stats["samples"][index]),
            "xy_start": start_xy[index].tolist(),
            "xy_end": last_xy[index].tolist(),
            "net_forward_m": net_forward,
            "pass_2p1m": bool(net_forward is not None and net_forward >= 2.1),
            "ground_gain_max_m": gain_max,
            "ground_gain_min_m": gain_min,
            "end_ground_gain_m": float(last_ground[index] - start_ground[index]),
            "stair_step_height_m": step_height,
            "steps_climbed_est": int(np.floor(max(0.0, gain_max_signed) / step_height + 0.15))
            if step_height > 1e-6 else 0,
            "steps_climbed_float": max(0.0, gain_max_signed) / step_height
            if step_height > 1e-6 else 0.0,
            "vx_mean": float(stats["vx_sum"][index] / n),
            "vy_mean": float(stats["vy_sum"][index] / n),
            "yaw_rate_mean": float(stats["yaw_sum"][index] / n),
            "height_above_ground_mean_m": float(stats["height_sum"][index] / n),
            "tilt_max_deg": float(stats["tilt_max"][index]),
            "contact_fraction": float(contact_fraction),
            "slip_speed_mean_mps": (
                float(stats["slip_sum"][index] / stats["slip_count"][index])
                if stats["slip_count"][index] > 0 else None),
            "clearance_max_m": [float(v) for v in stats["clearance_max"][index]],
            "swing_clearance_mean_m": swing_clearance,
            "gait_fractions": gait_fraction,
            "diagonal_fraction": gait_fraction["diag_a"] + gait_fraction["diag_b"],
        }
        results.append(result)
    return results


def main(argv=None):
    args = parse_args(argv)
    policy_path = args.policy.resolve()
    if not policy_path.is_file():
        raise FileNotFoundError(f"Policy not found: {policy_path}")
    levels = [int(value) for value in args.levels.split(",") if value.strip()]
    commands = parse_commands(args.commands)
    env = _make_env(args.num_threads, args.terrain_seed, args.task)
    if any(not 0 <= level < env.terrain_atlas.num_rows for level in levels):
        raise ValueError(f"Invalid levels for {args.task}: {levels}")
    policy = torch.jit.load(str(policy_path), map_location=env.device)
    policy.eval()
    report = {
        "task": args.task,
        "policy": str(policy_path),
        "terrain_seed": int(args.terrain_seed),
        "levels": levels,
        "commands": commands,
        "duration_s": float(args.duration),
        "warmup_s": float(args.warmup),
        "num_envs": int(env.num_envs),
        "families": list(env.terrain_atlas.families),
        "results": [],
    }
    started = time.time()
    trial_count = 0
    survived_count = 0
    for level in levels:
        for command in commands:
            results = run_episode(env, policy, level, command, args.duration, args.warmup)
            trial_count += len(results)
            survived_count += sum(1 for row in results if row["survived"])
            line_parts = []
            for row in results:
                if row["survived"]:
                    line_parts.append(
                        f"{row['family']}:vx={row['vx_mean']:.2f},yaw={row['yaw_rate_mean']:.2f},"
                        f"diag={row['diagonal_fraction']:.2f},tilt={row['tilt_max_deg']:.1f}")
                else:
                    line_parts.append(f"{row['family']}:FAIL({row['failure']})")
            print(f"[isaac-eval] L{level} cmd={command} " + " | ".join(line_parts), flush=True)
            report["results"].append({
                "level": int(level),
                "command": command,
                "families": results,
            })
    report["elapsed_s"] = time.time() - started
    report["summary"] = {
        "trials": trial_count,
        "survived": survived_count,
        "survival_rate": float(survived_count / max(1, trial_count)),
    }
    output = (args.output or ROOT / "logs" / args.task / "validation/isaac_summary.json").resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(f"[isaac-eval] survival {survived_count}/{trial_count} "
          f"({report['summary']['survival_rate'] * 100:.1f}%)", flush=True)
    print(f"[isaac-eval] wrote {output}", flush=True)
    return report


if __name__ == "__main__":
    main()
