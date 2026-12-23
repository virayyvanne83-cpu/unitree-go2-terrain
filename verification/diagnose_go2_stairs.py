"""Diagnose Go2 stair-climbing behaviour for exported terrain policies.

Runs fixed-command stair episodes on a full-atlas MuJoCo scene and records
directional progress, height/step gain, stalls, clearances and failure modes.

Example:
    ./bin/run python verification/diagnose_go2_stairs.py \
        --task go2_terrain2 \
        --policy 1300=logs/go2_terrain/Dec15_12-58-47_curriculum_v2/exported/model_1300/policy_1.pt \
        --policy 1650=logs/go2_terrain2/Dec15_21-00-06_from_L7_1024/exported/model_1650/policy_1.pt \
        --policy 2500=logs/go2_terrain2/Dec15_21-00-06_from_L7_1024/exported/model_2500/policy_1.pt \
        --report logs/go2_terrain2/validation/diagnose_stairs/summary.json
"""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import sys
import time

import mujoco
import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
DEPLOY = ROOT / "deploy/deploy_mujoco"
for path in (str(ROOT), str(DEPLOY)):
    if path not in sys.path:
        sys.path.insert(0, path)

from deploy_go2 import Go2Simulation, resolve, rotation, rpy  # noqa: E402
import export_go2_terrain as terrain_export  # noqa: E402
import evaluate_go2_terrain as terrain_eval  # noqa: E402
from legged_gym.terrain_curriculum import TERRAIN_TASKS, TerrainAtlas  # noqa: E402

FOOT_NAMES = ("FL", "FR", "RL", "RR")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=TERRAIN_TASKS, default="go2_terrain2")
    parser.add_argument("--policy", action="append", required=True,
                        help="LABEL=PATH exported TorchScript policy; repeatable")
    parser.add_argument("--levels", type=str, default="7,8,9,10,11,12,13,14,15")
    parser.add_argument("--families", type=str, default="stairs_up,stairs_down")
    parser.add_argument("--commands", type=str, default="0.4,0,0;-0.4,0,0")
    parser.add_argument("--duration", type=float, default=6.5)
    parser.add_argument("--warmup", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-dir", type=Path,
                        default=ROOT / "logs/go2_terrain2/validation/diagnose_stairs")
    parser.add_argument("--report", type=Path, default=None)
    parser.add_argument("--reuse-existing", action="store_true")
    return parser.parse_args(argv)


def parse_policies(items):
    policies = []
    seen = set()
    for item in items:
        if "=" not in item:
            raise ValueError(f"--policy must be LABEL=PATH, got {item!r}")
        label, raw_path = item.split("=", 1)
        path = (ROOT / raw_path).resolve()
        if label in seen:
            raise ValueError(f"Duplicate policy label: {label}")
        if not path.is_file():
            raise FileNotFoundError(f"Policy not found: {path}")
        seen.add(label)
        policies.append((label, path))
    return policies


def parse_list(text):
    return [item.strip() for item in text.split(",") if item.strip()]


def stairs_info(atlas, level, family):
    """Infer step height from the actual atlas height profile."""
    tile = atlas.heights[level, atlas.family_index(family)]
    j = atlas.ny // 2
    i0 = int(round((atlas.tile_length / 2.0 + 1.5) / atlas.h))
    i1 = int(round((atlas.tile_length / 2.0 + 3.2) / atlas.h))
    profile = np.unique(np.round(tile[i0:i1 + 1, j].astype(float), 4))
    diffs = np.abs(np.diff(profile))
    diffs = diffs[diffs > 1e-4]
    if len(diffs) == 0:
        return {"step_height_m": 0.0, "sign": 1.0}
    # The repeated tread values make the median positive jump the step height.
    step_height = float(np.median(diffs))
    sign = -1.0 if family == "stairs_down" else 1.0
    return {"step_height_m": step_height, "sign": sign}


def command_direction(command):
    vx, vy = float(command[0]), float(command[1])
    norm = math.hypot(vx, vy)
    if norm < 1e-6:
        return 0.0, 0.0, "turn"
    return vx / norm, vy / norm, "translate"


def run_diagnostic(sim, probe, command, duration, warmup, step_height, sign):
    """Run one episode and return a compact stair-diagnostic record."""
    sim.reset()
    command = np.asarray(command, dtype=float)
    dir_x, dir_y, command_kind = command_direction(command)
    warmup_steps = int(round(max(0.0, warmup) / sim.dt))
    failure_reason = None
    try:
        for _ in range(warmup_steps):
            sim.step(command)
    except FloatingPointError as exc:
        return {"command": command.tolist(), "survived": False,
                "failure_reason": f"warmup: {exc}", "pass_2p1m": False}

    start_x, start_y = float(sim.data.qpos[0]), float(sim.data.qpos[1])
    start_ground = probe.height(start_x, start_y)
    if start_ground is None:
        start_ground = 0.0
    start_matrix = rotation(sim.data.qpos[3:7])
    start_yaw = math.atan2(start_matrix[1, 0], start_matrix[0, 0])
    samples = 0
    xy_samples = 0
    vx_sum = 0.0
    vy_sum = 0.0
    yaw_sum = 0.0
    vx_err_sq = 0.0
    vy_err_sq = 0.0
    yaw_err_sq = 0.0
    tilt_max = 0.0
    base_height_sum = 0.0
    base_height_min = float("inf")
    ground_gain_max = 0.0
    ground_gain_min = 0.0
    forward_max = 0.0
    lateral_max = 0.0
    stall_samples = 0
    stall_run = 0
    stall_run_max = 0
    backward_samples = 0
    speed_samples = 0
    swing_sum = [0.0] * 4
    swing_count = [0] * 4
    clearance_max = [0.0] * 4
    contact_sum = [0.0] * 4
    slip_sum = 0.0
    slip_count = 0
    torque_peak = 0.0
    total_steps = int(round(max(0.0, duration) / sim.dt))
    completed_steps = 0
    for step_index in range(total_steps):
        try:
            sim.step(command)
        except FloatingPointError as exc:
            failure_reason = f"non-finite: {exc}"
            break
        completed_steps = step_index + 1
        ratio = float(np.max(np.abs(sim.last_torque) /
                             np.maximum(sim.torque_limits, 1e-9)))
        torque_peak = max(torque_peak, ratio)
        if sim.control_steps % sim.decimation != 0:
            continue
        x = float(sim.data.qpos[0])
        y = float(sim.data.qpos[1])
        z = float(sim.data.qpos[2])
        ground = probe.height(x, y)
        if ground is None:
            failure_reason = "left terrain tile"
            break
        gain = ground - start_ground
        ground_gain_max = max(ground_gain_max, gain)
        ground_gain_min = min(ground_gain_min, gain)
        forward = (x - start_x) * dir_x + (y - start_y) * dir_y
        lateral = abs((x - start_x) * -dir_y + (y - start_y) * dir_x)
        forward_max = max(forward_max, forward)
        lateral_max = max(lateral_max, lateral)
        if command_kind == "translate":
            world_vx = float(sim.data.qvel[0])
            world_vy = float(sim.data.qvel[1])
            along = world_vx * dir_x + world_vy * dir_y
            xy_samples += 1
            if along < 0.05:
                stall_samples += 1
                stall_run += 1
                stall_run_max = max(stall_run_max, stall_run)
            else:
                stall_run = 0
            if along < -0.05:
                backward_samples += 1
            speed_samples += 1
        vel = sim.com_velocity()
        yaw_rate = float(sim.data.qvel[5])
        vx_sum += float(vel[0])
        vy_sum += float(vel[1])
        yaw_sum += yaw_rate
        vx_err_sq += float((vel[0] - command[0]) ** 2)
        vy_err_sq += float((vel[1] - command[1]) ** 2)
        yaw_err_sq += float((yaw_rate - command[2]) ** 2)
        matrix = rotation(sim.data.qpos[3:7])
        roll, pitch, _ = rpy(matrix)
        tilt = math.degrees(math.acos(max(-1.0, min(1.0, float(matrix[2, 2])))))
        tilt_max = max(tilt_max, tilt)
        base_height = z - ground
        base_height_sum += base_height
        base_height_min = min(base_height_min, base_height)
        contacts = probe.contact_mask()
        for i, geom_id in enumerate(probe.foot_geoms):
            position = sim.data.geom_xpos[geom_id]
            foot_ground = probe.height(float(position[0]), float(position[1]))
            clearance = None if foot_ground is None else float(
                position[2] - foot_ground - probe.foot_radii[i])
            if contacts[i]:
                contact_sum[i] += 1.0
                if i < 4:
                    velocity = np.zeros(6)
                    mujoco.mj_objectVelocity(sim.model, sim.data,
                                             mujoco.mjtObj.mjOBJ_BODY,
                                             probe.foot_bodies[i], velocity, 0)
                    slip = math.hypot(float(velocity[3]), float(velocity[4]))
                    slip_sum += slip
                    slip_count += 1
            elif clearance is not None:
                swing_sum[i] += clearance
                swing_count[i] += 1
            if clearance is not None:
                clearance_max[i] = max(clearance_max[i], clearance)
        samples += 1
        if not probe.in_tile(x, y):
            failure_reason = "left terrain tile"
            break
        if tilt > 65.0:
            failure_reason = f"tilt {tilt:.1f} deg > 65 deg"
            break
        if base_height < 0.12:
            failure_reason = f"base height above terrain {base_height:.3f} m < 0.12 m"
            break
    n = max(1, samples)
    end_x, end_y = float(sim.data.qpos[0]), float(sim.data.qpos[1])
    end_ground = probe.height(end_x, end_y)
    end_matrix = rotation(sim.data.qpos[3:7])
    end_yaw = math.atan2(end_matrix[1, 0], end_matrix[0, 0])
    net_forward = (end_x - start_x) * dir_x + (end_y - start_y) * dir_y
    net_lateral = (end_x - start_x) * -dir_y + (end_y - start_y) * dir_x
    if end_ground is None:
        end_ground = start_ground
    end_gain = end_ground - start_ground
    climb_sign = 1.0 if sign >= 0 else -1.0
    gain_max_signed = ground_gain_max if sign >= 0 else -ground_gain_min
    final_gain_signed = end_gain if sign >= 0 else -end_gain
    step_est = (gain_max_signed / step_height) if step_height > 1e-6 else 0.0
    if step_height > 1e-6:
        steps_climbed = int(math.floor(max(0.0, gain_max_signed) / step_height + 0.15))
    else:
        steps_climbed = 0
    pass_2p1m = bool(failure_reason is None and command_kind == "translate"
                     and net_forward >= 2.1)
    result = {
        "command": command.tolist(),
        "command_kind": command_kind,
        "survived": failure_reason is None,
        "failure_reason": failure_reason,
        "duration_s": completed_steps * sim.dt,
        "samples": samples,
        "net_forward_m": net_forward,
        "net_lateral_m": net_lateral,
        "forward_max_m": forward_max,
        "lateral_max_m": lateral_max,
        "pass_2p1m": pass_2p1m,
        "ground_gain_max_m": ground_gain_max,
        "ground_gain_min_m": ground_gain_min,
        "end_ground_gain_m": end_gain,
        "climb_gain_max_m": gain_max_signed,
        "climb_final_gain_m": final_gain_signed,
        "step_height_m": step_height,
        "steps_climbed_est": steps_climbed,
        "steps_climbed_float": max(0.0, step_est),
        "vx_mean": vx_sum / n,
        "vy_mean": vy_sum / n,
        "yaw_rate_mean": yaw_sum / n,
        "vx_err_rmse": math.sqrt(vx_err_sq / n),
        "vy_err_rmse": math.sqrt(vy_err_sq / n),
        "yaw_rate_err_rmse": math.sqrt(yaw_err_sq / n),
        "tilt_max_deg": tilt_max,
        "base_height_mean_m": base_height_sum / n,
        "base_height_min_m": base_height_min,
        "stall_fraction": (stall_samples / xy_samples) if xy_samples else None,
        "max_stall_duration_s": stall_run_max * sim.dt * sim.decimation,
        "backward_fraction": (backward_samples / speed_samples) if speed_samples else None,
        "yaw_drift_rad": math.atan2(math.sin(end_yaw - start_yaw),
                                    math.cos(end_yaw - start_yaw)),
        "clearance_max_m": {name: clearance_max[i] for i, name in enumerate(FOOT_NAMES)},
        "swing_clearance_mean_m": {
            name: (swing_sum[i] / swing_count[i]) if swing_count[i] else None
            for i, name in enumerate(FOOT_NAMES)},
        "foot_contact_fraction": {name: contact_sum[i] / n for i, name in enumerate(FOOT_NAMES)},
        "slip_speed_mean_mps": (slip_sum / slip_count) if slip_count else None,
        "torque_ratio_peak": torque_peak,
    }
    return result


def _mean(values):
    values = [float(v) for v in values if v is not None and np.isfinite(float(v))]
    return float(np.mean(values)) if values else None


def aggregate(rows):
    if not rows:
        return {}
    return {
        "trials": len(rows),
        "survived": int(sum(bool(r.get("survived")) for r in rows)),
        "passed_2p1m": int(sum(bool(r.get("pass_2p1m")) for r in rows)),
        "pass_rate": _mean([1.0 if r.get("pass_2p1m") else 0.0 for r in rows]),
        "net_forward_m_mean": _mean([r.get("net_forward_m") for r in rows]),
        "climb_gain_max_m_mean": _mean([r.get("climb_gain_max_m") for r in rows]),
        "climb_final_gain_m_mean": _mean([r.get("climb_final_gain_m") for r in rows]),
        "steps_climbed_est_mean": _mean([r.get("steps_climbed_est") for r in rows]),
        "steps_climbed_float_mean": _mean([r.get("steps_climbed_float") for r in rows]),
        "stall_fraction_mean": _mean([r.get("stall_fraction") for r in rows]),
        "max_stall_duration_s_mean": _mean([r.get("max_stall_duration_s") for r in rows]),
        "backward_fraction_mean": _mean([r.get("backward_fraction") for r in rows]),
        "tilt_max_deg_mean": _mean([r.get("tilt_max_deg") for r in rows]),
        "base_height_mean_m": _mean([r.get("base_height_mean_m") for r in rows]),
        "swing_clearance_mean_m": _mean([
            _mean(list(r.get("swing_clearance_mean_m", {}).values())) for r in rows]),
        "clearance_max_m_mean": _mean([
            _mean(list(r.get("clearance_max_m", {}).values())) for r in rows]),
        "slip_speed_mean_mps": _mean([r.get("slip_speed_mean_mps") for r in rows]),
        "torque_ratio_peak_mean": _mean([r.get("torque_ratio_peak") for r in rows]),
        "failure_reasons": sorted({str(r.get("failure_reason")) for r in rows
                                   if r.get("failure_reason")}),
    }


def main(argv=None):
    args = parse_args(argv)
    policies = parse_policies(args.policy)
    levels = [int(v) for v in parse_list(args.levels)]
    families = parse_list(args.families)
    commands = terrain_eval.parse_commands(args.commands)
    atlas = TerrainAtlas(seed=int(args.seed), geometry=TERRAIN_TASKS[args.task])
    for level in levels:
        if not 0 <= level < atlas.num_rows:
            raise ValueError(f"level {level} out of range")
    for family in families:
        atlas.family_index(family)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report_path = args.report or (args.output_dir / "summary.json")
    torch.set_num_threads(1)
    template = ROOT / "deploy/deploy_mujoco/configs/go2.yaml"
    full_atlas_dir = args.output_dir / f"full_atlas_seed{int(args.seed)}"
    config_path = full_atlas_dir / "go2.yaml"
    metadata_path = full_atlas_dir / "terrain.json"
    if (args.reuse_existing and config_path.is_file() and metadata_path.is_file()
            and (full_atlas_dir / "scene.xml").is_file()):
        metadata = json.loads(metadata_path.read_text())
        if metadata.get("task") != args.task:
            raise ValueError("Cached atlas belongs to a different task")
    else:
        export_args = argparse.Namespace(
            task=args.task, level=levels[0], family=families[0], seed=int(args.seed),
            output_dir=full_atlas_dir, config_template=template,
            policy=policies[0][1], base_z=0.1, skip_verify=False, full_atlas=True)
        metadata = terrain_export.export(export_args)
    base_cfg = yaml.safe_load(config_path.read_text())
    trials = []
    started = time.time()
    for level in levels:
        for family in families:
            tile_info = stairs_info(atlas, level, family)
            spawn_xy = terrain_export.tile_center_in_full_atlas(
                atlas, level, atlas.family_index(family))
            tile_cfg = dict(base_cfg)
            tile_cfg["xml_path"] = str((full_atlas_dir / "scene.xml").resolve())
            tile_cfg["spawn_xy"] = [float(spawn_xy[0]), float(spawn_xy[1])]
            tile_cfg["terrain_tile_center"] = list(tile_cfg["spawn_xy"])
            tile_cfg["terrain_tile_half_size"] = [
                atlas.tile_length / 2.0, atlas.tile_width / 2.0]
            for label, policy_path in policies:
                cfg = dict(tile_cfg)
                cfg["policy_path"] = str(policy_path)
                sim = Go2Simulation(cfg, resolve(cfg["policy_path"]))
                probe = terrain_eval.TerrainProbe(sim)
                for command in commands:
                    result = run_diagnostic(
                        sim, probe, command, float(args.duration),
                        float(args.warmup), tile_info["step_height_m"],
                        tile_info["sign"])
                    row = {
                        "policy": label,
                        "policy_path": str(policy_path),
                        "level": int(level),
                        "family": family,
                        "step_height_m": tile_info["step_height_m"],
                        "spawn_xy": [float(spawn_xy[0]), float(spawn_xy[1])],
                        **result,
                    }
                    trials.append(row)
                    stall = result.get("stall_fraction")
                    stall_text = f"{stall:.2f}" if stall is not None else "nan"
                    print(
                        f"[diagnose] {label} L{level:02d} {family:12s} "
                        f"cmd=({command[0]:.2f},{command[1]:.2f},{command[2]:.2f}) "
                        f"surv={result.get('survived')} pass={result.get('pass_2p1m')} "
                        f"net={result.get('net_forward_m', 0.0):.2f} "
                        f"gain={result.get('climb_gain_max_m', 0.0):.2f} "
                        f"steps={result.get('steps_climbed_float', 0.0):.1f} "
                        f"stall={stall_text} tilt={result.get('tilt_max_deg', 0.0):.1f} "
                        f"fail={result.get('failure_reason')}",
                        flush=True)
    policies_summary = {}
    for label, policy_path in policies:
        rows = [r for r in trials if r["policy"] == label]
        policies_summary[label] = {
            "policy_path": str(policy_path),
            "overall": aggregate(rows),
            "by_family": {family: aggregate([r for r in rows if r["family"] == family])
                          for family in families},
            "by_level": {str(level): aggregate([r for r in rows if r["level"] == level])
                         for level in levels},
            "stairs_up_forward": aggregate([
                r for r in rows if r["family"] == "stairs_up"
                and r["command"][0] > 0.0]),
            "stairs_up_backward": aggregate([
                r for r in rows if r["family"] == "stairs_up"
                and r["command"][0] < 0.0]),
        }
    report = {
        "task": args.task,
        "seed": int(args.seed),
        "levels": levels,
        "families": families,
        "commands": [list(c) for c in commands],
        "duration_s": float(args.duration),
        "warmup_s": float(args.warmup),
        "full_atlas_scene": str((full_atlas_dir / "scene.xml").resolve()),
        "elapsed_s": time.time() - started,
        "policies": policies_summary,
        "trials": trials,
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"[diagnose] wrote {report_path}", flush=True)
    for label, summary in policies_summary.items():
        up = summary["stairs_up_forward"]
        overall = summary["overall"]
        print(
            f"[diagnose] {label}: survived {overall.get('survived')}/"
            f"{overall.get('trials')} pass2.1m {overall.get('passed_2p1m')} "
            f"stairs_up_forward net={up.get('net_forward_m_mean')} "
            f"gain={up.get('climb_gain_max_m_mean')} "
            f"steps={up.get('steps_climbed_est_mean')} "
            f"stall={up.get('stall_fraction_mean')}",
            flush=True)
    return report


if __name__ == "__main__":
    main()
