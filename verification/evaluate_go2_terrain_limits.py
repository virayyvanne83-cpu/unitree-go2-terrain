"""Evaluate Go2 omni-directional limits in one continuous MuJoCo atlas scene.

This complements validate_go2_terrain_sim2sim.py with two stress modes:
  * constant commands that may cross terrain-tile boundaries (full atlas);
  * command schedules that switch every few seconds within one episode.

Example:
    ./bin/run python verification/evaluate_go2_terrain_limits.py \
        --task go2_terrain3 --policy <policy_1.pt> \
        --levels 0,4,8,12,15 --duration 2 --allow-tile-crossing \
        --commands "0.8,0,0;0,0.8,0;0,0,0.8;-0.8,0,0" \
        --output-dir logs/go2_terrain3/validation/limits_example \
        --report logs/go2_terrain3/validation/limits_example.json
"""
import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
DEPLOY = ROOT / "deploy/deploy_mujoco"
for path in (str(ROOT), str(DEPLOY)):
    if path not in sys.path:
        sys.path.insert(0, path)

from deploy_go2 import Go2Simulation, resolve  # noqa: E402
import export_go2_terrain as terrain_export  # noqa: E402
import evaluate_go2_terrain as terrain_eval  # noqa: E402
from legged_gym.terrain_curriculum import TERRAIN_TASKS, TerrainAtlas  # noqa: E402
import validate_go2_terrain_sim2sim as terrain_validator  # noqa: E402


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=TERRAIN_TASKS, default="go2_terrain3")
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--levels", type=str, default="0,4,8,12,15")
    parser.add_argument("--families", type=str, default=None)
    parser.add_argument("--commands", type=str,
                        default="0.4,0,0;0,0,0.8;-0.2,0,0")
    parser.add_argument("--schedule", type=str, default=None,
                        help="Segments like '0.8,0,0@2;0,0,0.8@2'; overrides --commands")
    parser.add_argument("--duration", type=float, default=3.0)
    parser.add_argument("--warmup", type=float, default=0.5)
    parser.add_argument("--allow-tile-crossing", action="store_true",
                        help="Use full-atlas bounds instead of the spawn tile bounds")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--report", type=Path, default=None)
    parser.add_argument("--reuse-existing", action="store_true")
    return parser.parse_args(argv)


def parse_schedule(text):
    schedule = []
    for chunk in text.split(";"):
        chunk = chunk.strip()
        if not chunk:
            continue
        if "@" not in chunk:
            raise ValueError("Schedule segments need (vx,vy,yaw)@duration")
        command_text, duration_text = chunk.rsplit("@", 1)
        command = [float(x) for x in command_text.split(",")]
        if len(command) != 3:
            raise ValueError("Each schedule command needs three values")
        duration = float(duration_text)
        if duration <= 0.0:
            raise ValueError("Each schedule segment needs positive duration")
        schedule.append((command, duration))
    if not schedule:
        raise ValueError("Schedule is empty")
    return schedule


def _mean(values):
    values = [float(v) for v in values if v is not None and np.isfinite(v)]
    return float(np.mean(values)) if values else None


def _tracking_stats(rows):
    linear_ratio = []
    linear_sign = []
    linear_rmse = []
    yaw_ratio = []
    yaw_sign = []
    for row in rows:
        command = row.get("command", [0.0, 0.0, 0.0])
        norm_xy = math.hypot(float(command[0]), float(command[1]))
        if norm_xy > 1e-6:
            speed = row.get("progress_speed_mean")
            if speed is not None:
                linear_ratio.append(float(speed) / norm_xy)
                linear_sign.append(float(speed) > 0.0)
        if abs(float(command[2])) > 1e-6:
            rate = row.get("yaw_rate_mean")
            if rate is not None:
                yaw_ratio.append(float(rate) / float(command[2]))
                yaw_sign.append(float(rate) * float(command[2]) > 0.0)
        vx_rmse = row.get("vx_err_rmse")
        vy_rmse = row.get("vy_err_rmse")
        if vx_rmse is not None and vy_rmse is not None:
            linear_rmse.append(math.hypot(float(vx_rmse), float(vy_rmse)))
    return {
        "linear_vel_err_rmse_mean": _mean(linear_rmse),
        "lin_tracking_ratio_mean": _mean(linear_ratio),
        "lin_sign_agreement_rate": _mean(linear_sign),
        "yaw_tracking_ratio_mean": _mean(yaw_ratio),
        "yaw_sign_agreement_rate": _mean(yaw_sign),
    }


def summarize_rows(rows, include_tracking=True):
    if not rows:
        return {}
    result = {
        "trials": len(rows),
        "survived": int(sum(bool(r.get("survived")) for r in rows)),
        "survival_rate": float(np.mean([bool(r.get("survived")) for r in rows])),
        "vx_mean": _mean([r.get("vx_mean") for r in rows]),
        "vy_mean": _mean([r.get("vy_mean") for r in rows]),
        "yaw_rate_mean": _mean([r.get("yaw_rate_mean") for r in rows]),
        "progress_speed_mean": _mean([r.get("progress_speed_mean") for r in rows]),
        "vx_err_rmse_mean": _mean([r.get("vx_err_rmse") for r in rows]),
        "vy_err_rmse_mean": _mean([r.get("vy_err_rmse") for r in rows]),
        "yaw_rate_err_rmse_mean": _mean([r.get("yaw_rate_err_rmse") for r in rows]),
        "tilt_max_mean_deg": _mean([r.get("tilt_max") for r in rows]),
        "base_height_mean_m": _mean([r.get("base_height_mean") for r in rows]),
        "slip_speed_mean_mps": _mean([r.get("slip_speed_mean_mps") for r in rows]),
        "diagonal_fraction_mean": _mean([
            r.get("gait_fractions", {}).get("diag_a", 0.0) +
            r.get("gait_fractions", {}).get("diag_b", 0.0) for r in rows]),
        "torque_ratio_peak_mean": _mean([r.get("torque_ratio_peak") for r in rows]),
        "duration_s_mean": _mean([r.get("duration_s") for r in rows]),
        "net_displacement_mean_m": _mean([r.get("net_displacement_m") for r in rows]),
        "net_along_command_mean_m": _mean([
            r.get("net_along_command_m") for r in rows]),
        "failure_reasons": dict(Counter(
            str(r.get("failure_reason")) for r in rows
            if not r.get("survived"))),
    }
    if include_tracking:
        result.update(_tracking_stats(rows))
    return result


def summarize_schedules(trials):
    failures = [
        {"level": t["level"], "family": t["family"],
         "reason": t["result"].get("failure_reason")}
        for t in trials if not t["result"].get("survived")
    ]
    by_family = defaultdict(list)
    by_level = defaultdict(list)
    all_segments = []
    for trial in trials:
        result = trial["result"]
        by_family[trial["family"]].append(result)
        by_level[str(trial["level"])].append(result)
        for segment in result.get("segments", []):
            row = dict(segment)
            row["level"] = trial["level"]
            row["family"] = trial["family"]
            row["trial_survived"] = result.get("survived")
            all_segments.append(row)
    by_segment_index = defaultdict(list)
    by_segment_command = defaultdict(list)
    for row in all_segments:
        by_segment_index[str(row["index"])].append(row)
        key = ",".join(f"{value:.2f}" for value in row["command"])
        by_segment_command[key].append(row)
    return {
        "overall": summarize_rows([t["result"] for t in trials]),
        "by_family": {k: summarize_rows(v) for k, v in by_family.items()},
        "by_level": {k: summarize_rows(v) for k, v in by_level.items()},
        "by_segment_index": {k: summarize_rows(v) for k, v in by_segment_index.items()},
        "by_segment_command": {k: summarize_rows(v) for k, v in by_segment_command.items()},
        "failures": failures,
    }


def main(argv=None):
    args = parse_args(argv)
    policy = args.policy.resolve()
    if not policy.is_file():
        raise FileNotFoundError(f"Policy not found: {policy}")
    atlas = TerrainAtlas(geometry=TERRAIN_TASKS[args.task], seed=int(args.seed))
    levels = [int(value) for value in args.levels.split(",") if value.strip()]
    families = ([value.strip() for value in args.families.split(",")]
                if args.families else list(atlas.families))
    for level in levels:
        if not 0 <= level < atlas.num_rows:
            raise ValueError(f"level {level} out of range [0, {atlas.num_rows - 1}]")
    for family in families:
        atlas.family_index(family)
    schedule = parse_schedule(args.schedule) if args.schedule else None
    commands = [] if schedule else terrain_eval.parse_commands(args.commands)
    if not schedule and (args.duration <= 0.0 or args.warmup < 0.0):
        raise ValueError("duration must be > 0 and warmup >= 0")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report_path = args.report or (args.output_dir / "summary.json")

    torch.set_num_threads(1)
    template = ROOT / "deploy/deploy_mujoco/configs/go2.yaml"
    full_atlas_dir = args.output_dir / f"full_atlas_seed{int(args.seed)}"
    full_atlas_config_path = full_atlas_dir / "go2.yaml"
    full_atlas_meta_path = full_atlas_dir / "terrain.json"
    if not (args.reuse_existing and full_atlas_config_path.is_file()
            and full_atlas_meta_path.is_file()
            and (full_atlas_dir / "scene.xml").is_file()):
        export_args = argparse.Namespace(
            task=args.task, level=levels[0], family=families[0],
            seed=int(args.seed), output_dir=full_atlas_dir,
            config_template=template, policy=policy, base_z=0.1,
            skip_verify=False, full_atlas=True)
        metadata = terrain_export.export(export_args)
    else:
        metadata = json.loads(full_atlas_meta_path.read_text())
    if metadata.get("task", "go2_terrain") != args.task:
        raise ValueError("Cached atlas belongs to a different task")
    full_config = yaml.safe_load(full_atlas_config_path.read_text())

    trials = []
    records = []
    started = time.time()
    for level in levels:
        for family in families:
            tile_dir = args.output_dir / f"L{level}_{family}_seed{args.seed}"
            config_path = tile_dir / "go2.yaml"
            metadata_path = tile_dir / "terrain.json"
            if not (args.reuse_existing and config_path.is_file()
                    and metadata_path.is_file()):
                tile_dir.mkdir(parents=True, exist_ok=True)
                spawn_xy = terrain_export.tile_center_in_full_atlas(
                    atlas, level, atlas.family_index(family))
                cfg = dict(full_config)
                cfg["xml_path"] = str((full_atlas_dir / "scene.xml").resolve())
                cfg["policy_path"] = str(policy)
                cfg["spawn_xy"] = [float(spawn_xy[0]), float(spawn_xy[1])]
                cfg["terrain_tile_center"] = list(cfg["spawn_xy"])
                cfg["terrain_tile_half_size"] = [
                    atlas.tile_length / 2.0, atlas.tile_width / 2.0]
                config_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
                tile_metadata = dict(metadata)
                tile_metadata.update({
                    "mode": "full_atlas",
                    "spawn_tile": {"level": level, "family": family,
                                   "family_index": atlas.family_index(family)},
                    "spawn_xy": cfg["spawn_xy"],
                    "terrain_tile_center": cfg["spawn_xy"],
                    "terrain_tile_half_size": cfg["terrain_tile_half_size"],
                    "full_atlas_scene": str((full_atlas_dir / "scene.xml").resolve()),
                })
                metadata_path.write_text(json.dumps(tile_metadata, indent=2) + "\n")
            cfg = yaml.safe_load(config_path.read_text())
            cfg["policy_path"] = str(policy)
            sim = Go2Simulation(cfg, resolve(cfg["policy_path"]))
            probe = terrain_eval.TerrainProbe(sim)
            if schedule:
                result = terrain_eval.run_command_schedule(
                    sim, probe, schedule, warmup=float(args.warmup),
                    allow_tile_crossing=bool(args.allow_tile_crossing))
                trials.append({"level": level, "family": family, "result": result})
                segment_word = f"segments={len(result.get('segments', []))}"
                print(f"[limits] L{level} {family:14s} schedule {segment_word} "
                      f"survived={result.get('survived')} "
                      f"tilt={result.get('tilt_max', 0.0):.1f} "
                      f"height={result.get('base_height_mean', 0.0):.3f} "
                      f"reason={result.get('failure_reason')}", flush=True)
            else:
                results = []
                for command in commands:
                    result = terrain_eval.run_episode(
                        sim, probe, command, float(args.duration),
                        float(args.warmup),
                        allow_tile_crossing=bool(args.allow_tile_crossing))
                    results.append(result)
                    print(f"[limits] L{level} {family:14s} "
                          f"cmd=({command[0]:.2f},{command[1]:.2f},{command[2]:.2f}) "
                          f"survived={result.get('survived')} "
                          f"vx={result.get('vx_mean', 0.0):.3f} "
                          f"vy={result.get('vy_mean', 0.0):.3f} "
                          f"yaw={result.get('yaw_rate_mean', 0.0):.3f} "
                          f"tilt={result.get('tilt_max', 0.0):.1f} "
                          f"reason={result.get('failure_reason')}", flush=True)
                records.append({"level": level, "family": family, "results": results})

    if schedule:
        aggregate = summarize_schedules(trials)
    else:
        aggregate = terrain_validator._aggregate(records)
    report = {
        "mode": "schedule" if schedule else "constant",
        "task": args.task,
        "policy": str(policy),
        "seed": int(args.seed),
        "full_atlas": True,
        "full_atlas_scene": str((full_atlas_dir / "scene.xml").resolve()),
        "levels": levels,
        "families": families,
        "allow_tile_crossing": bool(args.allow_tile_crossing),
        "commands": [list(c) for c in commands],
        "schedule": [{"command": list(c), "duration_s": d}
                     for c, d in schedule] if schedule else None,
        "duration_s": float(args.duration) if not schedule else None,
        "warmup_s": float(args.warmup),
        "elapsed_s": time.time() - started,
        "aggregate": aggregate,
        "trials": trials if schedule else records,
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"[limits] wrote {report_path}", flush=True)
    overall = aggregate["overall"]
    print(f"[limits] survival {overall.get('survived')}/{overall.get('trials')} "
          f"({overall.get('survival_rate', 0.0) * 100:.1f}%)", flush=True)
    return report


if __name__ == "__main__":
    main()
