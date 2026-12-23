"""Batch MuJoCo sim-to-sim validation over exported terrain-atlas tiles.

Exports a matrix of terrain tiles from the deterministic TerrainAtlas, then
runs the same fixed commands through deploy_go2.Go2Simulation on each tile and
writes a machine-readable report.

Example:
    ./bin/run python verification/validate_go2_terrain_sim2sim.py \
        --policy logs/go2_terrain/<run>/exported/model_1300/policy_1.pt \
        --levels 0,2,4,6 --duration 3 \
        --output-dir logs/go2_terrain/validation/sim2sim \
        --report logs/go2_terrain/validation/sim2sim_summary.json
"""
import argparse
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


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=TERRAIN_TASKS, default="go2_terrain")
    parser.add_argument("--policy", type=Path, required=True,
                        help="Exported TorchScript Go2 policy")
    parser.add_argument("--levels", type=str, default="0,2,4,6")
    parser.add_argument("--families", type=str, default=None,
                        help="Comma-separated families; default all atlas families")
    parser.add_argument("--commands", type=str,
                        default="0.4,0,0;0,0,0.8;-0.2,0,0",
                        help="Semicolon-separated (vx,vy,yaw) triples")
    parser.add_argument("--duration", type=float, default=3.0)
    parser.add_argument("--warmup", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--report", type=Path, default=None)
    parser.add_argument("--reuse-existing", action="store_true",
                        help="Reuse scene/config already exported in output_dir")
    parser.add_argument("--full-atlas", action="store_true",
                        help="Evaluate all requested tiles in one continuous "
                             "full-atlas scene instead of separate single-tile scenes")
    return parser.parse_args(argv)


def _mean(values):
    values = [v for v in values if v is not None and np.isfinite(v)]
    return float(np.mean(values)) if values else None


def _aggregate(records):
    def summarise(rows):
        if not rows:
            return {}
        survived = [bool(r["survived"]) for r in rows]
        linear_rmse = []
        linear_tracking = []
        linear_sign = []
        yaw_tracking = []
        yaw_sign = []
        for row in rows:
            command = row.get("command", [0.0, 0.0, 0.0])
            norm_xy = math.hypot(float(command[0]), float(command[1]))
            if norm_xy > 1e-6:
                ratio = row.get("progress_speed_mean")
                if ratio is not None:
                    linear_tracking.append(float(ratio) / norm_xy)
                    linear_sign.append(float(ratio) > 0.0)
            if abs(float(command[2])) > 1e-6:
                yaw_mean = row.get("yaw_rate_mean")
                if yaw_mean is not None:
                    yaw_tracking.append(float(yaw_mean) / float(command[2]))
                    yaw_sign.append(float(yaw_mean) * float(command[2]) > 0.0)
            vx_rmse = row.get("vx_err_rmse")
            vy_rmse = row.get("vy_err_rmse")
            if vx_rmse is not None and vy_rmse is not None:
                linear_rmse.append(math.hypot(float(vx_rmse), float(vy_rmse)))
        return {
            "trials": len(rows),
            "survived": int(sum(survived)),
            "survival_rate": float(np.mean(survived)),
            "vx_err_rmse_mean": _mean([r.get("vx_err_rmse") for r in rows]),
            "vy_err_rmse_mean": _mean([r.get("vy_err_rmse") for r in rows]),
            "yaw_rate_err_rmse_mean": _mean([r.get("yaw_rate_err_rmse") for r in rows]),
            "vx_mean": _mean([r.get("vx_mean") for r in rows]),
            "vy_mean": _mean([r.get("vy_mean") for r in rows]),
            "yaw_rate_mean": _mean([r.get("yaw_rate_mean") for r in rows]),
            "progress_speed_mean": _mean([r.get("progress_speed_mean") for r in rows]),
            "net_displacement_mean_m": _mean([r.get("net_displacement_m") for r in rows]),
            "net_along_command_mean_m": _mean([
                r.get("net_along_command_m") for r in rows]),
            "tilt_max_mean_deg": _mean([r.get("tilt_max") for r in rows]),
            "base_height_mean_m": _mean([r.get("base_height_mean") for r in rows]),
            "slip_speed_mean_mps": _mean([r.get("slip_speed_mean_mps") for r in rows]),
            "diagonal_fraction_mean": _mean([
                r.get("gait_fractions", {}).get("diag_a", 0.0) +
                r.get("gait_fractions", {}).get("diag_b", 0.0) for r in rows
            ]),
            "torque_ratio_peak_mean": _mean([r.get("torque_ratio_peak") for r in rows]),
            "linear_vel_err_rmse_mean": _mean(linear_rmse),
            "lin_tracking_ratio_mean": _mean(linear_tracking),
            "lin_sign_agreement_rate": _mean(linear_sign),
            "yaw_tracking_ratio_mean": _mean(yaw_tracking),
            "yaw_sign_agreement_rate": _mean(yaw_sign),
        }

    flat = []
    by_family = {}
    by_command = {}
    for tile in records:
        for result in tile["results"]:
            row = dict(result)
            row["level"] = tile["level"]
            row["family"] = tile["family"]
            flat.append(row)
            by_family.setdefault(tile["family"], []).append(row)
            command_key = ",".join(f"{value:.2f}" for value in result["command"])
            by_command.setdefault(command_key, []).append(row)
    failures = [
        {"level": r["level"], "family": r["family"], "command": r["command"],
         "reason": r.get("failure_reason")}
        for r in flat if not r.get("survived")
    ]
    return {
        "overall": summarise(flat),
        "by_family": {name: summarise(rows) for name, rows in by_family.items()},
        "by_command": {name: summarise(rows) for name, rows in by_command.items()},
        "failures": failures,
    }


def main(argv=None):
    args = parse_args(argv)
    policy = args.policy.resolve()
    if not policy.is_file():
        raise FileNotFoundError(f"Policy not found: {policy}")
    args.output_dir = args.output_dir or ROOT / "logs" / args.task / "validation/sim2sim"
    atlas = TerrainAtlas(geometry=TERRAIN_TASKS[args.task], seed=int(args.seed))
    levels = [int(value) for value in args.levels.split(",") if value.strip()]
    families = ([value.strip() for value in args.families.split(",")]
                if args.families else list(atlas.families))
    for level in levels:
        if not 0 <= level < atlas.num_rows:
            raise ValueError(f"level {level} out of range [0, {atlas.num_rows - 1}]")
    for family in families:
        atlas.family_index(family)
    commands = terrain_eval.parse_commands(args.commands)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report_path = args.report or (args.output_dir / "summary.json")

    torch.set_num_threads(1)
    template = ROOT / "deploy/deploy_mujoco/configs/go2.yaml"
    full_atlas_dir = None
    full_atlas_metadata = None
    full_atlas_config = None
    if args.full_atlas:
        full_atlas_dir = args.output_dir / f"full_atlas_seed{int(args.seed)}"
        full_atlas_config_path = full_atlas_dir / "go2.yaml"
        full_atlas_meta_path = full_atlas_dir / "terrain.json"
        if not (args.reuse_existing and full_atlas_config_path.is_file()
                and full_atlas_meta_path.is_file()
                and (full_atlas_dir / "scene.xml").is_file()):
            export_args = argparse.Namespace(task=args.task,
                level=levels[0], family=families[0], seed=int(args.seed),
                output_dir=full_atlas_dir, config_template=template,
                policy=policy, base_z=0.1, skip_verify=False, full_atlas=True)
            full_atlas_metadata = terrain_export.export(export_args)
        else:
            full_atlas_metadata = json.loads(full_atlas_meta_path.read_text())
        if full_atlas_metadata.get("task", "go2_terrain") != args.task:
            raise ValueError("Cached atlas belongs to a different task")
        full_atlas_config = yaml.safe_load(full_atlas_config_path.read_text())
    records = []
    started = time.time()
    for level in levels:
        for family in families:
            tile_dir = args.output_dir / f"L{level}_{family}_seed{args.seed}"
            metadata_path = tile_dir / "terrain.json"
            config_path = tile_dir / "go2.yaml"
            if not (args.reuse_existing and config_path.is_file() and metadata_path.is_file()):
                if args.full_atlas:
                    tile_dir.mkdir(parents=True, exist_ok=True)
                    spawn_xy = terrain_export.tile_center_in_full_atlas(
                        atlas, level, atlas.family_index(family))
                    cfg = dict(full_atlas_config)
                    cfg["xml_path"] = str((full_atlas_dir / "scene.xml").resolve())
                    cfg["policy_path"] = str(policy)
                    cfg["spawn_xy"] = [float(spawn_xy[0]), float(spawn_xy[1])]
                    cfg["terrain_tile_center"] = list(cfg["spawn_xy"])
                    cfg["terrain_tile_half_size"] = [
                        atlas.tile_length / 2.0, atlas.tile_width / 2.0]
                    config_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
                    metadata = dict(full_atlas_metadata)
                    metadata.update({
                        "mode": "full_atlas",
                        "spawn_tile": {"level": level, "family": family,
                                       "family_index": atlas.family_index(family)},
                        "spawn_xy": cfg["spawn_xy"],
                        "terrain_tile_center": cfg["spawn_xy"],
                        "terrain_tile_half_size": cfg["terrain_tile_half_size"],
                        "full_atlas_scene": str((full_atlas_dir / "scene.xml").resolve()),
                    })
                    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")
                else:
                    export_args = argparse.Namespace(task=args.task,
                        level=level, family=family, seed=int(args.seed),
                        output_dir=tile_dir, config_template=template,
                        policy=policy, base_z=0.1, skip_verify=False)
                    metadata = terrain_export.export(export_args)
            else:
                metadata = json.loads(metadata_path.read_text())
            if metadata.get("task", "go2_terrain") != args.task:
                raise ValueError("Cached terrain belongs to a different task")
            cfg = yaml.safe_load(config_path.read_text())
            cfg["policy_path"] = str(policy)
            sim = Go2Simulation(cfg, resolve(cfg["policy_path"]))
            probe = terrain_eval.TerrainProbe(sim)
            results = []
            for command in commands:
                result = terrain_eval.run_episode(
                    sim, probe, command, float(args.duration), float(args.warmup))
                results.append(result)
                line = (
                    f"[sim2sim] L{level} {family:14s} cmd=({command[0]:.2f},{command[1]:.2f},{command[2]:.2f}) "
                    f"survived={result.get('survived')} vx={result.get('vx_mean', 0.0):.3f} "
                    f"yaw={result.get('yaw_rate_mean', 0.0):.3f} height={result.get('base_height_mean', 0.0):.3f} "
                    f"tilt={result.get('tilt_max', 0.0):.1f} reason={result.get('failure_reason')}"
                )
                print(line, flush=True)
            record = {
                "level": level,
                "family": family,
                "terrain": {
                    "mode": metadata.get("mode"),
                    "min_height": metadata.get("heightfield", {}).get("source_min_height"),
                    "max_height": metadata.get("heightfield", {}).get("source_max_height"),
                    "verification_passed": metadata.get("verification", {}).get("passed"),
                    "config": str(config_path.resolve()),
                    "scene": str(Path(cfg["xml_path"]).resolve()),
                    "full_atlas_scene": metadata.get("full_atlas_scene"),
                },
                "results": results,
            }
            records.append(record)
    aggregate = _aggregate(records)
    report = {
        "task": args.task,
        "policy": str(policy),
        "seed": int(args.seed),
        "full_atlas": bool(args.full_atlas),
        "full_atlas_scene": str((full_atlas_dir / "scene.xml").resolve())
        if full_atlas_dir is not None else None,
        "levels": levels,
        "families": families,
        "commands": [list(c) for c in commands],
        "duration_s": float(args.duration),
        "warmup_s": float(args.warmup),
        "elapsed_s": time.time() - started,
        "aggregate": aggregate,
        "tiles": records,
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"[sim2sim] wrote {report_path}", flush=True)
    overall = aggregate["overall"]
    print(f"[sim2sim] survival {overall.get('survived')}/{overall.get('trials')} "
          f"({overall.get('survival_rate', 0.0) * 100:.1f}%)", flush=True)
    return report


if __name__ == "__main__":
    main()
