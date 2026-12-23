"""Evaluate a Go2 policy on an exported MuJoCo terrain tile (sim2sim).

Example:
    ./bin/run python deploy/deploy_mujoco/evaluate_go2_terrain.py \
        --config /tmp/terrain_export_slope/go2.yaml \
        --policy logs/go2_flat_v2/Dec15_10-39-42_flat_v2/exported/model_1500/policy_1.pt \
        --duration 4 --output /tmp/eval_slope.json
"""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import sys

import mujoco
import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from deploy_go2 import Go2Simulation, resolve, rotation, rpy

FOOT_NAMES = ("FL", "FR", "RL", "RR")
FOOT_BODIES = tuple(name + "_foot" for name in FOOT_NAMES)
DEFAULT_COMMANDS = ((0.4, 0.0, 0.0), (0.2, 0.0, 0.0), (-0.2, 0.0, 0.0), (0.0, 0.0, 0.8))


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="Exported go2.yaml")
    parser.add_argument("--policy", type=Path, help="Override policy_path in the YAML")
    parser.add_argument("--commands", type=str, default=None,
                        help="Semicolon-separated triples, e.g. '0.4,0,0;0,0,0.8'")
    parser.add_argument("--duration", type=float, default=4.0)
    parser.add_argument("--warmup", type=float, default=0.5)
    parser.add_argument("--output", type=Path, default=None)
    return parser.parse_args(argv)


def parse_commands(text):
    if not text:
        return [list(item) for item in DEFAULT_COMMANDS]
    commands = []
    for chunk in text.split(";"):
        chunk = chunk.strip()
        if not chunk:
            continue
        values = [float(x) for x in chunk.split(",")]
        if len(values) != 3:
            raise ValueError("Each command must have three values: vx,vy,yaw")
        commands.append(values)
    if not commands:
        raise ValueError("No commands given")
    return commands


class TerrainProbe:
    def __init__(self, sim):
        self.sim = sim
        self.model = sim.model
        self.data = sim.data
        self.terrain_geom = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "terrain")
        if self.terrain_geom < 0:
            raise ValueError("Scene has no geom named 'terrain'")
        self.group = int(self.model.geom_group[self.terrain_geom])
        self.mask = np.zeros(6, dtype=np.uint8)
        if not 0 <= self.group < 6:
            raise ValueError(f"Unsupported terrain geom group {self.group}")
        self.mask[self.group] = 1
        robot_geoms = (self.model.geom_bodyid != 0) & (self.model.geom_group == self.group)
        if np.any(robot_geoms):
            raise ValueError("Terrain group collides with robot geoms; cannot raycast terrain safely")
        hfield_id = int(self.model.geom_dataid[self.terrain_geom])
        if hfield_id < 0:
            raise ValueError("Terrain geom is not a heightfield")
        size = self.model.hfield_size[hfield_id]
        self.heightfield_half_x = float(size[0])
        self.heightfield_half_y = float(size[1])
        # A full-atlas hfield covers 64 m x 64 m, while one curriculum episode
        # is confined to its 8 m x 8 m tile. Exports record both values.
        tile_half = sim.cfg.get(
            "terrain_tile_half_size",
            [self.heightfield_half_x, self.heightfield_half_y])
        self.half_x = float(tile_half[0])
        self.half_y = float(tile_half[1])
        center = sim.cfg.get("terrain_tile_center", [0.0, 0.0])
        self.center_x = float(center[0])
        self.center_y = float(center[1])
        self.base_z = float(self.model.geom_pos[self.terrain_geom][2])
        self._geomid = np.zeros(1, dtype=np.int32)
        self.foot_bodies = []
        self.foot_geoms = []
        self.foot_radii = []
        self.geom_to_foot = {}
        for index, name in enumerate(FOOT_BODIES):
            body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name)
            if body_id < 0:
                raise ValueError(f"Missing foot body {name}")
            geoms = np.flatnonzero(self.model.geom_bodyid == body_id)
            if len(geoms) == 0:
                raise ValueError(f"Foot body {name} has no geom")
            geom_id = int(geoms[0])
            self.foot_bodies.append(body_id)
            self.foot_geoms.append(geom_id)
            self.geom_to_foot[geom_id] = index
            radius = float(self.model.geom_size[geom_id][0])
            if radius <= 0:
                radius = 0.022
            self.foot_radii.append(radius)

    def height(self, x, y, top=20.0):
        pnt = np.array([x, y, top], dtype=np.float64)
        vec = np.array([0.0, 0.0, -1.0], dtype=np.float64)
        dist = mujoco.mj_ray(self.model, self.data, pnt, vec, self.mask, 1, -1, self._geomid)
        if dist < 0 or int(self._geomid[0]) != self.terrain_geom:
            return None
        return float(top - dist)

    def contact_mask(self):
        contacts = [False, False, False, False]
        data = self.data
        for i in range(int(data.ncon)):
            contact = data.contact[i]
            if contact.geom1 in self.geom_to_foot:
                contacts[self.geom_to_foot[contact.geom1]] = True
            if contact.geom2 in self.geom_to_foot:
                contacts[self.geom_to_foot[contact.geom2]] = True
        return contacts

    def in_tile(self, x, y, margin=0.0):
        return ((abs(x - self.center_x) <= self.half_x - margin) and
                (abs(y - self.center_y) <= self.half_y - margin))

    def in_atlas(self, x, y, margin=0.2):
        """Whether (x, y) is on the exported heightfield, not just its tile.

        Full-atlas exports place the heightfield at the world origin, so the
        atlas extent is the heightfield's half size. A single-tile export has
        the same extent as the tile itself.
        """
        center_x = float(self.model.geom_pos[self.terrain_geom][0])
        center_y = float(self.model.geom_pos[self.terrain_geom][1])
        return ((abs(x - center_x) <= self.heightfield_half_x - margin) and
                (abs(y - center_y) <= self.heightfield_half_y - margin))


class Accumulator:
    def __init__(self):
        self.samples = 0
        self.sum = defaultdict(float)
        self.sq = defaultdict(float)
        self.min = defaultdict(lambda: float("inf"))
        self.max = defaultdict(lambda: float("-inf"))
        self.clearance_max = [0.0, 0.0, 0.0, 0.0]
        self.clearance_swing_sum = [0.0, 0.0, 0.0, 0.0]
        self.clearance_swing_count = [0, 0, 0, 0]
        self.contact_count = [0, 0, 0, 0]
        self.gait = {"diag_a": 0, "diag_b": 0, "all4": 0, "flight": 0, "other": 0}
        self.slip_samples = []
        self.first_xy = None
        self.last_xy = None
        self.path_length = 0.0
        self.prev_action = None
        self.prev2_action = None
        self.action_rate_sum = 0.0
        self.action_smooth_sum = 0.0
        self.action_samples = 0
        self.prev_val = None

    def add_value(self, name, value):
        if not np.isfinite(value):
            return
        self.sum[name] += float(value)
        if name in ("vx_err", "vy_err", "yaw_rate_err"):
            self.sq[name] += float(value) * float(value)
        self.min[name] = min(self.min[name], float(value))
        self.max[name] = max(self.max[name], float(value))

    def record(self, sim, probe, command):
        data = sim.data
        vel = sim.com_velocity()
        self.add_value("vx", float(vel[0]))
        self.add_value("vy", float(vel[1]))
        # MuJoCo free-joint angular velocity is expressed in the base frame,
        # matching the policy's body-frame yaw-rate observation.
        yaw_rate = float(data.qvel[5])
        self.add_value("yaw_rate", yaw_rate)
        self.add_value("vx_err", float(vel[0] - command[0]))
        self.add_value("vy_err", float(vel[1] - command[1]))
        self.add_value("yaw_rate_err", yaw_rate - float(command[2]))
        norm_xy = math.hypot(float(command[0]), float(command[1]))
        if norm_xy > 1e-6:
            progress_speed = (float(vel[0]) * float(command[0]) +
                              float(vel[1]) * float(command[1])) / norm_xy
        else:
            progress_speed = 0.0
        self.add_value("progress_speed", progress_speed)
        matrix = rotation(data.qpos[3:7])
        roll, pitch, _ = rpy(matrix)
        tilt = math.degrees(math.acos(max(-1.0, min(1.0, float(matrix[2, 2])))))
        self.add_value("tilt", tilt)
        self.add_value("roll", abs(math.degrees(roll)))
        self.add_value("pitch", abs(math.degrees(pitch)))
        x, y = float(data.qpos[0]), float(data.qpos[1])
        if self.first_xy is None:
            self.first_xy = (x, y)
        else:
            px, py = self.last_xy
            self.path_length += math.hypot(x - px, y - py)
        self.last_xy = (x, y)
        ground = probe.height(x, y)
        base_height = float(data.qpos[2] - ground) if ground is not None else None
        self.add_value("terrain_height", ground if ground is not None else float("nan"))
        if base_height is not None:
            self.add_value("base_height", base_height)
        else:
            self.add_value("base_height", float("nan"))
        contacts = probe.contact_mask()
        foot_clearances = []
        for i, geom_id in enumerate(probe.foot_geoms):
            position = data.geom_xpos[geom_id]
            foot_ground = probe.height(float(position[0]), float(position[1]))
            clearance = None if foot_ground is None else float(position[2] - foot_ground - probe.foot_radii[i])
            foot_clearances.append(clearance)
            if contacts[i]:
                self.contact_count[i] += 1
            elif clearance is not None:
                self.clearance_swing_sum[i] += clearance
                self.clearance_swing_count[i] += 1
            if clearance is not None:
                self.clearance_max[i] = max(self.clearance_max[i], clearance)
            if contacts[i]:
                velocity = np.zeros(6)
                mujoco.mj_objectVelocity(sim.model, data, mujoco.mjtObj.mjOBJ_BODY,
                                         probe.foot_bodies[i], velocity, 0)
                slip = math.hypot(float(velocity[3]), float(velocity[4]))
                self.slip_samples.append(slip)
        self.add_value("contact_fraction", sum(float(c) for c in contacts) / 4.0)
        if all(contacts):
            self.gait["all4"] += 1
        elif not any(contacts):
            self.gait["flight"] += 1
        elif contacts[0] and contacts[3] and not contacts[1] and not contacts[2]:
            self.gait["diag_a"] += 1
        elif contacts[1] and contacts[2] and not contacts[0] and not contacts[3]:
            self.gait["diag_b"] += 1
        else:
            self.gait["other"] += 1
        action = sim.action.copy()
        if self.prev_action is not None:
            diff = action - self.prev_action
            self.action_rate_sum += float(np.sum(diff * diff))
            self.action_samples += 1
            if self.prev2_action is not None:
                smooth = action - 2.0 * self.prev_action + self.prev2_action
                self.action_smooth_sum += float(np.sum(smooth * smooth))
        self.prev2_action = self.prev_action
        self.prev_action = action
        self.samples += 1

    def summary(self):
        n = max(1, self.samples)
        result = {}
        for name in ("vx", "vy", "yaw_rate", "vx_err", "vy_err", "yaw_rate_err",
                     "progress_speed", "tilt", "roll", "pitch",
                     "terrain_height", "base_height", "contact_fraction"):
            if name in self.sum:
                result[name + "_mean"] = self.sum[name] / n
                result[name + "_min"] = self.min[name]
                result[name + "_max"] = self.max[name]
        for name in ("vx_err", "vy_err", "yaw_rate_err"):
            result[name + "_rmse"] = math.sqrt(self.sq.get(name, 0.0) / n)
        result["foot_clearance_max_m"] = {name: value for name, value in zip(FOOT_NAMES, self.clearance_max)}
        result["foot_clearance_swing_mean_m"] = {
            name: (self.clearance_swing_sum[i] / self.clearance_swing_count[i])
            if self.clearance_swing_count[i] else None
            for i, name in enumerate(FOOT_NAMES)
        }
        result["foot_contact_fraction"] = {
            name: self.contact_count[i] / n for i, name in enumerate(FOOT_NAMES)
        }
        if self.slip_samples:
            result["slip_speed_mean_mps"] = float(np.mean(self.slip_samples))
            result["slip_speed_p95_mps"] = float(np.percentile(self.slip_samples, 95))
        else:
            result["slip_speed_mean_mps"] = None
            result["slip_speed_p95_mps"] = None
        total_gait = max(1, sum(self.gait.values()))
        result["gait_fractions"] = {key: value / total_gait for key, value in self.gait.items()}
        result["action_rate_rms"] = math.sqrt(self.action_rate_sum / max(1, self.action_samples))
        result["action_smoothness_rms"] = math.sqrt(self.action_smooth_sum / max(1, self.action_samples))
        result["path_length_m"] = self.path_length
        result["xy_start"] = list(self.first_xy) if self.first_xy else None
        result["xy_end"] = list(self.last_xy) if self.last_xy else None
        if self.first_xy and self.last_xy:
            result["net_displacement_m"] = math.hypot(
                self.last_xy[0] - self.first_xy[0],
                self.last_xy[1] - self.first_xy[1])
        else:
            result["net_displacement_m"] = 0.0
        result["samples"] = self.samples
        return result


def run_episode(sim, probe, command, duration, warmup, allow_tile_crossing=False):
    sim.reset()
    command = np.asarray(command, dtype=float)
    warmup_steps = int(round(max(0.0, warmup) / sim.dt))
    try:
        for _ in range(warmup_steps):
            sim.step(command)
    except FloatingPointError as exc:
        return {"command": command.tolist(), "survived": False, "failure_reason": f"warmup: {exc}"}
    acc = Accumulator()
    total_steps = int(round(max(0.0, duration) / sim.dt))
    torque_ratio_sum = 0.0
    torque_ratio_peak = 0.0
    torque_steps = 0
    failure_reason = None
    completed = 0
    for step_index in range(total_steps):
        try:
            sim.step(command)
        except FloatingPointError as exc:
            failure_reason = f"non-finite: {exc}"
            break
        ratio = float(np.max(np.abs(sim.last_torque) / np.maximum(sim.torque_limits, 1e-9)))
        torque_ratio_sum += ratio
        torque_ratio_peak = max(torque_ratio_peak, ratio)
        torque_steps += 1
        completed = step_index + 1
        if sim.control_steps % sim.decimation == 0:
            acc.record(sim, probe, command)
            x, y = float(sim.data.qpos[0]), float(sim.data.qpos[1])
            tilt = acc.max["tilt"]
            inside = (probe.in_atlas(x, y) if allow_tile_crossing
                      else probe.in_tile(x, y))
            if not inside:
                failure_reason = ("left terrain atlas" if allow_tile_crossing
                                  else "left terrain tile")
                break
            ground = probe.height(x, y)
            height = float(sim.data.qpos[2] - ground) if ground is not None else -1.0
            if tilt > 65.0:
                failure_reason = f"tilt {tilt:.1f} deg > 65 deg"
                break
            if height < 0.12:
                failure_reason = f"base height above terrain {height:.3f} m < 0.12 m"
                break
    summary = acc.summary()
    norm_xy = math.hypot(float(command[0]), float(command[1]))
    if (norm_xy > 1e-6 and abs(float(command[2])) < 1e-6 and
            summary.get("xy_start") and summary.get("xy_end")):
        dx = summary["xy_end"][0] - summary["xy_start"][0]
        dy = summary["xy_end"][1] - summary["xy_start"][1]
        summary["net_along_command_m"] = (
            dx * float(command[0]) + dy * float(command[1])) / norm_xy
    else:
        summary["net_along_command_m"] = None
    summary.update({
        "command": command.tolist(),
        "duration_s": completed * sim.dt,
        "requested_duration_s": duration,
        "survived": failure_reason is None,
        "failure_reason": failure_reason,
        "torque_ratio_mean": torque_ratio_sum / max(1, torque_steps),
        "torque_ratio_peak": torque_ratio_peak,
    })
    return summary


def run_command_schedule(sim, probe, schedule, warmup=0.5,
                         allow_tile_crossing=False):
    """Run one episode whose command changes between segments.

    ``schedule`` is a sequence of ``(command, duration_s)`` pairs. The policy is
    warm-started on the first command; every segment is recorded separately as
    well as in one overall summary so command transitions can be inspected.
    """
    if not schedule:
        raise ValueError("Schedule must contain at least one segment")
    commands = [(np.asarray(command, dtype=float), float(duration))
                for command, duration in schedule]
    for _, duration in commands:
        if duration <= 0.0:
            raise ValueError("Every schedule segment must have positive duration")
    sim.reset()
    first_command = commands[0][0]
    warmup_steps = int(round(max(0.0, warmup) / sim.dt))
    try:
        for _ in range(warmup_steps):
            sim.step(first_command)
    except FloatingPointError as exc:
        return {"command": first_command.tolist(), "survived": False,
                "failure_reason": f"warmup: {exc}", "segments": [],
                "requested_duration_s": sum(d for _, d in commands),
                "duration_s": 0.0}

    overall = Accumulator()
    torque_ratio_sum = 0.0
    torque_ratio_peak = 0.0
    torque_steps = 0
    completed_s = 0.0
    failure_reason = None
    segments = []
    for segment_index, (command, duration) in enumerate(commands):
        acc = Accumulator()
        segment_start_s = completed_s
        total_steps = int(round(duration / sim.dt))
        segment_failure = None
        segment_completed = 0
        for step_index in range(total_steps):
            try:
                sim.step(command)
            except FloatingPointError as exc:
                segment_failure = f"non-finite: {exc}"
                break
            ratio = float(np.max(np.abs(sim.last_torque) /
                                 np.maximum(sim.torque_limits, 1e-9)))
            torque_ratio_sum += ratio
            torque_ratio_peak = max(torque_ratio_peak, ratio)
            torque_steps += 1
            segment_completed = step_index + 1
            if sim.control_steps % sim.decimation == 0:
                overall.record(sim, probe, command)
                acc.record(sim, probe, command)
                x, y = float(sim.data.qpos[0]), float(sim.data.qpos[1])
                inside = (probe.in_atlas(x, y) if allow_tile_crossing
                          else probe.in_tile(x, y))
                if not inside:
                    segment_failure = ("left terrain atlas"
                                       if allow_tile_crossing
                                       else "left terrain tile")
                    break
                tilt = acc.max["tilt"]
                if tilt > 65.0:
                    segment_failure = f"tilt {tilt:.1f} deg > 65 deg"
                    break
                ground = probe.height(x, y)
                height = float(sim.data.qpos[2] - ground) if ground is not None else -1.0
                if height < 0.12:
                    segment_failure = (
                        f"base height above terrain {height:.3f} m < 0.12 m")
                    break
        segment_duration = segment_completed * sim.dt
        completed_s += segment_duration
        segment_summary = acc.summary()
        norm_xy = math.hypot(float(command[0]), float(command[1]))
        if norm_xy > 1e-6 and abs(float(command[2])) < 1e-6:
            if (segment_summary.get("xy_start") and
                    segment_summary.get("xy_end")):
                dx = segment_summary["xy_end"][0] - segment_summary["xy_start"][0]
                dy = segment_summary["xy_end"][1] - segment_summary["xy_start"][1]
                segment_summary["net_along_command_m"] = (
                    dx * float(command[0]) + dy * float(command[1])) / norm_xy
            else:
                segment_summary["net_along_command_m"] = 0.0
        else:
            segment_summary["net_along_command_m"] = None
        segment_summary.update({
            "index": segment_index,
            "start_time_s": segment_start_s,
            "command": command.tolist(),
            "requested_duration_s": duration,
            "duration_s": segment_duration,
            "survived": segment_failure is None,
            "failure_reason": segment_failure,
        })
        segments.append(segment_summary)
        if segment_failure is not None:
            failure_reason = f"segment {segment_index}: {segment_failure}"
            break

    summary = overall.summary()
    summary.update({
        "command": commands[0][0].tolist(),
        "schedule": [{"command": command.tolist(), "duration_s": duration}
                     for command, duration in commands],
        "segments": segments,
        "duration_s": completed_s,
        "requested_duration_s": float(sum(d for _, d in commands)),
        "survived": failure_reason is None,
        "failure_reason": failure_reason,
        "torque_ratio_mean": torque_ratio_sum / max(1, torque_steps),
        "torque_ratio_peak": torque_ratio_peak,
    })
    return summary


def main(argv=None):
    args = parse_args(argv)
    cfg = yaml.safe_load(args.config.read_text())
    if args.policy is not None:
        cfg["policy_path"] = str(args.policy.resolve())
    policy_path = resolve(cfg["policy_path"])
    if not policy_path.is_file():
        raise FileNotFoundError(f"Policy not found: {policy_path}")
    if args.duration <= 0 or args.warmup < 0:
        raise ValueError("duration must be > 0 and warmup >= 0")
    torch.set_num_threads(1)
    sim = Go2Simulation(cfg, policy_path)
    probe = TerrainProbe(sim)
    terrain_meta = None
    meta_path = args.config.resolve().parent / "terrain.json"
    if meta_path.is_file():
        terrain_meta = json.loads(meta_path.read_text())
    commands = parse_commands(args.commands)
    results = []
    for command in commands:
        result = run_episode(sim, probe, command, args.duration, args.warmup)
        results.append(result)
        print("[terrain-eval] cmd=({:.2f},{:.2f},{:.2f}) survived={} duration={:.2f}s ".format(
              command[0], command[1], command[2], result.get("survived"), result.get("duration_s", 0.0)),
              "vx={:.3f} vy={:.3f} yaw={:.3f} height={:.3f} tilt={:.1f} diag={:.3f}".format(
                  result.get("vx_mean", 0.0), result.get("vy_mean", 0.0),
                  result.get("yaw_rate_mean", 0.0), result.get("base_height_mean", 0.0),
                  result.get("tilt_mean", 0.0),
                  result.get("gait_fractions", {}).get("diag_a", 0.0) +
                  result.get("gait_fractions", {}).get("diag_b", 0.0)),
              "failure=", result.get("failure_reason"), flush=True)
    report = {
        "config": str(args.config.resolve()),
        "policy": str(policy_path),
        "physics": sim.physical_settings(),
        "tile": {"half_x": probe.half_x, "half_y": probe.half_y,
                 "center": [probe.center_x, probe.center_y],
                 "terrain_geom_group": probe.group, "terrain_geom_id": probe.terrain_geom},
        "terrain_metadata": terrain_meta,
        "results": results,
    }
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        print("[terrain-eval] wrote", args.output, flush=True)
    return report


if __name__ == "__main__":
    main()
