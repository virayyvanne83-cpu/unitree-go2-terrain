"""Deterministic checks for the Go2 terrain atlas, curriculum logic and exporter.

Run with the local environment wrapper:
    ./bin/run python verification/check_go2_terrain.py
"""
import argparse
import json
import math
import sys
import tempfile
import time
import types
from pathlib import Path

import isaacgym  # must be imported before torch (Isaac Gym requirement)
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from legged_gym.envs.go2.go2_terrain_config import GO2TerrainCfg
from legged_gym.envs.go2.go2_terrain2_config import GO2Terrain2Cfg
from legged_gym.terrain_curriculum import Terrain2Geometry, TerrainGeometry
from legged_gym.utils.terrain_curriculum import FAMILIES, TerrainAtlas


def check_atlas():
    cfg = GO2TerrainCfg()
    atlas = TerrainAtlas(cfg, seed=0)
    assert list(atlas.families) == list(FAMILIES)
    assert atlas.num_rows == 8 and atlas.num_cols == 8
    assert (atlas.nx, atlas.ny) == (81, 81)
    assert atlas.heights.shape == (8, 8, 81, 81)
    assert atlas.height_fields.dtype == np.int16
    assert np.max(np.abs(atlas.heights - atlas.height_fields.astype(np.float32) * atlas.v)) < 1e-6

    # Level 0 and the flat column are entirely planar.
    flat_col = atlas.families.index("flat")
    assert np.all(atlas.heights[0] == 0.0)
    assert np.all(atlas.heights[:, flat_col] == 0.0)

    # Every spawn pad, including the blended rim, must be exactly flat.
    pad = atlas.radius <= atlas.pad_radius + 1e-9
    assert pad.sum() > 100
    assert np.all(atlas.heights[:, :, pad] == 0.0)

    # Opposite slope and stair families mirror each other except for the pad.
    up = atlas.heights[:, atlas.families.index("slope_up")]
    down = atlas.heights[:, atlas.families.index("slope_down")]
    assert np.allclose(up, -down, atol=0.0)
    assert up[1:].max() > 0.0 and down[1:].min() < 0.0
    stairs_up = atlas.heights[:, atlas.families.index("stairs_up")]
    stairs_down = atlas.heights[:, atlas.families.index("stairs_down")]
    assert np.allclose(stairs_up, -stairs_down, atol=0.0)
    assert stairs_up[-1].max() > stairs_up[1].max() > 0.0

    # Rough, slope and stairs amplitude grows with level after quantization.
    for family in ("rough", "slope_up", "stairs_up"):
        col = atlas.families.index(family)
        peaks = np.abs(atlas.heights[:, col]).reshape(atlas.num_rows, -1).max(axis=1)
        assert np.all(np.diff(peaks[1:]) >= 0.0), (family, peaks)
        assert peaks[-1] > peaks[1] > 0.0
    stones = atlas.heights[:, atlas.families.index("stepping_stones")]
    assert stones[-1].min() < stones[1].min() < 0.0
    obstacles = atlas.heights[:, atlas.families.index("obstacles")]
    assert obstacles[-1].max() > 0.05 and obstacles[-1].max() > obstacles[1].max()

    # Deterministic per seed; height-based families ignore the seed.
    same = TerrainAtlas(cfg, seed=0)
    other = TerrainAtlas(cfg, seed=1)
    assert np.array_equal(atlas.heights, same.heights)
    assert np.array_equal(atlas.height_fields, same.height_fields)
    assert np.array_equal(atlas.heights[:, flat_col], other.heights[:, flat_col])
    for family in ("slope_up", "slope_down", "stairs_up", "stairs_down"):
        col = atlas.families.index(family)
        assert np.array_equal(atlas.heights[:, col], other.heights[:, col])
    for family in ("rough", "obstacles", "stepping_stones"):
        col = atlas.families.index(family)
        assert not np.array_equal(atlas.heights[1:, col], other.heights[1:, col])

    # Query helpers agree with the atlas arrays.
    assert atlas.family_index("rough") == atlas.families.index("rough")
    assert atlas.family_index(2) == 2
    for bad in ("unknown", -1, len(atlas.families)):
        try:
            atlas.family_index(bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"family_index accepted {bad!r}")
    assert atlas.tile_id(2, 3) == 2 * atlas.num_cols + 3
    np.testing.assert_allclose(atlas.tile_center(2, 3),
                               [2 * 8.0 + 4.0, 3 * 8.0 + 4.0, 0.0])
    assert atlas.height_at(0.0, 0.0, 4, atlas.families.index("rough")) == 0.0
    corner = atlas.height_at(-4.0, -4.0, 4, 1)
    assert corner == float(atlas.heights[4, 1, 0, 0])
    summary = atlas.summary()
    assert summary["num_rows"] == 8 and summary["grid"] == [81, 81]
    assert len(summary["levels"]) == 8
    assert abs(summary["levels"][-1]["families"]["slope_up"]["max"]) > 0.0
    return {"shape": list(atlas.heights.shape),
            "rough_peak_by_level": [float(x) for x in
                                    np.abs(atlas.heights[:, 1]).reshape(8, -1).max(axis=1)],
            "slope_up_max_by_level": [float(x) for x in
                                      atlas.heights[:, atlas.families.index("slope_up")].reshape(8, -1).max(axis=1)]}


def check_mesh():
    cfg = GO2TerrainCfg()
    atlas = TerrainAtlas(cfg, seed=0)
    vertices, triangles = atlas.build_mesh()
    expected_vertices = atlas.num_rows * atlas.num_cols * atlas.nx * atlas.ny
    expected_triangles = atlas.num_rows * atlas.num_cols * 2 * (atlas.nx - 1) * (atlas.ny - 1)
    assert vertices.shape == (expected_vertices, 3), vertices.shape
    assert triangles.shape == (expected_triangles, 3), triangles.shape
    assert vertices.dtype == np.float32 and triangles.dtype == np.uint32
    assert np.isfinite(vertices).all()
    assert triangles.min() >= 0 and triangles.max() < len(vertices)
    assert vertices[:, 0].min() == 0.0 and vertices[:, 0].max() == 64.0
    assert vertices[:, 1].min() == 0.0 and vertices[:, 1].max() == 64.0
    assert abs(float(vertices[:, 2].min()) - float(atlas.heights.min())) <= atlas.v
    assert abs(float(vertices[:, 2].max()) - float(atlas.heights.max())) <= atlas.v
    return {"vertices": int(vertices.shape[0]), "triangles": int(triangles.shape[0]),
            "x_range": [0.0, 64.0], "y_range": [0.0, 64.0],
            "z_range": [float(vertices[:, 2].min()), float(vertices[:, 2].max())]}


def check_config_and_rewards():
    from legged_gym.envs.go2.go2_terrain import Go2Terrain
    from legged_gym.utils.helpers import class_to_dict

    cfg = GO2TerrainCfg()
    assert cfg.env.num_observations == 48 and cfg.env.num_actions == 12
    assert cfg.terrain.mesh_type == "trimesh"
    assert cfg.terrain.curriculum is True
    assert cfg.terrain.measure_heights is False
    assert cfg.commands.heading_command is False
    assert cfg.rewards.only_positive_rewards is False
    assert cfg.terrain.curriculum_success_streak >= 1
    assert cfg.terrain.curriculum_min_episode_s > 0.0
    assert cfg.terrain.curriculum_min_active_s > 0.0
    scales = class_to_dict(cfg.rewards.scales)
    active = {key: value for key, value in scales.items() if float(value) != 0.0}
    missing = [key for key in active if not hasattr(Go2Terrain, "_reward_" + key)]
    assert not missing, f"Reward methods missing for active scales: {missing}"
    for key in ("tracking_lin_vel", "tracking_ang_vel", "base_height", "feet_air_time",
                "feet_slip", "feet_clearance", "diagonal_gait", "smoothness",
                "joint_power", "action_rate", "termination"):
        assert key in active, f"Expected active reward {key}"
    return {"active_reward_scales": sorted(active),
            "reward_scale_count": len(active),
            "only_positive_rewards": bool(cfg.rewards.only_positive_rewards),
            "terrain_rows": int(cfg.terrain.num_rows),
            "terrain_families": list(cfg.terrain.families)}


def check_curriculum():
    from legged_gym.envs.go2.go2_terrain import Go2Terrain

    class FakeTerrain(Go2Terrain):
        def __init__(self, cfg, num_envs):
            self.cfg = cfg
            self.dt = cfg.control.decimation * cfg.sim.dt
            self.device = torch.device("cpu")
            self.terrain_atlas = TerrainAtlas(cfg, seed=0)
            self.terrain_levels = torch.zeros(num_envs, dtype=torch.long)
            self.terrain_types = torch.zeros(num_envs, dtype=torch.long)
            self.env_origins = torch.zeros(num_envs, 3)
            self.root_states = torch.zeros(num_envs, 13)
            self._heights_flat = torch.from_numpy(
                self.terrain_atlas.heights.reshape(-1)).float()
            self.episode_length_buf = torch.zeros(num_envs, dtype=torch.long)
            self.episode_track_lin_sum = torch.zeros(num_envs)
            self.episode_track_ang_sum = torch.zeros(num_envs)
            self.episode_active_steps = torch.zeros(num_envs)
            self.episode_success_streak = torch.zeros(num_envs, dtype=torch.long)
            self.time_out_buf = torch.zeros(num_envs, dtype=torch.bool)
            self.reset_buf = torch.zeros(num_envs, dtype=torch.bool)
            self._boundary_buf = torch.zeros(num_envs, dtype=torch.bool)
            self._physical_fail_buf = torch.zeros(num_envs, dtype=torch.bool)
            self._update_env_origins(torch.arange(num_envs))
            self._last_curriculum_metrics = self._empty_metrics()

        def set_episode(self, level=0, lin=0.8, ang=0.7, steps=200, active=100,
                        timeout=True, boundary=False, physical_fail=False):
            self.terrain_levels[:] = level
            self.episode_length_buf[:] = steps
            self.episode_active_steps[:] = active
            self.episode_track_lin_sum[:] = lin * active
            self.episode_track_ang_sum[:] = ang * active
            self.time_out_buf[:] = timeout
            self.reset_buf[:] = timeout or physical_fail or boundary
            self._boundary_buf[:] = boundary
            self._physical_fail_buf[:] = physical_fail
            return torch.arange(self.terrain_levels.numel())

    cfg = GO2TerrainCfg()
    fake = FakeTerrain(cfg, 4)
    ids = torch.arange(4)

    # Three consecutive successful full timeouts promote and reset the streak.
    fake.set_episode()
    for step in range(3):
        fake._update_curriculum(ids)
        if step < 2:
            assert torch.all(fake.terrain_levels == 0)
            assert torch.all(fake.episode_success_streak == step + 1)
        else:
            assert torch.all(fake.terrain_levels == 1)
            assert torch.all(fake.episode_success_streak == 0)
            assert fake._last_curriculum_metrics["terrain_promotion_rate"] == 1.0
            assert fake._last_curriculum_metrics["terrain_success_rate"] == 1.0
    assert torch.allclose(fake.env_origins[:, 0], torch.full((4,), 8.0 + 4.0))

    # A clean boundary traversal is a completed episode: it counts toward the
    # success streak and never demotes.
    fake = FakeTerrain(cfg, 1)
    ids = torch.arange(1)
    fake.set_episode(level=2)
    fake._update_curriculum(ids)
    assert fake.episode_success_streak.item() == 1
    fake.set_episode(level=2, timeout=True, boundary=True)
    fake._update_curriculum(ids)
    assert fake.terrain_levels.item() == 2
    assert fake.episode_success_streak.item() == 2
    assert fake._last_curriculum_metrics["terrain_boundary_rate"] == 1.0
    assert fake._last_curriculum_metrics["terrain_demotion_rate"] == 0.0
    fake.set_episode(level=2, timeout=True, boundary=True)
    fake._update_curriculum(ids)
    assert fake.terrain_levels.item() == 3
    assert fake.episode_success_streak.item() == 0

    # Physical failures demote one level, but not below level 0.
    fake = FakeTerrain(cfg, 2)
    ids = torch.arange(2)
    fake.set_episode(level=0, timeout=False, physical_fail=True)
    fake.terrain_levels[0] = 2
    fake._update_curriculum(ids)
    assert fake.terrain_levels.tolist() == [1, 0]
    assert fake._last_curriculum_metrics["terrain_failure_rate"] == 1.0
    assert fake._last_curriculum_metrics["terrain_demotion_rate"] == 0.5

    # Flat thresholds are stricter than terrain thresholds.
    fake = FakeTerrain(cfg, 1)
    ids = torch.arange(1)
    fake.set_episode(level=0, lin=0.65, ang=0.70)
    fake._update_curriculum(ids)
    assert fake.terrain_levels.item() == 0 and fake.episode_success_streak.item() == 0
    fake.terrain_levels[:] = 2
    fake._update_env_origins(ids)
    fake.set_episode(level=2, lin=0.65, ang=0.70)
    fake._update_curriculum(ids)
    assert fake.episode_success_streak.item() == 1

    # Too-short episodes, insufficient active time and zero-step resets are rejected.
    for kwargs in ({"steps": 100}, {"active": 10}, {"timeout": False}):
        fake = FakeTerrain(cfg, 1)
        ids = torch.arange(1)
        fake.set_episode(**kwargs)
        fake._update_curriculum(ids)
        assert fake.episode_success_streak.item() == 0, kwargs
        assert fake.terrain_levels.item() == 0
    fake = FakeTerrain(cfg, 1)
    ids = torch.arange(1)
    fake.episode_success_streak[:] = 2
    fake.set_episode(level=0, steps=0, timeout=False)
    fake._update_curriculum(ids)
    assert fake.episode_success_streak.item() == 2

    # At the highest level success still records streaks but no level exceeds it.
    fake = FakeTerrain(cfg, 1)
    ids = torch.arange(1)
    fake.episode_success_streak[:] = 2
    fake.set_episode(level=7)
    fake._update_curriculum(ids)
    assert fake.terrain_levels.item() == 7
    assert fake.episode_success_streak.item() == 3

    # Boundary detection uses the tile center and margin.
    fake = FakeTerrain(cfg, 4)
    fake.terrain_levels[:] = 1
    fake.terrain_types[:] = torch.tensor([0, 0, 1, 1])
    fake._update_env_origins(torch.arange(4))
    fake.root_states[:, 0] = fake.env_origins[:, 0]
    fake.root_states[:, 1] = fake.env_origins[:, 1]
    fake.root_states[1, 0] += 3.5
    fake.root_states[2, 1] += 3.5
    fake.root_states[3, 0] += 2.0
    bounds = fake._out_of_bounds().tolist()
    assert bounds == [False, True, True, False], bounds

    # Bilinear local height queries match the atlas arrays.
    atlas = fake.terrain_atlas
    tile = 1 * atlas.num_cols + 1
    x = 1 * atlas.tile_length + atlas.tile_length / 2 + 0.975
    y = 1 * atlas.tile_width + atlas.tile_width / 2 + 0.975
    u = (x - 1 * atlas.tile_length) / atlas.h
    v = (y - 1 * atlas.tile_width) / atlas.h
    i0, j0 = int(math.floor(u)), int(math.floor(v))
    fx, fy = u - i0, v - j0
    h = atlas.heights[1, 1]
    expected = ((h[i0, j0] * (1 - fx) + h[i0 + 1, j0] * fx) * (1 - fy) +
                (h[i0, j0 + 1] * (1 - fx) + h[i0 + 1, j0 + 1] * fx) * fy)
    got = float(fake._ground_height(torch.tensor([[x, y]]), torch.tensor([tile])).item())
    assert abs(got - expected) < 1e-7, (got, expected)
    center = fake._ground_height(torch.tensor([[4.0, 4.0]]), torch.tensor([0]))
    assert abs(float(center.item())) < 1e-7

    metrics = fake._last_curriculum_metrics
    expected_keys = {"terrain_level_mean", "terrain_level_max", "terrain_flat_fraction",
                     "terrain_success_rate", "terrain_failure_rate", "terrain_boundary_rate",
                     "terrain_promotion_rate", "terrain_demotion_rate",
                     "terrain_tracking_lin", "terrain_tracking_ang"}
    assert set(metrics) == expected_keys
    assert all(math.isfinite(float(value)) for value in metrics.values())
    advanced = FakeTerrain(GO2Terrain2Cfg(), 2)
    advanced.terrain_types[:] = advanced.terrain_atlas.family_index("stairs_up")
    advanced.max_excursion = torch.tensor([.8, 2.5])
    ids = advanced.set_episode(level=7)
    for _ in range(2):
        advanced._update_curriculum(ids)
    assert advanced.terrain_levels.tolist() == [7, 8]
    advanced.set_episode(level=15, physical_fail=True, boundary=True)
    advanced._update_curriculum(ids)
    assert advanced.terrain_levels.tolist() == [14, 14]
    # Fixed playback commands must stay aligned when just one actor resets.
    advanced.num_envs = 2
    advanced.commands = torch.zeros(2, 4)
    advanced.fixed_command = torch.tensor([[.4, 0., 0.], [-.4, 0., 0.]])
    advanced._resample_commands(torch.tensor([1]))
    torch.testing.assert_close(advanced.commands[1, :3], advanced.fixed_command[1])
    assert not advanced.commands[0].any()
    return {"promotion_streak": int(cfg.terrain.curriculum_success_streak),
            "flat_thresholds": [float(cfg.terrain.curriculum_flat_lin_threshold),
                                float(cfg.terrain.curriculum_flat_ang_threshold)],
            "terrain_thresholds": [float(cfg.terrain.curriculum_terrain_lin_threshold),
                                   float(cfg.terrain.curriculum_terrain_ang_threshold)],
            "checked_scenarios": "promotion, boundary-success, physical demotion, thresholds, short episodes, max level, bounds, height query"}


def check_exporter():
    import yaml
    from deploy.deploy_mujoco.export_go2_terrain import export

    results = []
    with tempfile.TemporaryDirectory(prefix="go2_terrain_export_") as tmp:
        tmp_path = Path(tmp)
        cases = [(0, "flat"), (1, "rough"), (3, "slope_up"), (2, "stairs_up"),
                 (2, "obstacles"), (2, "stepping_stones")]
        policy = tmp_path / "fake_policy.pt"
        policy.write_bytes(b"exporter only records the path")
        for level, family in cases:
            output = tmp_path / f"L{level}_{family}"
            args = types.SimpleNamespace(
                level=level, family=family, seed=0, output_dir=output,
                config_template=ROOT / "deploy/deploy_mujoco/configs/go2.yaml",
                policy=policy, base_z=0.1, skip_verify=False)
            metadata = export(args)
            verification = metadata["verification"]
            assert verification["passed"] is True, verification
            assert verification["heightfield_dims"] == [81, 81]
            assert abs(verification["robot_mass_kg"] - 15.019) < 0.01
            assert (output / "scene.xml").exists()
            assert (output / "heightfield.bin").exists()
            assert (output / "heights.npy").exists()
            assert (output / "go2.yaml").exists()
            config = yaml.safe_load((output / "go2.yaml").read_text())
            assert Path(config["xml_path"]) == (output / "scene.xml").resolve()
            assert config["terrain"] is True
            assert Path(config["policy_path"]) == policy.resolve()
            saved = np.load(output / "heights.npy")
            atlas = TerrainAtlas(GO2TerrainCfg(), seed=0)
            idx = atlas.family_index(family)
            assert np.array_equal(saved, atlas.heights[level, idx])
            results.append({"level": level, "family": family,
                            "max_abs_height_error_m": verification["max_abs_height_error_m"],
                            "robot_mass_kg": verification["robot_mass_kg"]})
        for level, family in ((8, "flat"), (0, "unknown")):
            args = types.SimpleNamespace(
                level=level, family=family, seed=0,
                output_dir=tmp_path / "invalid",
                config_template=ROOT / "deploy/deploy_mujoco/configs/go2.yaml",
                policy=None, base_z=0.1, skip_verify=True)
            try:
                export(args)
            except ValueError:
                pass
            else:
                raise AssertionError(f"exporter accepted invalid case {(level, family)}")

        # Full-atlas export: one 64 m hfield containing all 8 x 8 tiles, with
        # the robot spawning on the selected tile's flat pad.
        full_output = tmp_path / "full_atlas"
        full_args = types.SimpleNamespace(
            level=4, family="stepping_stones", seed=0, output_dir=full_output,
            config_template=ROOT / "deploy/deploy_mujoco/configs/go2.yaml",
            policy=policy, base_z=0.1, skip_verify=False, full_atlas=True)
        full_meta = export(full_args)
        verification = full_meta["verification"]
        assert verification["passed"] is True, verification
        assert full_meta["mode"] == "full_atlas"
        assert verification["mode"] == "full_atlas"
        assert verification["heightfield_dims"] == [641, 641]
        assert verification["sampled_tiles"] == 64
        assert abs(full_meta["spawn_xy"][0] - 4.0) < 1e-9
        assert abs(full_meta["spawn_xy"][1] - 28.0) < 1e-9
        full_config = yaml.safe_load((full_output / "go2.yaml").read_text())
        assert Path(full_config["xml_path"]) == (full_output / "scene.xml").resolve()
        assert full_config["spawn_xy"] == [4.0, 28.0]
        assert full_config["terrain_tile_center"] == [4.0, 28.0]
        assert full_config["terrain_tile_half_size"] == [4.0, 4.0]
        assert np.load(full_output / "heights.npy").shape == (641, 641)
        results_full = {
            "max_abs_height_error_m": verification["max_abs_height_error_m"],
            "heightfield_dims": verification["heightfield_dims"],
            "sampled_tiles": verification["sampled_tiles"],
            "spawn_xy": full_meta["spawn_xy"],
        }
    return {"exported_cases": results, "full_atlas": results_full}


def check_course(cfg=GO2TerrainCfg, geometry=TerrainGeometry):
    import mujoco
    from deploy.deploy_mujoco.export_go2_terrain import course_patches, set_course_level
    gym = TerrainAtlas(cfg())
    atlas = TerrainAtlas(geometry=geometry)
    np.testing.assert_array_equal(atlas.heights, gym.heights)
    if geometry is Terrain2Geometry:
        np.testing.assert_array_equal(atlas.heights[:8], TerrainAtlas().heights)
        ramp = atlas.heights[-1, atlas.family_index("slope_up"), :, atlas.ny//2]
        assert abs(np.degrees(np.arctan((ramp[74]-ramp[54])/2)) - 30.) < .2
        steps = atlas.heights[-1, atlas.family_index("stairs_up"), atlas.nx//2:, atlas.ny//2]
        assert np.isclose(np.diff(steps).max(), .18)
        assert np.all(np.diff(np.flatnonzero(np.diff(steps))) == 3)
    model = mujoco.MjModel.from_xml_path(str(ROOT / "resources/robots/go2/mujoco/course.xml"))
    data = mujoco.MjData(model)
    group = np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8)
    hit = np.empty(1, dtype=np.int32)
    error = 0.
    samples = 0
    for level in range(atlas.num_rows):
        set_course_level(model, atlas, level)
        mujoco.mj_forward(model, data)
        patches = course_patches(atlas, level)
        for name, z in patches.items():
            geom = model.geom(name)
            assert bool(geom.conaffinity[0]) == bool(level)
            assert (z.max() > 0) == bool(level)
            if name in ("slope", "stairs"):
                # Compare each half with its own Gym direction at native pitch.
                stair_start = 15 if level < atlas.base_rows else 13
                start = gym.nx // 2 + (11 if name == "slope" else stair_start)
                for direction, offset in (("_up", 0), ("_down", 15)):
                    line = gym.heights[level, gym.family_index(name+direction), start:start+14, gym.ny//2]
                    np.testing.assert_allclose(np.diff(z[offset:offset+14, 7]), np.diff(line), atol=1e-6)
            if name == "stepping_stones":
                assert np.isclose(z.max(), -gym.heights[level, gym.family_index(name)].min())
            for i in range(1, z.shape[0]-1):
                for j in (2, 7, 12):
                    # Offset by fractions of a micron to avoid shared triangle edges.
                    point = np.array([geom.pos[0] + (i-14)*atlas.h + 1e-7,
                                      geom.pos[1] + (j-7)*atlas.h + 2e-7, 1.])
                    distance = mujoco.mj_ray(model, data, point, np.array([0., 0., -1.]), group, 1, -1, hit)
                    error = max(error, abs(1. - distance - z[i, j]))
                    samples += 1
    assert error < 1e-5, error
    return {"levels": atlas.num_rows, "rays": samples, "max_height_error_m": error}


def check_terrain3():
    from legged_gym.envs.go2.go2_terrain3 import Go2Terrain3
    from legged_gym.envs.go2.go2_terrain3_config import (
        GO2Terrain3Cfg, GO2Terrain3CfgPPO)
    from legged_gym.utils.helpers import class_to_dict

    cfg = GO2Terrain3Cfg()
    atlas = TerrainAtlas(cfg, seed=0)
    assert atlas.num_rows == 16
    step_heights = [atlas.stairs_step_height(level) for level in range(atlas.num_rows)]
    assert step_heights[0] == 0.0
    assert abs(step_heights[-1] - 0.18) < 1e-6
    assert all(a <= b + 1e-6 for a, b in zip(step_heights, step_heights[1:]))
    for family in ("stairs_up", "stairs_down"):
        for level in (1, 7, 15):
            assert abs(atlas.stairs_step_height(level, family) -
                       step_heights[level]) < 1e-6
    try:
        atlas.stairs_step_height(2, "flat")
        raise AssertionError("stairs_step_height must reject non-stair families")
    except ValueError:
        pass

    assert cfg.terrain.curriculum_directed_progress is True
    assert cfg.terrain.curriculum_min_travel == 2.1
    assert cfg.terrain.curriculum_stairs_min_steps == 2.0
    assert cfg.terrain.curriculum_replay_fraction == 0.10
    assert cfg.terrain.curriculum_stairs_commanded is True
    assert GO2Terrain3CfgPPO.runner.experiment_name == "go2_terrain3"
    scales = class_to_dict(cfg.rewards.scales)
    active = {key: value for key, value in scales.items() if float(value) != 0.0}
    missing = [key for key in active if not hasattr(Go2Terrain3, "_reward_" + key)]
    assert not missing, f"Reward methods missing for active scales: {missing}"
    for key in ("stairs_progress", "feet_clearance", "feet_air_time"):
        assert key in active
    assert cfg.rewards.feet_clearance_target >= 0.15
    assert not hasattr(cfg.rewards, "feet_clearance_step_ratio")
    assert not hasattr(cfg.rewards, "feet_clearance_lookahead")

    class FakeTerrain3(Go2Terrain3):
        def __init__(self, config, terrain_types, levels=None, n=4):
            self.cfg = config
            self.dt = config.control.decimation * config.sim.dt
            self.device = torch.device("cpu")
            self.terrain_atlas = TerrainAtlas(config, seed=0)
            self.terrain_levels = (torch.zeros(n, dtype=torch.long)
                                   if levels is None else torch.tensor(levels, dtype=torch.long))
            self.terrain_types = torch.tensor(terrain_types, dtype=torch.long)
            self.env_origins = torch.zeros(n, 3)
            self.episode_length_buf = torch.zeros(n, dtype=torch.long)
            self.episode_active_steps = torch.zeros(n)
            self.episode_track_lin_sum = torch.zeros(n)
            self.episode_track_ang_sum = torch.zeros(n)
            self._episode_directed_progress = torch.zeros(n)
            self._episode_xy_active_steps = torch.zeros(n)
            self._stairs_max_potential = torch.zeros(n)
            self._episode_stairs_climb = torch.zeros(n)
            self._stairs_progress_delta = torch.zeros(n)
            self.time_out_buf = torch.zeros(n, dtype=torch.bool)
            self._boundary_buf = torch.zeros(n, dtype=torch.bool)
            self._physical_fail_buf = torch.zeros(n, dtype=torch.bool)
            self.episode_success_streak = torch.zeros(n, dtype=torch.long)
            self.max_excursion = torch.zeros(n)
            self._replay_envs = torch.zeros(n, dtype=torch.bool)
            self._stairs_step_table = torch.tensor(
                [atlas.stairs_step_height(level)
                 for level in range(atlas.num_rows)], dtype=torch.float32)
            names = [atlas.families[int(index)] for index in terrain_types]
            self._stairs_up_mask = torch.tensor(
                [name == "stairs_up" for name in names], dtype=torch.bool)
            self._stairs_down_mask = torch.tensor(
                [name == "stairs_down" for name in names], dtype=torch.bool)
            self._stairs_mask = self._stairs_up_mask | self._stairs_down_mask
            self._last_curriculum_metrics = self._empty_metrics()
            self.num_envs = n
            self._heights_flat = torch.from_numpy(
                atlas.heights.reshape(-1)).float()

        def _update_env_origins(self, env_ids):
            pass

        def prepare_episode(self, steps=300, active=200, lin=0.8, ang=0.8,
                            timeout=True, boundary=False, physical_fail=False,
                            xy_active=None):
            n = self.terrain_levels.numel()
            self.episode_length_buf[:] = steps
            self.episode_active_steps[:] = active
            self._episode_xy_active_steps[:] = (active if xy_active is None
                                                else xy_active)
            self.episode_track_lin_sum[:] = lin * active
            self.episode_track_ang_sum[:] = ang * active
            self.time_out_buf[:] = timeout
            self._boundary_buf[:] = boundary
            self._physical_fail_buf[:] = physical_fail
            return torch.arange(n)

    # High levels require directed progress, not just any excursion.
    fake = FakeTerrain3(cfg, [0, 4, 5, 4], levels=[7, 7, 7, 7], n=4)
    ids = fake.prepare_episode()
    fake._episode_directed_progress[:] = torch.tensor([2.2, 2.2, 2.2, 1.0])
    fake._episode_stairs_climb[:] = torch.tensor([0.0, 0.15, 0.20, 0.20])
    fake.episode_success_streak[:] = 1
    fake._update_curriculum(ids)
    assert fake.terrain_levels.tolist() == [8, 7, 8, 7]
    assert fake.episode_success_streak.tolist() == [0, 0, 0, 0]
    metrics = fake._last_curriculum_metrics
    assert abs(metrics["terrain_success_rate"] - 0.5) < 1e-6
    assert abs(metrics["terrain_directed_progress_mean"] - 1.9) < 1e-6
    assert abs(metrics["terrain_stairs_progress_rate"] - (2.0 / 3.0)) < 1e-6
    assert abs(metrics["terrain_replay_fraction"]) < 1e-6

    # Replay environments are redirected to low levels and cannot promote/demote.
    fake = FakeTerrain3(cfg, [0, 0], levels=[7, 7], n=2)
    ids = fake.prepare_episode()
    fake._episode_directed_progress[:] = 2.2
    fake.episode_success_streak[:] = 1
    fake._replay_envs[0] = True
    fake._update_curriculum(ids)
    assert 0 <= fake.terrain_levels[0].item() < 7
    assert fake.terrain_levels[1].item() == 8
    assert fake.episode_success_streak[0].item() == 0
    assert abs(fake._last_curriculum_metrics["terrain_replay_fraction"] - 0.5) < 1e-6

    # Pure-turn episodes have no direction for linear progress or stair climb;
    # they must still be able to succeed and promote at high levels.
    fake = FakeTerrain3(cfg, [5], levels=[7], n=1)
    ids = fake.prepare_episode(active=200, xy_active=0)
    fake._episode_directed_progress[:] = 0.0
    fake._episode_stairs_climb[:] = 0.0
    fake.episode_success_streak[:] = 1
    fake._update_curriculum(ids)
    assert fake.terrain_levels.tolist() == [8], fake.terrain_levels
    assert abs(fake._last_curriculum_metrics["terrain_success_rate"] - 1.0) < 1e-6
    assert abs(fake._last_curriculum_metrics["terrain_stairs_progress_rate"]) < 1e-6
    # A pure-turn episode on non-stairs still needs no travel.
    fake = FakeTerrain3(cfg, [0], levels=[7], n=1)
    ids = fake.prepare_episode(active=200, xy_active=0)
    fake.episode_success_streak[:] = 1
    fake._update_curriculum(ids)
    assert fake.terrain_levels.tolist() == [8]

    # Clearance is a terrain-independent one-sided ramp: same clearance gives
    # the same reward on stairs and flat, and lifting above target saturates.
    fake = FakeTerrain3(cfg, [4, 0], levels=[7, 7], n=2)
    fake.commands = torch.tensor([[0.4, 0.0, 0.0, 0.0], [0.4, 0.0, 0.0, 0.0]])
    fake.feet_indices = torch.tensor([0, 1, 2, 3], dtype=torch.long)
    fake.rigid_body_states = torch.zeros(2, 4, 13)
    foot_ground = fake._foot_ground_height()
    target = float(cfg.rewards.feet_clearance_target)
    fake.rigid_body_states[0, :, 2] = (
        foot_ground[0] + cfg.rewards.foot_radius + 1.5 * target)
    fake.rigid_body_states[1, :, 2] = (
        foot_ground[1] + cfg.rewards.foot_radius + 0.5 * target)
    fake.contact_forces = torch.zeros(2, 4, 3)
    clearance_reward = fake._reward_feet_clearance()
    assert abs(clearance_reward[0].item() - 4.0) < 1e-5
    assert abs(clearance_reward[1].item() - 2.0) < 1e-5
    fake._stairs_progress_delta[:] = torch.tensor([1.25, -0.5])
    assert torch.allclose(fake._reward_stairs_progress(),
                          torch.tensor([1.25, -0.5]))
    return {"rows": atlas.num_rows, "stairs_step_height": step_heights,
            "active_reward_scales": sorted(active),
            "reward_scale_count": len(active),
            "clearance_reward_stairs_flat": [float(clearance_reward[0]),
                                             float(clearance_reward[1])],
            "pure_turn_promotes": True,
            "metrics": sorted(metrics)}


def check_terrain4():
    from legged_gym.envs.go2.go2_terrain4 import Go2Terrain4
    from legged_gym.envs.go2.go2_terrain4_config import (
        GO2Terrain4Cfg, GO2Terrain4CfgPPO)
    from legged_gym.envs.go2.go2_terrain2_config import GO2Terrain2Cfg
    from legged_gym.utils.helpers import class_to_dict

    cfg = GO2Terrain4Cfg()
    base = TerrainAtlas(GO2Terrain2Cfg(), seed=0)
    atlas = TerrainAtlas(cfg, seed=0)
    assert atlas.num_rows == 24 and atlas.curriculum_rows == 16
    assert atlas.heights.shape == (24, 8, atlas.nx, atlas.ny)
    np.testing.assert_allclose(atlas.heights[:16], base.heights, atol=1e-9)
    step_heights = [atlas.stairs_step_height(level)
                    for level in range(atlas.num_rows)]
    assert abs(step_heights[15] - 0.18) < 1e-6
    assert abs(step_heights[-1] - 0.26) < 1e-6
    assert all(a <= b + 1e-6 for a, b in zip(step_heights, step_heights[1:]))
    # Rows 16-23 must not keep extrapolating non-stair families past terrain2's
    # targets; slope_up is deterministic, so it matches row 15 exactly.
    slope_col = atlas.family_index("slope_up")
    slope_tail = atlas.heights[16:, slope_col] - atlas.heights[15, slope_col]
    assert float(np.max(np.abs(slope_tail))) < 1e-6
    # High-stair rows keep the terrain2 minimum 0.30 m tread instead of
    # shrinking it to 0.15 m, while the riser grows to 0.26 m.
    tread_col = atlas.family_index("stairs_up")
    assert abs(atlas.height_at(1.4, 0.0, 23, tread_col) - 0.26) < 0.011
    assert abs(atlas.height_at(1.45, 0.0, 23, tread_col) - 0.26) < 0.011
    assert abs(atlas.height_at(1.7, 0.0, 23, tread_col) - 0.52) < 0.011
    assert cfg.terrain.curriculum_resume_init_level == 12
    assert cfg.terrain.resume_level == 7
    assert GO2Terrain4CfgPPO.runner.experiment_name == "go2_terrain4"
    sampling = cfg.commands.sampling
    named = (float(sampling.pure_turn) + float(sampling.pure_planar) +
             float(sampling.pure_lateral) + float(sampling.pure_backward))
    assert abs(float(sampling.pure_backward) - 0.20) < 1e-9
    assert 0.0 < named < 1.0
    scales = class_to_dict(cfg.rewards.scales)
    active = {key: value for key, value in scales.items() if float(value) != 0.0}
    missing = [key for key in active if not hasattr(Go2Terrain4, "_reward_" + key)]
    assert not missing, f"Reward methods missing for active scales: {missing}"
    assert float(cfg.rewards.scales.feet_stairs_progress) == 0.0
    assert hasattr(Go2Terrain4, "_reward_feet_stairs_progress")
    expected_clearance = 0.28
    assert abs(float(cfg.rewards.feet_clearance_target) - expected_clearance) < 1e-9
    assert expected_clearance > atlas.stairs_step_height(23)
    return {"rows": atlas.num_rows, "curriculum_rows": atlas.curriculum_rows,
            "stairs_step_height": [step_heights[0], step_heights[15],
                                   step_heights[-1]],
            "prefix_rows_equal": 16,
            "commands_named_fraction": named,
            "active_reward_scales": sorted(active)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=ROOT / "verification/go2_terrain_checks.json")
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    report = {"passed": True, "checks": {}, "errors": []}
    functions = [("atlas", check_atlas), ("mesh", check_mesh),
                 ("config_and_rewards", check_config_and_rewards),
                 ("curriculum", check_curriculum), ("exporter", check_exporter),
                 ("course", check_course),
                 ("course2", lambda: check_course(GO2Terrain2Cfg, Terrain2Geometry)),
                 ("terrain3", check_terrain3),
                 ("terrain4", check_terrain4)]
    for name, function in functions:
        started = time.time()
        try:
            detail = function()
            report["checks"][name] = {"passed": True, "detail": detail,
                                      "seconds": round(time.time() - started, 3)}
            print(f"PASS {name} ({report['checks'][name]['seconds']}s)")
        except Exception as exc:
            report["passed"] = False
            report["errors"].append({"check": name, "error": repr(exc)})
            report["checks"][name] = {"passed": False, "error": repr(exc)}
            print(f"FAIL {name}: {exc!r}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Wrote {args.output}")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
