"""Export one terrain-atlas tile (or the full atlas) as a MuJoCo scene + config.

Example:
    ./bin/run python deploy/deploy_mujoco/export_go2_terrain.py \
        --level 2 --family rough --seed 0 \
        --output-dir logs/go2_terrain/exported/L2_rough \
        --policy logs/go2_terrain/.../exported/model_1500/policy_1.pt
"""
import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import sys
import xml.dom.minidom as minidom
import xml.etree.ElementTree as ET

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from legged_gym.terrain_curriculum import TERRAIN_TASKS, TerrainAtlas


def course_patches(atlas, level):
    """Cut short traversals from Gym at native spacing, without compressing the tiles."""
    if not 0 <= level < atlas.num_rows or not np.isclose(atlas.h, .1):
        raise ValueError("course.xml requires a valid Gym level and 10 cm sampling")
    def tile(name):
        return atlas.heights[level, atlas.family_index(name)]

    def crossing(name, start):
        # Follow the centre line up, cross a 20 cm crest, then walk down.
        i = atlas.nx // 2 + round(start / atlas.h)
        def section(suffix):
            z = tile(name + suffix)[i:i+14, atlas.ny // 2]
            return z - z[0]
        up, down = section("_up"), section("_down")
        profile = np.r_[up, up[-1], up[-1] + down]
        return np.repeat(profile[:, None], 15, axis=1)

    def patch(name):
        z = tile(name)
        # Choose a populated window. Keep a tallest obstacle and prefer
        # windows that also put a block on the centre line.
        windows = np.lib.stride_tricks.sliding_window_view(z, (29, 15))
        if name == "stepping_stones":
            # Centre a stone, not a longitudinal gap, on the lane axis.
            # Keep the same approach across levels as the gap gets deeper.
            gaps = z[:12, :12] == z.min()
            origin = (np.all(gaps[5:], axis=1).argmax(), np.all(gaps[:, 4:], axis=0).argmax())
        else:
            if name == "obstacles":
                score = windows.sum(axis=(-1, -2)) + 20 * windows[:, :, 3:-3, 7].sum(axis=-1)
                score[windows[:, :, 1:-1].max(axis=(-1, -2)) < z.max()] = -1
            else:
                score = np.ptp(windows, axis=(-1, -2))
            origin = np.unravel_index(score.argmax(), score.shape)
        z = windows[origin].copy()
        z -= z.min()  # retain drops above the continuous ground plane
        if name in ("rough", "stepping_stones"):
            # Use Gym's pad blend distance to meet the floor on both ends.
            if name == "rough" and level:
                z += atlas.v
            t = np.clip((14 - np.abs(np.arange(29) - 14)) * atlas.h / atlas.pad_blend, 0, 1)
            z *= (t*t*(3 - 2*t))[:, None]
        z[[0, -1]] = 0
        return z

    stair_start = 1.5 if level < atlas.base_rows else 1.3
    return {"slope": crossing("slope", 1.1), "stairs": crossing("stairs", stair_start),
            **{name: patch(name) for name in ("rough", "obstacles", "stepping_stones")}}


def set_course_level(model, atlas, level):
    for name, heights in course_patches(atlas, level).items():
        field = model.hfield(name)
        geom = model.geom(name)
        # At L0 only the floor may produce contacts, even under compression.
        geom.contype[0], geom.conaffinity[0] = 0, int(level > 0)
        z = np.where(heights > 0, heights - geom.pos[2], 0)
        if z.max() > field.size[2]:
            raise ValueError(f"{name} exceeds course.xml height range")
        field.data[:] = z.T / field.size[2]


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=TERRAIN_TASKS, default="go2_terrain")
    parser.add_argument("--level", type=int, default=0)
    parser.add_argument("--family", type=str, default="flat")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--config-template", type=Path,
                        default=ROOT / "deploy/deploy_mujoco/configs/go2.yaml")
    parser.add_argument("--policy", type=Path, default=None,
                        help="Optional policy path written into the exported YAML")
    parser.add_argument("--base-z", type=float, default=0.1,
                        help="Heightfield base depth below the minimum surface")
    parser.add_argument("--full-atlas", action="store_true",
                        help="Export all atlas tiles into one heightfield; "
                             "--level/--family select the tile the robot spawns on")
    parser.add_argument("--skip-verify", action="store_true")
    return parser.parse_args(argv)


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_heightfield(path, heights_xy):
    """Write MuJoCo binary hfield (header + row-major float32).

    MuJoCo's first hfield index runs along y (nrow) and the second along x
    (ncol), so the atlas array (x-major) is transposed before writing."""
    data = np.ascontiguousarray(heights_xy.T, dtype=np.float32)
    nrow, ncol = data.shape
    with open(path, "wb") as f:
        f.write(struct.pack("<ii", int(nrow), int(ncol)))
        f.write(data.astype("<f4").tobytes(order="C"))
    return nrow, ncol


def build_full_atlas_heights(atlas):
    """Combine every tile onto one regular grid.

    Adjacent tiles share a boundary row/column of grid nodes; their heights
    are averaged there (MuJoCo hfields cannot duplicate a grid coordinate to
    represent a vertical seam). Interior nodes remain exactly tile heights."""
    step_x = atlas.nx - 1
    step_y = atlas.ny - 1
    full_nx = atlas.num_rows * step_x + 1
    full_ny = atlas.num_cols * step_y + 1
    accum = np.zeros((full_nx, full_ny), dtype=np.float64)
    counts = np.zeros((full_nx, full_ny), dtype=np.float64)
    for row in range(atlas.num_rows):
        for col in range(atlas.num_cols):
            x0, y0 = row * step_x, col * step_y
            accum[x0:x0 + atlas.nx, y0:y0 + atlas.ny] += atlas.heights[row, col]
            counts[x0:x0 + atlas.nx, y0:y0 + atlas.ny] += 1.0
    return (accum / counts).astype(np.float32)


def full_atlas_extent(atlas):
    return atlas.num_rows * atlas.tile_length, atlas.num_cols * atlas.tile_width


def tile_center_in_full_atlas(atlas, level, family_idx):
    extent_x, extent_y = full_atlas_extent(atlas)
    center = atlas.tile_center(level, family_idx)[:2]
    return np.array([center[0] - extent_x / 2.0, center[1] - extent_y / 2.0],
                    dtype=np.float64)


def build_scene_xml(go2_xml_path, scene_path, hfield_file, elevation_z, base_z,
                    pos_z, extent_x, extent_y, assets_dir):
    tree = ET.parse(str(go2_xml_path))
    mujoco_root = tree.getroot()
    mujoco_root.set("model", "go2_terrain_tile")
    compiler = mujoco_root.find("compiler")
    if compiler is None:
        compiler = ET.SubElement(mujoco_root, "compiler")
    compiler.set("angle", "radian")
    compiler.set("meshdir", str(assets_dir))
    compiler.set("autolimits", "true")

    visual = mujoco_root.find("visual")
    if visual is None:
        visual = ET.Element("visual")
        anchor = mujoco_root.find("option")
        if anchor is None:
            anchor = mujoco_root.find("compiler")
        insert_at = list(mujoco_root).index(anchor) + 1 if anchor is not None else 0
        mujoco_root.insert(insert_at, visual)
    headlight = visual.find("headlight")
    if headlight is None:
        headlight = ET.SubElement(visual, "headlight")
    headlight.attrib.update({
        "diffuse": "0.6 0.6 0.6", "ambient": "0.3 0.3 0.3", "specular": "0 0 0",
    })
    if visual.find("rgba") is None:
        ET.SubElement(visual, "rgba", {"haze": "0.15 0.25 0.35 1"})
    if visual.find("global") is None:
        ET.SubElement(visual, "global", {"azimuth": "-130", "elevation": "-20"})

    asset = mujoco_root.find("asset")
    if asset is None:
        asset = ET.SubElement(mujoco_root, "asset")
    skybox = ET.Element("texture")
    skybox.attrib.update({
        "type": "skybox", "name": "terrain_skybox", "builtin": "gradient",
        "rgb1": "0.3 0.5 0.7", "rgb2": "0 0 0", "width": "512", "height": "3072",
    })
    asset.insert(0, skybox)
    hfield = ET.SubElement(asset, "hfield")
    hfield.set("name", "terrain")
    hfield.set("file", hfield_file)
    hfield.set("size", f"{extent_x / 2.0:.9f} {extent_y / 2.0:.9f} "
                       f"{elevation_z:.9f} {base_z:.9f}")
    texture = ET.SubElement(asset, "texture")
    texture.attrib.update({
        "type": "2d", "name": "terrain_checker", "builtin": "checker",
        "rgb1": "0.38 0.47 0.36", "rgb2": "0.25 0.33 0.24",
        "width": "256", "height": "256",
    })
    material = ET.SubElement(asset, "material")
    material.attrib.update({
        "name": "terrain_material", "texture": "terrain_checker",
        "texrepeat": f"{extent_x:.0f} {extent_y:.0f}", "reflectance": "0.05",
    })
    worldbody = mujoco_root.find("worldbody")
    if worldbody is None:
        raise ValueError("go2.xml has no worldbody")
    light = ET.Element("light")
    light.attrib.update({
        "name": "sun", "pos": "0 0 1.5", "dir": "0 0 -1", "directional": "true",
    })
    worldbody.insert(0, light)
    geom = ET.SubElement(worldbody, "geom")
    geom.attrib.update({
        "name": "terrain", "type": "hfield", "hfield": "terrain",
        "pos": f"0 0 {pos_z:.9f}", "material": "terrain_material", "group": "0",
        "contype": "0", "conaffinity": "1", "condim": "3",
        "friction": "1 0 0", "priority": "1",
    })
    xml_string = ET.tostring(mujoco_root, encoding="unicode")
    pretty = minidom.parseString(xml_string).toprettyxml(indent="  ")
    scene_path.write_text(pretty)


def verify_scene(scene_path, atlas, level, family_idx, heights, min_height,
                 elevation_z, go2_xml_path):
    import mujoco
    model = mujoco.MjModel.from_xml_path(str(scene_path))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    robot_mass = float(model.body_mass.sum())
    geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "terrain")
    if geom_id < 0:
        raise RuntimeError("Exported scene has no terrain geom")
    hfield_id = int(model.geom_dataid[geom_id])
    terrain_group = int(model.geom_group[geom_id])
    if terrain_group >= 3:
        raise RuntimeError(
            f"Terrain geom is in hidden group {terrain_group}; the MuJoCo viewer "
            "only shows groups 0-2 by default")
    hfield_dims = [int(model.hfield_nrow[hfield_id]), int(model.hfield_ncol[hfield_id])]
    expected_dims = [heights.shape[1], heights.shape[0]]  # (ny, nx)
    if hfield_dims != expected_dims:
        raise RuntimeError(f"Heightfield dims {hfield_dims} != expected {expected_dims}")
    center = atlas.tile_center(level, family_idx)
    sample_errors = []
    geomid = np.zeros(1, dtype=np.int32)
    # Only accept rays hitting the terrain group (0); robot visual/collision
    # geoms are in groups 2/3 and would otherwise intercept rays.
    group_mask = np.zeros(6, dtype=np.uint8)
    group_mask[0] = 1
    # Sample exact heightfield nodes spread across the tile (avoiding edges).
    for ix in np.linspace(1, atlas.nx - 2, 7).round().astype(int):
        for iy in np.linspace(1, atlas.ny - 2, 7).round().astype(int):
            local_x = ix * atlas.h - atlas.tile_length / 2.0
            local_y = iy * atlas.h - atlas.tile_width / 2.0
            pnt = np.array([local_x, local_y, 10.0], dtype=np.float64)
            vec = np.array([0.0, 0.0, -1.0], dtype=np.float64)
            dist = mujoco.mj_ray(model, data, pnt, vec, group_mask, 1, -1, geomid)
            if dist < 0:
                raise RuntimeError(f"Ray missed terrain at local ({local_x:.3f}, {local_y:.3f})")
            if int(geomid[0]) != geom_id:
                raise RuntimeError("Ray did not hit the terrain geom")
            measured = 10.0 - float(dist)
            expected = float(atlas.heights[level, family_idx, ix, iy])
            sample_errors.append(abs(measured - expected))
    max_error = float(max(sample_errors))
    if max_error > max(atlas.v * 0.5, 0.002):
        raise RuntimeError(f"Terrain height mismatch: max abs error {max_error:.6f} m")
    if int(model.nlight) < 1:
        raise RuntimeError("Exported scene has no light; the MuJoCo viewer would be black")
    return {
        "passed": True,
        "max_abs_height_error_m": max_error,
        "heightfield_dims": hfield_dims,
        "heightfield_size": [float(x) for x in model.hfield_size[hfield_id]],
        "robot_mass_kg": robot_mass,
        "hfield_min": float(heights.min()),
        "hfield_max": float(heights.max()),
        "source_tile_center": [float(x) for x in center],
        "scene_geom_count": int(model.ngeom),
        "terrain_geom_group": terrain_group,
        "scene_light_count": int(model.nlight),
        "scene_texture_count": int(model.ntex),
    }


def verify_full_atlas_scene(scene_path, atlas, full_heights):
    import mujoco
    model = mujoco.MjModel.from_xml_path(str(scene_path))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    robot_mass = float(model.body_mass.sum())
    geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "terrain")
    if geom_id < 0:
        raise RuntimeError("Exported scene has no terrain geom")
    hfield_id = int(model.geom_dataid[geom_id])
    terrain_group = int(model.geom_group[geom_id])
    if terrain_group >= 3:
        raise RuntimeError(
            f"Terrain geom is in hidden group {terrain_group}; the MuJoCo viewer "
            "only shows groups 0-2 by default")
    hfield_dims = [int(model.hfield_nrow[hfield_id]), int(model.hfield_ncol[hfield_id])]
    expected_dims = [full_heights.shape[1], full_heights.shape[0]]
    if hfield_dims != expected_dims:
        raise RuntimeError(f"Heightfield dims {hfield_dims} != expected {expected_dims}")
    extent_x, extent_y = full_atlas_extent(atlas)
    sample_errors = []
    geomid = np.zeros(1, dtype=np.int32)
    group_mask = np.zeros(6, dtype=np.uint8)
    group_mask[0] = 1
    top = float(full_heights.max()) + 10.0
    # Check interior nodes of every tile (avoid shared seam nodes). Sampling
    # all 64 tiles catches axis swaps, mirrored joints and stale height data.
    sample_index = np.linspace(2, atlas.nx - 3, 3).round().astype(int)
    for row in range(atlas.num_rows):
        for col in range(atlas.num_cols):
            gx0 = row * (atlas.nx - 1)
            gy0 = col * (atlas.ny - 1)
            for ix in sample_index:
                for iy in sample_index:
                    gx, gy = gx0 + int(ix), gy0 + int(iy)
                    world_x = gx * atlas.h - extent_x / 2.0
                    world_y = gy * atlas.h - extent_y / 2.0
                    pnt = np.array([world_x, world_y, top], dtype=np.float64)
                    vec = np.array([0.0, 0.0, -1.0], dtype=np.float64)
                    dist = mujoco.mj_ray(model, data, pnt, vec, group_mask, 1, -1, geomid)
                    if dist < 0:
                        raise RuntimeError(f"Ray missed terrain at ({world_x:.3f}, {world_y:.3f})")
                    if int(geomid[0]) != geom_id:
                        raise RuntimeError("Ray did not hit the terrain geom")
                    measured = top - float(dist)
                    expected = float(full_heights[gx, gy])
                    sample_errors.append(abs(measured - expected))
    max_error = float(max(sample_errors))
    if max_error > max(atlas.v * 0.5, 0.002):
        raise RuntimeError(f"Full-atlas terrain height mismatch: max abs error {max_error:.6f} m")
    if int(model.nlight) < 1:
        raise RuntimeError("Exported scene has no light; the MuJoCo viewer would be black")
    return {
        "passed": True,
        "mode": "full_atlas",
        "max_abs_height_error_m": max_error,
        "heightfield_dims": hfield_dims,
        "heightfield_size": [float(x) for x in model.hfield_size[hfield_id]],
        "robot_mass_kg": robot_mass,
        "hfield_min": float(full_heights.min()),
        "hfield_max": float(full_heights.max()),
        "sampled_tiles": atlas.num_rows * atlas.num_cols,
        "scene_geom_count": int(model.ngeom),
        "terrain_geom_group": terrain_group,
        "scene_light_count": int(model.nlight),
        "scene_texture_count": int(model.ntex),
    }


def export(args):
    task = getattr(args, "task", "go2_terrain")
    atlas = TerrainAtlas(seed=int(args.seed), geometry=TERRAIN_TASKS[task])
    if not 0 <= int(args.level) < atlas.num_rows:
        raise ValueError(f"level must be in [0, {atlas.num_rows - 1}]")
    family_idx = atlas.family_index(args.family)
    family = atlas.families[family_idx]
    full_atlas = bool(getattr(args, "full_atlas", False))
    if full_atlas:
        heights = build_full_atlas_heights(atlas)
        extent_x, extent_y = full_atlas_extent(atlas)
        spawn_xy = tile_center_in_full_atlas(atlas, args.level, family_idx)
        config_spawn_xy = [float(spawn_xy[0]), float(spawn_xy[1])]
    else:
        heights = atlas.heights[args.level, family_idx]
        extent_x, extent_y = atlas.tile_length, atlas.tile_width
        spawn_xy = np.zeros(2, dtype=np.float64)
        config_spawn_xy = [0.0, 0.0]
    hmin = float(heights.min())
    hmax = float(heights.max())
    height_range = hmax - hmin
    if height_range < 1e-6:
        norm = np.zeros_like(heights, dtype=np.float32)
        elevation_z = 0.01
    else:
        norm = ((heights - hmin) / height_range).astype(np.float32)
        elevation_z = float(height_range)
    base_z = max(float(args.base_z), 0.02)
    if args.output_dir:
        output_dir = args.output_dir.resolve()
    elif full_atlas:
        output_dir = (ROOT / "logs" / task / "exported" /
                      f"full_atlas_seed{int(args.seed)}" /
                      f"spawn_L{int(args.level)}_{family}").resolve()
    else:
        output_dir = (ROOT / "logs" / task / "exported" /
                      f"L{int(args.level)}_{family}" / f"seed{int(args.seed)}").resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    hfield_path = output_dir / "heightfield.bin"
    nrow, ncol = write_heightfield(hfield_path, norm)
    np.save(output_dir / "heights.npy", heights.astype(np.float32))
    heightfield_sha = sha256_file(hfield_path)

    go2_xml = ROOT / "resources/robots/go2/mujoco/go2.xml"
    assets_dir = ROOT / "resources/robots/go2/mujoco/assets"
    scene_path = output_dir / "scene.xml"
    # norm is transposed (ny, nx); build_scene writes the same binary file.
    build_scene_xml(go2_xml, scene_path, str(hfield_path.resolve()), elevation_z, base_z,
                    hmin, extent_x, extent_y, assets_dir)

    template = yaml.safe_load(Path(args.config_template).read_text())
    config = copy.deepcopy(template)
    config["xml_path"] = str(scene_path)
    config["terrain"] = True
    config["spawn_xy"] = config_spawn_xy
    config["terrain_tile_center"] = config_spawn_xy
    config["terrain_tile_half_size"] = [atlas.tile_length / 2.0, atlas.tile_width / 2.0]
    if args.policy is not None:
        config["policy_path"] = str(Path(args.policy).resolve())
    config_path = output_dir / "go2.yaml"
    config_path.write_text(yaml.safe_dump(config, sort_keys=False))

    metadata = {
        "task": task,
        "mode": "full_atlas" if full_atlas else "tile",
        "level": int(args.level),
        "family": family,
        "family_index": int(family_idx),
        "seed": int(args.seed),
        "atlas": {
            "num_rows": atlas.num_rows, "num_cols": atlas.num_cols,
            "families": atlas.families, "horizontal_scale": atlas.h,"vertical_scale": atlas.v,
            "tile_length": atlas.tile_length, "tile_width": atlas.tile_width,
            "grid": [atlas.nx, atlas.ny],
            "full_extent": [extent_x, extent_y],
            "full_grid": ([int(heights.shape[0]), int(heights.shape[1])]
                          if full_atlas else [atlas.nx, atlas.ny]),
            "seam_handling": ("shared tile boundary nodes averaged into one heightfield"
                              if full_atlas else "single tile"),
            "tile_center": [float(x) for x in atlas.tile_center(args.level, family_idx)],
        },
        "heightfield": {
            "file": hfield_path.name, "sha256": heightfield_sha,
            "nrow_y": nrow, "ncol_x": ncol, "data_min": 0.0, "data_max": 1.0,
            "source_min_height": hmin, "source_max_height": hmax,
            "elevation_z": elevation_z, "base_z": base_z, "geom_pos_z": hmin,
            "axis_mapping": (
                "world_x = atlas_x - full_extent_x/2, world_y = atlas_y - full_extent_y/2; "
                "robot spawns at the selected tile-center flat pad"
                if full_atlas else
                "world_x = ncol/x-atlas index, world_y = nrow/y-atlas index; "
                "robot spawns at local (0,0) = tile center spawn pad"),
        },
        "scene_xml": scene_path.name,
        "config_yaml": config_path.name,
        "heights_npy": "heights.npy",
        "source_robot_xml": str(go2_xml),
        "source_config_template": str(Path(args.config_template).resolve()),
        "robot_spawn": (
            {"xy": config_spawn_xy, "height": float(config["init_height"])}
            if full_atlas else
            {"local_xy": [0.0, 0.0], "height": float(config["init_height"])}),
        "spawn_xy": config_spawn_xy,
        "terrain_tile_center": config_spawn_xy,
        "terrain_tile_half_size": [atlas.tile_length / 2.0, atlas.tile_width / 2.0],
    }
    if full_atlas:
        metadata["atlas"]["tile_centers_world"] = {
            f"L{row}_{col}": [float(v) for v in tile_center_in_full_atlas(atlas, row, col)]
            for row in range(atlas.num_rows) for col in range(atlas.num_cols)
        }
    if not args.skip_verify:
        try:
            if full_atlas:
                metadata["verification"] = verify_full_atlas_scene(
                    scene_path, atlas, heights)
            else:
                metadata["verification"] = verify_scene(
                    scene_path, atlas, args.level, family_idx, heights, hmin,
                    elevation_z, go2_xml)
        except ImportError as exc:
            metadata["verification"] = {"passed": False, "skipped": f"mujoco unavailable: {exc}"}
    (output_dir / "terrain.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps({
        "output_dir": str(output_dir),
        "mode": metadata["mode"],
        "scene": str(scene_path), "config": str(config_path),
        "heightfield": str(hfield_path),
        "min_height": hmin, "max_height": hmax,
        "verification": metadata.get("verification"),
    }, indent=2))
    return metadata


def main(argv=None):
    args = parse_args(argv)
    export(args)


if __name__ == "__main__":
    main()
