"""Deterministic terrain atlas for the Go2 curriculum task.

The atlas is a grid of 8m x 8m tiles: rows are difficulty levels and columns
are terrain families. Every tile has a flat circular spawn pad at its centre
and a quantised height field that is also used to query local ground height
for reward terms and curriculum logic. The mesh converter uses the exact same
height field so geometry and height queries stay consistent.
"""
import numpy as np


FAMILIES = (
    "flat",
    "rough",
    "slope_up",
    "slope_down",
    "stairs_up",
    "stairs_down",
    "obstacles",
    "stepping_stones",
)


class TerrainGeometry:
    """Shared by Gym and standalone MuJoCo, without importing either engine."""
    horizontal_scale = 0.1
    vertical_scale = 0.005
    terrain_length = 8.0
    terrain_width = 8.0
    num_rows = 8
    num_cols = len(FAMILIES)
    families = list(FAMILIES)
    seed = 0
    flat_pad_radius = 0.85
    pad_blend = 0.25


class Terrain2Geometry(TerrainGeometry):
    """Keep the original eight rows intact and add eight harder rows."""
    num_rows = 16
    base_rows = TerrainGeometry.num_rows
    max_slope_deg = 30.
    max_step_height = .18
    min_step_width = .30
    max_rough_amplitude = .11
    max_obstacle_height = .16
    max_gap_depth = .14


class Terrain3Geometry(Terrain2Geometry):
    """Extend terrain2 with eight stair-focused harder rows.

    Rows 0-15 remain bit-identical to Terrain2Geometry.  The first attempt at
    rows 16-23 simply extrapolated every family past terrain2's targets, which
    produced 44-degree slopes and 0.15 m stair treads alongside 0.26 m risers
    and confounded the high-stair experiment.  The advanced rows now keep all
    non-stair families at their terrain2 hardest settings and hold the stair
    tread at 0.30 m; only the riser continues growing from 0.18 m to 0.26 m.
    """
    num_rows = 24
    curriculum_rows = Terrain2Geometry.num_rows
    hold_advanced_targets = True


TERRAIN_TASKS = {
    "go2_terrain": TerrainGeometry,
    "go2_terrain2": Terrain2Geometry,
    "go2_terrain3": Terrain2Geometry,
    "go2_terrain4": Terrain3Geometry,
}


class TerrainAtlas:
    def __init__(self, cfg=None, seed=None, *, geometry=TerrainGeometry):
        terrain = cfg.terrain if cfg is not None else geometry
        self.geometry = terrain
        self.base_rows = getattr(terrain, "base_rows", terrain.num_rows)
        if seed is None:
            seed = getattr(terrain, "seed", 0)
        self.num_rows = int(terrain.num_rows)
        if self.num_rows < 1:
            raise ValueError("terrain.num_rows must be at least 1")
        self.families = list(getattr(terrain, "families", FAMILIES))
        if len(self.families) != len(set(self.families)):
            raise ValueError("terrain.families must be unique")
        unknown = [name for name in self.families if name not in FAMILIES]
        if unknown:
            raise ValueError(f"Unknown terrain families: {unknown}")
        self.num_cols = len(self.families)
        self.h = float(terrain.horizontal_scale)
        self.v = float(terrain.vertical_scale)
        self.tile_length = float(terrain.terrain_length)
        self.tile_width = float(terrain.terrain_width)
        if self.h <= 0 or self.v <= 0 or self.tile_length <= 0 or self.tile_width <= 0:
            raise ValueError("Terrain scales and tile dimensions must be positive")
        self.nx = int(round(self.tile_length / self.h)) + 1
        self.ny = int(round(self.tile_width / self.h)) + 1
        self.pad_radius = float(getattr(terrain, "flat_pad_radius", 0.85))
        self.pad_blend = float(getattr(terrain, "pad_blend", 0.25))
        if self.pad_radius < 0.3 or self.pad_blend <= 0.0:
            raise ValueError("flat_pad_radius must be >= 0.3 and pad_blend > 0")
        if self.pad_radius + self.pad_blend >= min(self.tile_length, self.tile_width) / 2:
            raise ValueError("Spawn pad must stay inside a terrain tile")
        self.seed = int(seed)
        self.curriculum_rows = int(getattr(terrain, "curriculum_rows", self.num_rows))

        xs = np.linspace(0.0, self.tile_length, self.nx) - self.tile_length / 2
        ys = np.linspace(0.0, self.tile_width, self.ny) - self.tile_width / 2
        self.grid_x, self.grid_y = np.meshgrid(xs, ys, indexing="ij")
        self.radius = np.hypot(self.grid_x, self.grid_y)
        blend = np.clip((self.radius - self.pad_radius) / self.pad_blend, 0.0, 1.0)
        self.pad_mask = blend * blend * (3.0 - 2.0 * blend)

        self.height_fields = np.zeros((self.num_rows, self.num_cols, self.nx, self.ny),
                                      dtype=np.int16)
        self.heights = np.zeros((self.num_rows, self.num_cols, self.nx, self.ny),
                                dtype=np.float32)
        self._build()

    def _build(self):
        for row in range(self.num_rows):
            level = min(1., row / max(1, self.base_rows - 1))
            extra = (max(0, row + 1 - self.base_rows) /
                     max(1, self.curriculum_rows - self.base_rows))
            for col, name in enumerate(self.families):
                if row == 0 or name == "flat":
                    height = np.zeros((self.nx, self.ny), dtype=np.float64)
                else:
                    rng = np.random.default_rng(self.seed + 1009 * row + 97 * col)
                    height = self._generate(name, level, rng, extra) * self.pad_mask
                raw = np.clip(np.round(height / self.v), -30000, 30000).astype(np.int16)
                self.height_fields[row, col] = raw
                self.heights[row, col] = raw.astype(np.float32) * self.v

    def _generate(self, name, level, rng, extra=0.):
        def extend(value, target, extension=None):
            extension = extra if extension is None else extension
            return value + extension * (getattr(self.geometry, target) - value) if extension else value

        # Terrain3 keeps non-stair families at terrain2's maximum difficulty
        # while stairs continue to grow in riser height with a fixed tread.
        hold = bool(getattr(self.geometry, "hold_advanced_targets", False))
        extra_family = min(extra, 1.0) if hold else extra

        x, y, r = self.grid_x, self.grid_y, self.radius
        if name == "rough":
            noise = np.zeros_like(x)
            for _ in range(7):
                theta = rng.uniform(0.0, 2.0 * np.pi)
                freq = rng.uniform(0.7, 2.4)
                phase = rng.uniform(0.0, 2.0 * np.pi)
                weight = rng.uniform(0.4, 1.0)
                kx, ky = freq * np.cos(theta), freq * np.sin(theta)
                noise += weight * np.sin(kx * x + ky * y + phase)
            peak = np.max(np.abs(noise))
            if peak > 0:
                noise = noise / peak
            amplitude = extend(0.012 + 0.058 * level, "max_rough_amplitude",
                               extra_family)
            return amplitude * noise
        if name in ("slope_up", "slope_down"):
            angle = np.radians(extend(4.0 + 12.0 * level, "max_slope_deg",
                                      extra_family))
            sign = 1.0 if name == "slope_up" else -1.0
            return sign * np.maximum(r - self.pad_radius, 0.0) * np.tan(angle)
        if name in ("stairs_up", "stairs_down"):
            r_inf = np.maximum(np.abs(x), np.abs(y))
            step_width = extend(0.45, "min_step_width", extra_family)
            step_height = extend(0.025 + 0.075 * level, "max_step_height")
            start = self.pad_radius + self.pad_blend
            # Stabilise exact cell boundaries on the shorter advanced treads.
            step_index = np.floor(np.maximum(r_inf - start, 0.0) / step_width + (1e-9 if extra else 0.))
            sign = 1.0 if name == "stairs_up" else -1.0
            return sign * step_index * step_height
        if name == "obstacles":
            height = np.zeros_like(x)
            max_radius = min(self.tile_length, self.tile_width) / 2 - 0.4
            base_height = extend(0.03 + 0.07 * level, "max_obstacle_height",
                                 extra_family)
            for _ in range(12):
                radius = rng.uniform(self.pad_radius + 0.35, max_radius)
                angle = rng.uniform(0.0, 2.0 * np.pi)
                cx, cy = radius * np.cos(angle), radius * np.sin(angle)
                sx = rng.uniform(0.22, 0.5) / 2
                sy = rng.uniform(0.22, 0.5) / 2
                box_height = base_height * rng.uniform(0.55, 1.0)
                inside = ((np.abs(x - cx) <= sx) & (np.abs(y - cy) <= sy))
                height = np.where(inside, np.maximum(height, box_height), height)
            return height
        if name == "stepping_stones":
            cell = 0.6
            gap = 0.1
            phase_x = rng.uniform(0.0, cell)
            phase_y = rng.uniform(0.0, cell)
            fx = np.mod(x + phase_x, cell)
            fy = np.mod(y + phase_y, cell)
            in_gap = (fx < gap) | (fy < gap)
            depth = extend(0.025 + 0.065 * level, "max_gap_depth",
                           extra_family)
            return -depth * in_gap.astype(np.float64)
        raise ValueError(f"Unknown terrain family {name}")

    def build_mesh(self):
        from isaacgym.terrain_utils import convert_heightfield_to_trimesh
        vertices = []
        triangles = []
        offset = 0
        for row in range(self.num_rows):
            for col in range(self.num_cols):
                verts, tris = convert_heightfield_to_trimesh(
                    self.height_fields[row, col], self.h, self.v, None)
                verts = verts.astype(np.float32).copy()
                verts[:, 0] += row * self.tile_length
                verts[:, 1] += col * self.tile_width
                tris = tris.astype(np.uint32)
                vertices.append(verts)
                triangles.append(tris + offset)
                offset += len(verts)
        return np.concatenate(vertices, axis=0), np.concatenate(triangles, axis=0)

    def family_index(self, family):
        if isinstance(family, str):
            if family not in self.families:
                raise ValueError(f"Unknown terrain family {family}; choose from {self.families}")
            return self.families.index(family)
        index = int(family)
        if not 0 <= index < self.num_cols:
            raise ValueError(f"Terrain family index out of range: {index}")
        return index

    def tile_center(self, level, family):
        return np.array([level * self.tile_length + self.tile_length / 2,
                         family * self.tile_width + self.tile_width / 2, 0.0],
                        dtype=np.float64)

    def tile_id(self, level, family):
        return int(level) * self.num_cols + int(family)

    def height_at(self, x, y, level, family):
        ix = int(round((x + self.tile_length / 2) / self.h))
        iy = int(round((y + self.tile_width / 2) / self.h))
        ix = int(np.clip(ix, 0, self.nx - 1))
        iy = int(np.clip(iy, 0, self.ny - 1))
        return float(self.heights[level, family, ix, iy])

    def stairs_step_height(self, level, family="stairs_up"):
        """Return the quantised stair riser height at a difficulty level."""
        col = self.family_index(family)
        if family not in ("stairs_up", "stairs_down"):
            raise ValueError(f"Not a stair family: {family}")
        j = self.ny // 2
        start = int(round((self.tile_length / 2 + 1.5) / self.h))
        stop = int(round((self.tile_length / 2 + 3.2) / self.h))
        profile = np.unique(np.round(
            self.heights[int(level), col, start:stop + 1, j].astype(np.float64), 4))
        diffs = np.abs(np.diff(profile))
        diffs = diffs[diffs > 1e-4]
        return float(np.median(diffs)) if len(diffs) else 0.0

    def summary(self):
        rows = []
        for row in range(self.num_rows):
            entry = {"level": row, "families": {}}
            for col, name in enumerate(self.families):
                h = self.heights[row, col]
                entry["families"][name] = {
                    "min": float(h.min()), "max": float(h.max()),
                    "abs_mean": float(np.abs(h).mean()),
                }
            rows.append(entry)
        return {"num_rows": self.num_rows, "num_cols": self.num_cols,
                "families": self.families, "horizontal_scale": self.h,
                "vertical_scale": self.v, "grid": [self.nx, self.ny],
                "tile_size": [self.tile_length, self.tile_width],
                "pad_radius": self.pad_radius, "levels": rows}
