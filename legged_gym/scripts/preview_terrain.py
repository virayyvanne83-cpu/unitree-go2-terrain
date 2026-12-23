"""Render a top-down preview of the deterministic terrain atlas."""
import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from legged_gym.terrain_curriculum import TERRAIN_TASKS, TerrainAtlas


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=TERRAIN_TASKS, default="go2_terrain")
    parser.add_argument("--output")
    parser.add_argument("--summary", default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--terrain-seed", type=int, default=None)
    parser.add_argument("--num-rows", type=int, default=None)
    parser.add_argument("--families", nargs="+", default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    args.output = args.output or os.path.join(ROOT, "logs", args.task, "terrain_preview.png")
    geometry = TERRAIN_TASKS[args.task]()
    if args.num_rows is not None:
        geometry.num_rows = args.num_rows
    if args.families:
        geometry.families = list(args.families)
    seed = args.seed if args.terrain_seed is None else args.terrain_seed
    atlas = TerrainAtlas(geometry=geometry, seed=seed)
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    summary = atlas.summary()
    summary_path = args.summary or os.path.splitext(args.output)[0] + ".json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize
    from matplotlib.cm import ScalarMappable

    all_heights = atlas.heights
    vmax = float(np.abs(all_heights).max())
    vmax = max(vmax, 0.05)
    norm = Normalize(vmin=-vmax, vmax=vmax)
    fig, axes = plt.subplots(atlas.num_rows, atlas.num_cols,
                             figsize=(2.1 * atlas.num_cols, 1.9 * atlas.num_rows),
                             squeeze=False)
    extent = [-atlas.tile_length / 2, atlas.tile_length / 2,
              -atlas.tile_width / 2, atlas.tile_width / 2]
    for row in range(atlas.num_rows):
        level = row / (atlas.num_rows - 1) if atlas.num_rows > 1 else 0.0
        for col, family in enumerate(atlas.families):
            ax = axes[row][col]
            ax.imshow(atlas.heights[row, col].T, origin="lower", cmap="RdYlBu_r",
                      norm=norm, extent=extent)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(f"L{row} d={level:.2f} {family}", fontsize=8)
    fig.suptitle(f"Go2 terrain atlas (seed={seed}, tile={atlas.tile_length:g}m)", fontsize=12)
    fig.tight_layout(rect=[0, 0, 0.92, 0.97])
    sm = ScalarMappable(norm=norm, cmap="RdYlBu_r")
    sm.set_array([])
    fig.colorbar(sm, ax=axes.ravel().tolist(), label="height (m)", fraction=0.025, pad=0.02)
    fig.savefig(args.output, dpi=150)
    plt.close(fig)
    print(f"Saved terrain preview: {args.output}")
    print(f"Saved terrain summary: {summary_path}")


if __name__ == "__main__":
    main()
