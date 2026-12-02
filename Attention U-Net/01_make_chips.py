"""Step 1 - extract 256x256 training chips (S2, S1, DEM, rasterised GEDI labels).

Run in parallel parts 
"""
import argparse
import os
import time

import numpy as np
import pandas as pd

from common import Grid, context_key, load_config, load_json, open_readers, read_context, read_inputs, work_path

F16_MAX = 65504.0


def to_f16(a):
    return np.clip(a, -F16_MAX, F16_MAX).astype(np.float16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--nparts", type=int, default=1)
    args = ap.parse_args()
    cfg = load_config(args.config)
    grid = Grid.load(work_path(cfg, "grid.json"))
    meta = load_json(work_path(cfg, "meta.json"))
    T, halo = grid.tile, meta["halo"]

    tiles = pd.read_csv(work_path(cfg, "tiles.csv"))
    tiles = tiles[tiles.eligible].sort_values(["tile_i", "tile_j"]).iloc[args.part::args.nparts]
    fp = pd.read_csv(work_path(cfg, "footprints_splits.csv"), dtype={"fp_id": str})
    fp = fp[fp.in_chip]
    by_tile = dict(list(fp.groupby(["tile_i", "tile_j"])))
    readers = open_readers(cfg, grid)
    dem_zero = cfg["sources"]["dem"].get("zero_outside_s2_is_nodata", True)
    ckey = context_key(cfg)                       # e.g. "clim": stored per chip for late fusion
    if ckey:
        print(f"context layers from source '{ckey}' are stored in every chip (key 'ctx')")
    out_dir = work_path(cfg, "chips", is_dir=True)

    rows, t0 = [], time.time()
    for n, t in enumerate(tiles.itertuples(index=False)):
        i, j = int(t.tile_i), int(t.tile_j)
        data = read_inputs(readers, grid, i, j, 0, halo, dem_zero)
        if data is None:  # no Sentinel-2 at all (e.g. entirely outside NC)
            continue
        s2, s1, dem = data
        f = by_tile[(i, j)]
        r, c = (f.row.values - i * T).astype(np.int64), (f.col.values - j * T).astype(np.int64)
        # rasterise: mean AGBD where >1 footprint falls in the same 10 m pixel
        s_sum = np.zeros((T, T), np.float64); s_n = np.zeros((T, T), np.int32); se_sum = np.zeros((T, T), np.float64)
        np.add.at(s_sum, (r, c), f.agbd.values); np.add.at(s_n, (r, c), 1)
        np.add.at(se_sum, (r, c), f.agbd_se.values)  # NaN if agbd_se is missing
        label = np.where(s_n > 0, s_sum / np.maximum(s_n, 1), np.nan).astype(np.float32)[None]
        se = np.where(s_n > 0, se_sum / np.maximum(s_n, 1), np.nan).astype(np.float32)[None]
        path = os.path.join(out_dir, f"r{i:04d}_c{j:04d}.npz")
        extra = {"ctx": to_f16(read_context(readers, grid, i, j, 0, ckey))} if ckey else {}
        np.savez_compressed(path, **extra, s2=to_f16(s2), s1=to_f16(s1), dem=dem.astype(np.float32), label=label, se=se,
                            fp_row=r.astype(np.int16), fp_col=c.astype(np.int16), fp_id=np.array(f.fp_id.astype(str).tolist(), dtype="U32"),
                            fp_agbd=f.agbd.values.astype(np.float32))
        rows.append(dict(path=path, tile_i=i, tile_j=j, split=t.split, fold=t.fold, n_labels=int(t.n_labels)))
        if (n + 1) % 100 == 0:
            print(f"part {args.part}: {n + 1}/{len(tiles)} tiles, {time.time() - t0:.0f}s", flush=True)
    pd.DataFrame(rows).to_csv(work_path(cfg, "chips", f"index_part{args.part:03d}.csv"), index=False)
    print(f"part {args.part}: wrote {len(rows)} chips in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
