"""Step 3 - evaluate on every held-out footprint (test blocks by default).

Predictions are made with full overlap context (same path as the statewide map) and averaged
over footprint_px at each footprint. Writes a per-footprint CSV keyed by fp_id plus metrics overall and by AGBD bin.

    python 03_evaluate.py --config config.yaml
"""
import argparse
import os

import numpy as np
import pandas as pd
import torch

from common import load_config, metrics, work_path
from inference import Predictor

BINS = [0, 50, 100, 150, 200, 300, np.inf]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--run-name")
    ap.add_argument("--split", default="test", choices=["test", "val", "train"])
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    cfg = load_config(args.config)
    run = args.run_name or cfg["train"]["run_name"]
    P = Predictor(cfg, run, args.device)
    T = P.grid.tile

    fp = pd.read_csv(work_path(cfg, "footprints_splits.csv"), dtype={"fp_id": str})
    fp = fp[fp.split == args.split].copy()
    tiles = list(fp.groupby(["tile_i", "tile_j"]).groups.keys())
    by_tile = fp.groupby(["tile_i", "tile_j"]).indices
    fp["agbd_pred"] = np.nan
    pred_col = fp.columns.get_loc("agbd_pred")
    bs = cfg["predict"]["batch_size"]
    for k in range(0, len(tiles), bs):
        chunk = tiles[k:k + bs]
        for (i, j), pm in zip(chunk, P.predict(chunk, pool=True)):
            if pm is None:
                continue
            rows = by_tile[(i, j)]
            r = fp.row.values[rows] - i * T
            c = fp.col.values[rows] - j * T
            fp.iloc[rows, pred_col] = pm[r, c]
        print(f"{min(k + bs, len(tiles))}/{len(tiles)} tiles", flush=True)

    run_dir = work_path(cfg, "runs", run, is_dir=True)
    cols = ["fp_id", "lon", "lat", "x", "y", "agbd", "agbd_pred", "tile_i", "tile_j", "block_id", "fold", "split", "in_chip"]
    fp[cols].rename(columns={"agbd": "agbd_obs"}).to_csv(os.path.join(run_dir, f"eval_{args.split}_footprints.csv"), index=False)

    ok = fp.dropna(subset=["agbd_pred"])
    print(f"\n{len(ok):,} / {len(fp):,} {args.split} footprints have a prediction (others lack S2 data)")
    rows = [dict(subset="all", **metrics(ok.agbd, ok.agbd_pred))]
    rows.append(dict(subset="in_chip_tiles", **metrics(ok[ok.in_chip].agbd, ok[ok.in_chip].agbd_pred)))
    cut = pd.cut(ok.agbd, BINS, right=False)
    for b, g in ok.groupby(cut, observed=True):
        rows.append(dict(subset=f"obs {b}", **metrics(g.agbd, g.agbd_pred)))
        rows[-1]["r2"] = np.nan  
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(run_dir, f"eval_{args.split}_metrics.csv"), index=False)
    with pd.option_context("display.width", 140, "display.float_format", "{:.3f}".format):
        print(res.to_string(index=False))


if __name__ == "__main__":
    main()
