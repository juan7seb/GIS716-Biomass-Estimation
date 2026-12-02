"""Step 0b - choose the spatial-block size from your own data.

Run after 00_prepare.py, then put the recommended values in config.yaml (splits.block_tiles,
splits.buffer_tiles) and re-run 00_prepare.py before making chips.

    python 00b_block_size.py --config config.yaml
"""
import argparse
import math
import os

import numpy as np
import pandas as pd
import torch
from rasterio.windows import Window
from scipy.optimize import curve_fit
from scipy.spatial import cKDTree
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import KFold, cross_val_predict

from common import Grid, assign_tile_splits, load_config, load_json, open_readers, save_json, work_path
from features import make_feature_builder


#  features at footprints
def footprint_features(cfg, grid, meta, rows, cols, batch=512):

    readers = open_readers(cfg, grid)
    fb = make_feature_builder(cfg, meta)
    h, P = meta["halo"], grid.pad
    dem_zero = cfg["sources"]["dem"].get("zero_outside_s2_is_nodata", True)
    out = []
    for k in range(0, len(rows), batch):
        s2s, s1s, dems = [], [], []
        for r, c in zip(rows[k:k + batch], cols[k:k + batch]):
            w_big = Window(int(c) + P - h, int(r) + P - h, 2 * h + 1, 2 * h + 1)
            s2_big = readers["s2"].read(w_big)
            dem = readers["dem"].read(w_big)
            if dem_zero:
                dem[0][np.isnan(s2_big).all(0) & (dem[0] == 0)] = np.nan
            s2s.append(s2_big[:, h:h + 1, h:h + 1])
            s1s.append(readers["s1"].read(Window(int(c) + P, int(r) + P, 1, 1)))
            dems.append(dem)
        x = fb(torch.from_numpy(np.stack(s2s)), torch.from_numpy(np.stack(s1s)), torch.from_numpy(np.stack(dems)))
        out.append(x[:, :, 0, 0].numpy())
        print(f"  features: {min(k + batch, len(rows)):,}/{len(rows):,}", flush=True)
    return np.concatenate(out)


#  variograms
def empirical_variogram(xy_km, z, max_lag_km, short_km=5.0, n_random_pairs=3_000_000, seed=0):

    ok = np.isfinite(z)
    xy_km, z = xy_km[ok], z[ok]
    short_km = min(short_km, max_lag_km / 2)
    edges_s = np.r_[0.0, np.geomspace(0.05, short_km, 13)]
    edges_l = np.linspace(short_km, max_lag_km, 31)
    pairs = cKDTree(xy_km).query_pairs(r=short_km, output_type="ndarray")
    rng = np.random.default_rng(seed)
    i = rng.integers(0, len(z), n_random_pairs); j = rng.integers(0, len(z), n_random_pairs)
    rows = []
    for (a, b), edges in (((pairs[:, 0], pairs[:, 1]), edges_s), ((i, j), edges_l)):
        d = np.hypot(*(xy_km[a] - xy_km[b]).T)
        sq = 0.5 * (z[a] - z[b]) ** 2
        idx = np.digitize(d, edges) - 1
        for k in range(len(edges) - 1):
            m = (idx == k) & (d > 0)
            if m.sum() >= 30:
                rows.append((d[m].mean(), sq[m].mean(), int(m.sum())))
    return pd.DataFrame(rows, columns=["lag_km", "gamma", "n_pairs"])


def exp_model(h, nugget, psill, prange):
    return nugget + psill * (1 - np.exp(-3 * h / prange))  # prange = practical range (95 % of sill)


def fit_range(vg, max_lag_km):
    """Practical range (km) of an exponential model with nugget; inf if no plateau within max lag,
    0 if there is essentially no spatial structure (partial sill < 10 % of the sill)."""
    h, g, n = vg.lag_km.values, vg.gamma.values, vg.n_pairs.values
    p0 = [max(g[:3].mean(), 1e-9), max(g.max() - g[:3].mean(), 1e-9), max_lag_km / 4]
    try:
        p, _ = curve_fit(exp_model, h, g, p0=p0, sigma=1 / np.sqrt(n), maxfev=20000,
                         bounds=([0, 0, 0.01], [np.inf, np.inf, 10 * max_lag_km]))
    except RuntimeError:
        return np.nan, None
    nug, ps, rng_km = p
    if ps < 0.1 * (nug + ps):
        return 0.0, p
    if rng_km > max_lag_km:
        return np.inf, p
    return float(rng_km), p


#NND diagnostics
def nnd(from_xy, to_xy):
    return cKDTree(to_xy).query(from_xy, k=1)[0] / 1000.0  # km


def w_stat(d_cv, d_pred):
    """Area between the two ECDFs (km) - the kNNDM 'W' idea: 0 = CV mimics the mapping situation."""
    grid = np.linspace(0, max(d_cv.max(), d_pred.max()), 4000)
    f = lambda d: np.searchsorted(np.sort(d), grid, side="right") / len(d)
    return float(np.trapezoid(np.abs(f(d_cv) - f(d_pred)), grid))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--n-sample", type=int, default=20000)
    ap.add_argument("--n-pred", type=int, default=5000,)
    ap.add_argument("--candidates", type=int, nargs="+", default=[1, 2, 4, 8, 12, 16, 24, 32])
    ap.add_argument("--max-lag-km", type=float, default=150.0)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    cfg = load_config(args.config)
    grid = Grid.load(work_path(cfg, "grid.json"))
    meta = load_json(work_path(cfg, "meta.json"))
    s = cfg["splits"]
    out_dir = work_path(cfg, "block_size", is_dir=True)
    rng = np.random.default_rng(args.seed)
    tile_km = grid.tile * grid.res / 1000

    fp = pd.read_csv(work_path(cfg, "footprints_splits.csv"), dtype={"fp_id": str})
    ext_km = max(grid.height, grid.width) * grid.res / 1000
    max_lag = min(args.max_lag_km, ext_km / 2)
    print(f"{len(fp):,} filtered footprints | grid extent {ext_km:.0f} km | variogram lags up to {max_lag:.0f} km")

    # 1. features + baseline residuals at a random subsample of footprints
    sub = fp.iloc[rng.permutation(len(fp))[: args.n_sample]].reset_index(drop=True)
    X = footprint_features(cfg, grid, meta, sub.row.values, sub.col.values)
    y = sub.agbd.values.astype(float)
    gbm = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=args.seed)
    oof = cross_val_predict(gbm, X, y, cv=KFold(5, shuffle=True, random_state=args.seed))
    resid = y - oof
    r2_random = 1 - ((y - oof) ** 2).sum() / ((y - y.mean()) ** 2).sum()

    xy_km = sub[["x", "y"]].values / 1000.0
    series = {"AGBD (response)": y, "baseline residuals": resid}
    for c, name in enumerate(meta["channels"]):
        v = X[:, c]
        series[f"predictor: {name}"] = (v - np.nanmean(v)) / (np.nanstd(v) + 1e-9)
    vgs, ranges = [], {}
    for name, z in series.items():
        vg = empirical_variogram(xy_km, z, max_lag, seed=args.seed)
        r, p = fit_range(vg, max_lag)
        ranges[name] = r
        vg["series"] = name
        vgs.append(vg)
    vgs = pd.concat(vgs)
    vgs.to_csv(os.path.join(out_dir, "variograms.csv"), index=False)
    pred_ranges = np.array([v for k, v in ranges.items() if k.startswith("predictor")])
    finite_pred = pred_ranges[np.isfinite(pred_ranges)]
    r_res, r_y = ranges["baseline residuals"], ranges["AGBD (response)"]

    # 2. NND: map prediction locations -> nearest footprint, vs CV test -> train
    fxy = fp[["x", "y"]].values
    cand_r = rng.integers(0, grid.height, args.n_pred * 6)
    cand_c = rng.integers(0, grid.width, args.n_pred * 6)
    readers = open_readers(cfg, grid)
    keep = []
    for r, c in zip(cand_r, cand_c):
        if np.isfinite(readers["s2"].read(Window(int(c) + grid.pad, int(r) + grid.pad, 1, 1))).all():
            keep.append((r, c))
            if len(keep) >= args.n_pred:
                break
    pr = np.array(keep)
    pred_xy = np.c_[grid.x0 + (pr[:, 1] + 0.5) * grid.res, grid.y0 - (pr[:, 0] + 0.5) * grid.res]
    d_pred = nnd(pred_xy, fxy)

    test_n = min(5000, len(fp) // 5)
    perm = rng.permutation(len(fp))
    n_te = len(fp) // 5                                   # random 5-fold: 20 % test, 80 % train
    d_rand = nnd(fxy[perm[:n_te]][:test_n], fxy[perm[n_te:]])
    d_blocks = {}
    rows = [dict(scheme="random CV", block_km=0.0, blocks_total=np.nan, blocks_per_fold=np.nan,
                 pct_test=20.0, pct_buffer=0.0, nnd_median_km=np.median(d_rand), W_km=w_stat(d_rand, d_pred))]
    for B in args.candidates:
        tf, ts, _ = assign_tile_splits(grid, B, s["n_folds"], s["test_fold"], s["val_fold"], s["buffer_tiles"], s["seed"])
        split = ts[fp.tile_i.values, fp.tile_j.values]
        te, tr = split == "test", np.isin(split, ["train", "val"])
        if te.sum() < 10 or tr.sum() < 10:
            continue
        blocks_with_data = len(np.unique((fp.tile_i // B) * 100000 + fp.tile_j // B))
        d = nnd(fxy[te][rng.permutation(te.sum())[:test_n]], fxy[tr])
        d_blocks[B] = d
        rows.append(dict(scheme=f"blocks {B} tiles", block_km=B * tile_km, blocks_total=blocks_with_data,
                         blocks_per_fold=blocks_with_data / s["n_folds"], pct_test=100 * te.mean(),
                         pct_buffer=100 * (split == "buffer").mean(), nnd_median_km=np.median(d), W_km=w_stat(d, d_pred)))
    tab = pd.DataFrame(rows)
    tab.to_csv(os.path.join(out_dir, "candidates.csv"), index=False)

    
    if np.isfinite(r_res) and r_res > 0:
        basis, basis_name = r_res, "residual range (Roberts et al. 2017)"
    elif np.isfinite(r_y) and r_y > 0:
        basis, basis_name = r_y, "AGBD range (residuals show no spatial structure)"
    elif finite_pred.size:
        basis, basis_name = float(np.median(finite_pred)), "median predictor range (blockCV proxy)"
    else:
        basis, basis_name = tile_km, "one tile (no measurable structure)"
    rec_B = max(1, math.ceil(basis / tile_km))
    feasible = tab[(tab.scheme != "random CV") & (tab.blocks_per_fold >= 10)]
    if len(feasible) and rec_B * tile_km > feasible.block_km.max():
        print(f"NOTE: residual range ({basis:.1f} km) exceeds the largest block that still gives >= 10 blocks per fold")
    rec_buffer = s["buffer_tiles"]
    blk = tab[tab.scheme != "random CV"]
    best_w = blk.loc[blk.W_km.idxmin()] if len(blk) else None
    summary = dict(random_cv_r2_baseline=float(r2_random), range_km=ranges, basis=basis_name, recommended_block_tiles=rec_B,
                   recommended_block_km=rec_B * tile_km, recommended_buffer_tiles=rec_buffer,
                   median_nnd_prediction_to_footprint_km=float(np.median(d_pred)))
    save_json({k: (v if not isinstance(v, dict) else {a: (None if not np.isfinite(b) else b) for a, b in v.items()})
               for k, v in summary.items()}, os.path.join(out_dir, "summary.json"))

    # report
    fmt = lambda r: "no plateau (> %.0f km: regional trend)" % max_lag if np.isinf(r) else ("no structure" if r == 0 else f"{r:6.1f} km")
    print("\n=== Spatial autocorrelation (practical range, exponential variogram) ===")
    print(f"  GEDI AGBD (response)            : {fmt(r_y)}")
    print(f"  baseline-model residuals        : {fmt(r_res)}   <- criterion (Roberts et al. 2017)")
    print(f"  predictors, median of {len(pred_ranges):2d}         : "
          f"{np.median(finite_pred):6.1f} km (proxy, blockCV); {np.isinf(pred_ranges).sum()} without plateau")
    print(f"  (quick baseline, random 5-fold CV R2 = {r2_random:.2f} - the optimistic reference)")
    print("\n=== Candidate blocks (fold 0 as test) ===")
    with pd.option_context("display.width", 160, "display.float_format", "{:.2f}".format):
        print(tab.to_string(index=False))
    print(f"\nmedian distance map pixel -> nearest GEDI footprint: {np.median(d_pred):.2f} km "
          f"(W_km = how far a CV scheme's test->train distances are from this; random CV is too close, big blocks too far)")
    if best_w is not None:
        print(f"block size whose test->train distances best match the map (min W, kNNDM idea): {best_w.scheme} "
              f"({best_w.block_km:.1f} km); random CV W = {tab.W_km.iloc[0]:.2f} km")
    print(f"\nRECOMMENDED for model comparison: splits.block_tiles: {rec_B}  ({rec_B * tile_km:.1f} km >= {basis:.1f} km, "
          f"the {basis_name})   splits.buffer_tiles: {rec_buffer}")
    if len(blk) and (blk.block_km >= rec_B * tile_km - 1e-6).any():
        row = blk[blk.block_km >= rec_B * tile_km - 1e-6].iloc[0]
        if row.blocks_per_fold < 10:
            print(f"  note: only {row.blocks_per_fold:.0f} blocks per fold at this size - fold metrics will be noisy; "
                  f"report the mean and spread over all {cfg['splits']['n_folds']} folds")
    plot(vgs, ranges, d_pred, d_rand, d_blocks, tile_km, rec_B, out_dir)
    print(f"\nwrote {out_dir}/variograms.csv, candidates.csv, summary.json, block_size.png")


def plot(vgs, ranges, d_pred, d_rand, d_blocks, tile_km, rec_B, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    for name, color in (("AGBD (response)", "#534AB7"), ("baseline residuals", "#D85A30")):
        v = vgs[vgs.series == name]
        sill = v.gamma.iloc[-5:].mean()
        ax[0].plot(v.lag_km, v.gamma / sill, "o", ms=3, color=color, label=f"{name}")
        r = ranges[name]
        if np.isfinite(r) and r > 0:
            ax[0].axvline(r, color=color, ls="--", lw=1)
            ax[0].text(r, 0.05, f" {r:.1f} km", color=color, fontsize=8)
    ax[0].set_xscale("log"); ax[0].set_xlabel("lag (km)"); ax[0].set_ylabel("semivariance / sill")
    ax[0].set_title("Variograms (dashed = practical range)"); ax[0].legend(fontsize=8)
    ecdf = lambda d: (np.sort(d), np.arange(1, len(d) + 1) / len(d))
    ax[1].plot(*ecdf(d_pred), color="black", lw=2, label="map pixel -> nearest footprint")
    ax[1].plot(*ecdf(d_rand), color="gray", ls=":", label="random CV test -> train")
    cmap = plt.get_cmap("viridis")
    for k, (B, d) in enumerate(sorted(d_blocks.items())):
        ax[1].plot(*ecdf(np.maximum(d, 1e-3)), color=cmap(k / max(1, len(d_blocks) - 1)),
                   lw=2.5 if B == rec_B else 1, label=f"blocks {B * tile_km:.1f} km" + (" (recommended)" if B == rec_B else ""))
    ax[1].set_xscale("log"); ax[1].set_xlabel("nearest-neighbour distance (km)"); ax[1].set_ylabel("ECDF")
    ax[1].set_title("Prediction vs CV distances (NNDM idea)"); ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "block_size.png"), dpi=150)


if __name__ == "__main__":
    main()
