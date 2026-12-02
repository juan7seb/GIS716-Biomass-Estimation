"""Step 0 - inspect inputs, build band-selected VRTs, define the common grid, filter GEDI L4A,
assign spatial-block folds, and write tiles.csv + footprints_splits.csv.

    python 00_prepare.py --config config.yaml
"""
import argparse
import os
import operator

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window

from common import (SOURCES, source_keys, SourceReader, assign_tile_splits, band_names, build_vrts, data_path, find_tiles, load_config,
                    make_grid, save_json, terrain_params, work_path)
from features import channel_names

OPS = {"==": operator.eq, "!=": operator.ne, ">=": operator.ge, ">": operator.gt, "<=": operator.le, "<": operator.lt}


def inspect_source(cfg, key, vrt_groups):
    files = find_tiles(cfg, key)
    info = dict(crs=set(), res=set(), dtype=set(), nodata=set(), bands=set())
    for f in files:
        with rasterio.open(f) as s:
            info["crs"].add(s.crs.to_string()); info["res"].add(tuple(round(r, 6) for r in s.res))
            info["dtype"].add(s.dtypes[0]); info["nodata"].add(s.nodata); info["bands"].add(tuple(band_names(s)))
    print(f"\n=== {key}: {len(files)} tiles found with glob '{cfg['sources'][key]['glob']}'")
    folders = sorted({os.path.dirname(f) for f in files})
    print(f"  in {len(folders)} folder(s): " + ", ".join(os.path.relpath(d, cfg['paths']['data_root']) for d in folders[:6])
          + (" ..." if len(folders) > 6 else ""))
    for k, v in info.items():
        print(f"  {k:7s}: {sorted(map(str, v))}")
    # value sample: 32 random 256x256 windows across the selected-band mosaic (includes the boundary)
    samples, rng = [], np.random.default_rng(0)
    for grp in vrt_groups:
        with rasterio.open(grp["vrt"]) as src:
            names = band_names(src)
            w, h = min(256, src.width), min(256, src.height)
            raw, msk = [], []
            for _ in range(32):
                win = Window(int(rng.integers(0, src.width - w + 1)), int(rng.integers(0, src.height - h + 1)), w, h)
                m = src.read(window=win, masked=True)
                raw.append(m.data.astype("float64")); msk.append(np.ma.getmaskarray(m))
        raw = np.concatenate(raw, axis=2); msk = np.concatenate(msk, axis=2)
        sc = float(cfg["sources"][key].get("scale") or 1.0)
        a = np.where(msk, np.nan, raw) * sc
        samples.append(a)
        print(f"  mosaic {grp['vrt']} ({grp['n_tiles']} tiles, nodata={grp['nodata']}, scale={sc}); "
              f"random-window sample (after scale):")
        vr = cfg["sources"][key].get("valid_range")
        for b, n in enumerate(names):
            v = a[b][np.isfinite(a[b])]
            if v.size:
                p2, p50, p98 = np.percentile(v, [2, 50, 98])
                bad = f" outside valid_range {vr}: {((v < vr[0]) | (v > vr[1])).mean():.3%}" if vr else ""
                print(f"    {n:10s} min={v.min():9.2f} p2={p2:9.2f} median={p50:9.2f} p98={p98:9.2f} max={v.max():9.2f} "
                      f"masked={1 - v.size / a[b].size:5.1%}{bad}")
            else:
                print(f"    {n:10s} no valid pixels sampled")
        zero_unmasked = ((raw == 0).all(0) & ~msk.all(0)).mean()
        if key != "dem" and zero_unmasked > 0.001:
            print(f"  WARNING: {zero_unmasked:.1%} of sampled {key} pixels are 0 in every band but NOT masked "
                  f"(black clipped area?). Set sources.{key}.nodata: 0 in config.yaml.")
        if key == "dem":
            print(f"  DEM pixels exactly 0: {(raw[0] == 0).mean():.1%} of sample "
                  f"(treated as outside NC only where Sentinel-2 is also missing)")
    return samples


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    tpi_px, halo = terrain_params(cfg)
    T, depth = cfg["grid"]["tile"], cfg["model"]["depth"]
    assert T % 2 ** depth == 0, "grid.tile must be divisible by 2**model.depth"
    assert (T + 2 * cfg["predict"]["margin"]) % 2 ** depth == 0, "tile + 2*margin must be divisible by 2**depth"
    assert cfg["grid"]["pad"] >= cfg["predict"]["margin"] + halo, \
        f"grid.pad must be >= predict.margin + terrain halo ({cfg['predict']['margin']} + {halo})"

    # 1. band-selected mosaics + inspection
    groups, samples = {}, {}
    for key in source_keys(cfg):
        groups[key] = build_vrts(cfg, key)
        samples[key] = inspect_source(cfg, key, groups[key])

    # 2. Sentinel-1 units
    units = cfg["sources"]["s1"].get("units", "auto")
    if units == "auto":
        v = np.concatenate([s[0][np.isfinite(s[0])] for s in samples["s1"]])
        units = "db" if np.median(v) < 0 else "linear"
    print(f"\nSentinel-1 units: {units}  (ratio feature = VV_dB - VH_dB = 10*log10(VV/VH))")

    # 3. grid
    grid = make_grid(cfg, groups["s2"])
    grid.save(work_path(cfg, "grid.json"))
    print(f"\nGrid: {grid.crs.to_string() or 'custom WKT'} | {grid.res} m | {grid.n_rows} x {grid.n_cols} tiles "
          f"of {T} px ({grid.height} x {grid.width} px) | origin ({grid.x0:.1f}, {grid.y0:.1f})")
    for key in source_keys(cfg):
        r = SourceReader(cfg, key, grid)
        modes = r.modes(); r.close()
        how = "pixel-for-pixel (same CRS, 10 m lattice)" if all(m == "direct" for m in modes) else \
            f"RESAMPLED ({cfg['sources'][key]['resampling']}) - not on the Sentinel-2 pixel lattice"
        print(f"  {key:4s} read {how}")

    # 4. GEDI footprints
    from pyproj import CRS as PCRS, Transformer
    epsg = grid.crs.to_epsg()
    target = PCRS.from_epsg(epsg) if epsg else PCRS.from_wkt(grid.crs_wkt)   # prefer the clean EPSG definition
    to_grid = Transformer.from_crs(target.geodetic_crs, target, always_xy=True)  # map projection only, no datum grids
    tx, ty = to_grid.transform(-78.64, 35.78)
    print(f"\nGEDI points will be projected to {target.to_string()} (datum {target.geodetic_crs.name}); "
          f"check: Raleigh (-78.64, 35.78) -> x {tx:,.0f}, y {ty:,.0f}")
    g = cfg["gedi"]
    gdf = gpd.read_file(data_path(cfg, cfg["paths"]["gedi_gpkg"]), layer=cfg["paths"].get("gedi_layer"))
    print(f"\nGEDI: {len(gdf):,} footprints | CRS {gdf.crs} | columns: {list(gdf.columns)}")
    if g["agbd_col"] not in gdf.columns:
        raise KeyError(f"AGBD column '{g['agbd_col']}' not in gpkg; set gedi.agbd_col in config.yaml")
    for col, op, val in g.get("filters") or []:
        if col in gdf.columns:
            n0 = len(gdf); gdf = gdf[OPS[op](gdf[col], val)]
            print(f"  filter {col} {op} {val}: {n0:,} -> {len(gdf):,}")
        else:
            print(f"  filter {col} {op} {val}: column missing, skipped")
    n0 = len(gdf)
    gdf = gdf[np.isfinite(gdf[g["agbd_col"]].astype(float))]
    if len(gdf) < n0:
        print(f"  WARNING: {n0 - len(gdf):,} footprints have no {g['agbd_col']} value and were skipped")
    if g.get("agbd_range"):
        lo, hi = g["agbd_range"]
        n0 = len(gdf)
        gdf = gdf[gdf[g["agbd_col"]].between(lo, hi)]
        print(f"  {g['agbd_col']} in [{lo}, {hi}]: {n0:,} -> {len(gdf):,}")
    a = gdf[g["agbd_col"]].astype(float)
    print(f"  using '{g['agbd_col']}' as the target: n={len(a):,}, min {a.min():.1f}, median {a.median():.1f}, "
          f"max {a.max():.1f} Mg/ha")
    
    if g.get("lon_col") and g.get("lat_col"):   # locations from attribute columns (degrees)
        lon, lat = gdf[g["lon_col"]].astype(float).values, gdf[g["lat_col"]].astype(float).values
        print(f"  footprint locations from columns '{g['lon_col']}' / '{g['lat_col']}' (degrees)")
    else:                                        # locations from the gpkg geometry
        if gdf.crs is None:
            raise ValueError("gpkg has no CRS; set gedi.lon_col / gedi.lat_col in config.yaml")
        pts = gdf.geometry if (gdf.geom_type == "Point").all() else gdf.geometry.centroid
        if PCRS(gdf.crs).is_geographic:
            lon, lat = pts.x.values, pts.y.values
        else:                                    
            src = PCRS(gdf.crs)
            lon, lat = Transformer.from_crs(src, src.geodetic_crs, always_xy=True).transform(pts.x.values, pts.y.values)
        print(f"  footprint locations from the gpkg geometry ({gdf.crs})")
    x, y = to_grid.transform(lon, lat)
    fp = pd.DataFrame({
        "fp_id": gdf[g["id_col"]].astype(str).values if g["id_col"] in gdf.columns else np.arange(len(gdf)).astype(str),
        "lon": np.asarray(lon), "lat": np.asarray(lat), "x": np.asarray(x), "y": np.asarray(y),
        "agbd": gdf[g["agbd_col"]].values.astype("float32"),
        "agbd_se": gdf[g["se_col"]].values.astype("float32") if g.get("se_col") in gdf.columns else np.nan,
    })
    if not np.isfinite(fp[["x", "y"]].values).all():
        raise SystemExit(f"ERROR: {(~np.isfinite(fp.x)).sum():,} footprints have no valid coordinates (inf/NaN). "
                         "Check the lon/lat columns.")
    fp["row"], fp["col"] = grid.xy_to_pixel(fp.x, fp.y)
    inside = fp.row.between(0, grid.height - 1) & fp.col.between(0, grid.width - 1)
    print(f"  footprint lon {fp.lon.min():.3f} .. {fp.lon.max():.3f}, lat {fp.lat.min():.3f} .. {fp.lat.max():.3f}")
    print(f"  footprint x {fp.x.min():,.0f} .. {fp.x.max():,.0f}, y {fp.y.min():,.0f} .. {fp.y.max():,.0f}   "
          f"(grid x {grid.x0:,.0f} .. {grid.x0 + grid.width * grid.res:,.0f}, "
          f"y {grid.y0 - grid.height * grid.res:,.0f} .. {grid.y0:,.0f})")
    fp = fp[inside].reset_index(drop=True)
    print(f"  inside grid: {len(fp):,}")
    if inside.mean() < 0.5:
        raise SystemExit("ERROR: most GEDI footprints fall outside the Sentinel-2 grid. Compare the footprint and grid "
                         "ranges above. NC should be roughly lon -84.3..-75.5, lat 33.8..36.6; if lon/lat look swapped "
                         "or wrong, set gedi.lon_col / gedi.lat_col in config.yaml.")

    # 5. spatial-block folds (blocks of block_tiles x block_tiles tiles), buffer around test blocks
    s = cfg["splits"]
    B = s["block_tiles"]
    tile_fold, tile_split, nbc = assign_tile_splits(grid, B, s["n_folds"], s["test_fold"], s["val_fold"],
                                                    s["buffer_tiles"], s["seed"])
    print(f"\nSpatial blocks: {B} x {B} tiles = {B * T * grid.res / 1000:.2f} km, buffer {s['buffer_tiles']} tile(s)")

    fp["tile_i"], fp["tile_j"] = fp.row // T, fp.col // T
    fp["block_i"], fp["block_j"] = fp.tile_i // B, fp.tile_j // B
    fp["block_id"] = fp.block_i * nbc + fp.block_j
    fp["fold"] = tile_fold[fp.tile_i, fp.tile_j]
    fp["split"] = tile_split[fp.tile_i, fp.tile_j]

    tiles = fp.groupby(["tile_i", "tile_j"]).size().rename("n_labels").reset_index()
    tiles["fold"] = tile_fold[tiles.tile_i, tiles.tile_j]
    tiles["split"] = tile_split[tiles.tile_i, tiles.tile_j]
    tiles["eligible"] = (tiles.n_labels >= cfg["chips"]["min_labels"]) & (tiles.split != "buffer")
    fp = fp.merge(tiles[["tile_i", "tile_j", "eligible"]].rename(columns={"eligible": "in_chip"}), on=["tile_i", "tile_j"])

    tiles.to_csv(work_path(cfg, "tiles.csv"), index=False)
    fp.to_csv(work_path(cfg, "footprints_splits.csv"), index=False)
    save_json(dict(s1_db=(units == "db"), s2_bands=cfg["sources"]["s2"]["bands"],
                   channels=channel_names(cfg["sources"]["s2"]["bands"], cfg["terrain"]["include_elevation"]),
                   tpi_px=tpi_px, halo=halo, res=grid.res), work_path(cfg, "meta.json"))

    print("\nFootprints by split:\n" + fp.split.value_counts().to_string())
    print("\nTraining chips (eligible tiles) by split:\n" + tiles[tiles.eligible].split.value_counts().to_string())
    print(f"\nWrote {work_path(cfg, 'tiles.csv')} and {work_path(cfg, 'footprints_splits.csv')}")


if __name__ == "__main__":
    main()