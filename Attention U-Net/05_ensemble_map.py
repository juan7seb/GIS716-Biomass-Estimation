"""Wall-to-wall 10 m AGBD map from the five cross-validation models: ensemble mean and standard deviation.

Each tile is read once and predicted by all five fold models (aunet_f0 .. aunet_f4, each with its own
normalisation statistics).
It runs as a Slurm array (one horizontal strip per task), then a mosaic step:

    python 05_ensemble_map.py --part 0 --nparts 24          # one strip (array task)
    python 05_ensemble_map.py --nparts 24 --mosaic           # after all strips: one VRT

Output (default /share/usdamcst/doli/GEDI_results_41km/ensemble_map/):
  agbd_ens_part###.tif   strips, band 1 = mean AGBD (Mg/ha), band 2 = SD across the five models (Mg/ha)
  agbd_ensemble.vrt      mosaic of the strips (open in QGIS/ArcGIS; convert with gdal_translate if needed)
Nodata = -9999 (no Sentinel-2 data, or outside the forest mask).

--forest-mask: a land-cover raster in any CRS/resolution (e.g. NLCD 2019); pixels whose class is not in
--forest-classes are set to nodata, because the models were trained only on forest footprints.
The NLCD forest classes are 41 deciduous, 42 evergreen, 43 mixed and 90 woody wetlands (the default).
"""
import argparse
import glob
import os
import time
from xml.sax.saxutils import escape

import numpy as np
import rasterio
from rasterio.transform import Affine
from rasterio.windows import Window

NODATA = -9999.0
OUT_DEFAULT = "/share/usdamcst/doli/GEDI_results_41km/ensemble_map"


def write_mosaic(paths, out):
    """Write one VRT that mosaics the strips."""
    with rasterio.open(paths[0]) as s:
        crs, res, nb, desc = s.crs.to_wkt(), s.res[0], s.count, s.descriptions
    srcs = []
    for p in paths:
        with rasterio.open(p) as s:
            srcs.append((p, s.bounds, s.width, s.height))
    minx = min(b.left for _, b, _, _ in srcs); maxy = max(b.top for _, b, _, _ in srcs)
    maxx = max(b.right for _, b, _, _ in srcs); miny = min(b.bottom for _, b, _, _ in srcs)
    W, H = round((maxx - minx) / res), round((maxy - miny) / res)
    xml = [f'<VRTDataset rasterXSize="{W}" rasterYSize="{H}">', f"  <SRS>{escape(crs)}</SRS>",
           f"  <GeoTransform>{minx!r}, {res!r}, 0.0, {maxy!r}, 0.0, {-res!r}</GeoTransform>"]
    for b in range(1, nb + 1):
        xml += [f'  <VRTRasterBand dataType="Float32" band="{b}">', f"    <Description>{escape(desc[b - 1] or '')}</Description>",
                f"    <NoDataValue>{NODATA}</NoDataValue>"]
        for p, bd, w, h in srcs:
            xml += ["    <SimpleSource>", f'      <SourceFilename relativeToVRT="0">{escape(os.path.abspath(p))}</SourceFilename>',
                    f"      <SourceBand>{b}</SourceBand>", f'      <SrcRect xOff="0" yOff="0" xSize="{w}" ySize="{h}"/>',
                    f'      <DstRect xOff="{round((bd.left - minx) / res)}" yOff="{round((maxy - bd.top) / res)}" xSize="{w}" ySize="{h}"/>',
                    "    </SimpleSource>"]
        xml.append("  </VRTRasterBand>")
    xml.append("</VRTDataset>")
    with open(out, "w") as f:
        f.write("\n".join(xml))
    print(f"mosaic of {len(paths)} strips -> {out}")


def predict_from_data(P, data, torch):
    """Predictor.predict() for inputs that were already read (so the five models share one read per tile).
    Returns a list of (T, T) arrays in Mg/ha, NaN where there is no Sentinel-2 data, None for empty tiles."""
    ok = [d is not None for d in data]
    out = [None] * len(data)
    if not any(ok):
        return out
    nq = len(next(d for d in data if d is not None))
    arrs = [torch.from_numpy(np.stack([d[q] for d in data if d is not None])).to(P.dev) for q in range(nq)]
    s2, s1, dem = arrs[:3]
    ctx = arrs[3] if (P.ctx_channels and nq > 3) else None     # climate layers for late-fusion models
    with torch.no_grad():
        x = P.fb(s2, s1, dem)
        valid = torch.isfinite(x[:, :P.n_s2]).all(1, keepdim=True)
        with torch.autocast(P.dev.type, dtype=P.amp_dtype, enabled=P.amp):
            pred = P.model(P.norm(x), ctx=ctx)
        pred = pred.float() * P.scale
        pred = torch.where(valid, pred, torch.full_like(pred, float("nan")))
    m, T = P.margin, P.grid.tile
    pred = pred[:, 0, m:m + T, m:m + T].cpu().numpy()
    it = iter(range(pred.shape[0]))
    for n, flag in enumerate(ok):
        if flag:
            out[n] = pred[next(it)]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--config-pattern", default="config_f{k}.yaml")
    ap.add_argument("--run-pattern", default="aunet_f{k}")
    ap.add_argument("--out-dir", default=OUT_DEFAULT)
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--nparts", type=int, default=24)
    ap.add_argument("--mosaic", action="store_true")
    ap.add_argument("--forest-mask", help="land-cover raster; pixels not in --forest-classes become nodata")
    ap.add_argument("--forest-classes", type=int, nargs="+", default=[41, 42, 43, 90])
    ap.add_argument("--max-tiles", type=int, default=0, help="only this many tiles of the strip (quick test)")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    if args.mosaic:
        parts = [os.path.join(args.out_dir, f"agbd_ens_part{p:03d}.tif") for p in range(args.nparts)]
        missing = [p for p in parts if not os.path.exists(p)]
        if missing:
            raise SystemExit(f"{len(missing)} strip(s) missing, e.g. {missing[0]}; rerun those parts first")
        write_mosaic(parts, os.path.join(args.out_dir, "agbd_ensemble.vrt"))
        return

    import torch
    from common import Grid, load_config
    from inference import Predictor

    dev = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    cfgs = [load_config(args.config_pattern.format(k=k)) for k in args.folds]
    models = [Predictor(c, args.run_pattern.format(k=k), dev) for c, k in zip(cfgs, args.folds)]
    P0 = models[0]
    g: Grid = P0.grid
    for P in models[1:]:
        if (P.grid.x0, P.grid.y0, P.grid.n_rows, P.grid.n_cols, P.margin) != (g.x0, g.y0, g.n_rows, g.n_cols, P0.margin):
            raise SystemExit("the fold configs do not share the same grid/margin; the maps would not line up")
    T = g.tile

    mask_src = None
    if args.forest_mask:
        from rasterio.enums import Resampling
        from rasterio.vrt import WarpedVRT
        src = rasterio.open(args.forest_mask)
        mask_src = WarpedVRT(src, crs=g.crs, transform=Affine(g.res, 0, g.x0, 0, -g.res, g.y0),
                             width=g.width, height=g.height, resampling=Resampling.nearest)
        print(f"forest mask: {args.forest_mask}, forest classes {args.forest_classes}")
    else:
        print("WARNING: no --forest-mask given; non-forest pixels get forest-like predictions")

    edges = np.linspace(0, g.n_rows, args.nparts + 1).round().astype(int)
    r0, r1 = edges[args.part], edges[args.part + 1]
    if r1 <= r0:
        return
    tiles = [(i, j) for i in range(r0, r1) for j in range(g.n_cols)]
    if args.max_tiles:
        tiles = tiles[:args.max_tiles]
    profile = dict(driver="GTiff", width=g.width, height=(r1 - r0) * T, count=2, dtype="float32", crs=g.crs,
                   nodata=NODATA, tiled=True, blockxsize=256, blockysize=256, compress="deflate", predictor=3,
                   BIGTIFF="IF_SAFER", transform=Affine(g.res, 0, g.x0, 0, -g.res, g.y0 - r0 * T * g.res))
    path = os.path.join(args.out_dir, f"agbd_ens_part{args.part:03d}.tif")
    print(f"part {args.part}/{args.nparts}: tile rows {r0}-{r1 - 1}, {len(tiles):,} tiles, {len(models)} models on {dev}",
          flush=True)

    bs, t0, n_data = cfgs[0]["predict"]["batch_size"], time.time(), 0
    blank = np.full((T, T), NODATA, np.float32)
    with rasterio.open(path, "w", **profile) as dst:
        dst.set_band_description(1, "AGBD_mean_Mg_ha")
        dst.set_band_description(2, "AGBD_sd_Mg_ha")
        for k in range(0, len(tiles), bs):
            chunk = tiles[k:k + bs]
            data = [P0.read(i, j) for i, j in chunk]                          # read once
            preds = [predict_from_data(P, data, torch) for P in models]       # five models
            for n, (i, j) in enumerate(chunk):
                win = Window(j * T, (i - r0) * T, T, T)
                if data[n] is None:
                    dst.write(blank, 1, window=win); dst.write(blank, 2, window=win)
                    continue
                n_data += 1
                stack = np.stack([p[n] for p in preds])                       # (K, T, T), NaN = no S2
                mean = stack.mean(0)
                sd = stack.std(0, ddof=1) if len(models) > 1 else np.zeros_like(mean)
                bad = ~np.isfinite(mean)
                if mask_src is not None:
                    lc = mask_src.read(1, window=Window(j * T, i * T, T, T))
                    bad |= ~np.isin(lc, args.forest_classes)
                dst.write(np.where(bad, NODATA, mean).astype(np.float32), 1, window=win)
                dst.write(np.where(bad, NODATA, sd).astype(np.float32), 2, window=win)
            done = min(k + bs, len(tiles))
            if (k // bs) % 50 == 0 or done == len(tiles):
                el = time.time() - t0
                print(f"  {done:,}/{len(tiles):,} tiles ({n_data:,} with data) | {el / 60:.1f} min | "
                      f"~{el / done * (len(tiles) - done) / 60:.1f} min left", flush=True)
    print(f"wrote {path} in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
