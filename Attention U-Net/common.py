"""Shared, torch-free utilities: config, band-selected source mosaics, the common grid."""
import glob
import json
import math
import os
from dataclasses import dataclass, asdict
from xml.sax.saxutils import escape

import numpy as np
import yaml
import rasterio
from rasterio.crs import CRS
from rasterio.enums import Resampling
from rasterio.transform import Affine
from rasterio.vrt import WarpedVRT
from rasterio.warp import transform_bounds
from rasterio.windows import Window

SOURCES = ("s2", "s1", "dem")


# --------------------------------------------------------------------------- config
def load_config(path):
    with open(path) as f:
        cfg = yaml.safe_load(f)
    cfg["_config_path"] = os.path.abspath(path)
    ctx = cfg.get("context") or {}
    if ctx.get("source") and ctx.get("layers"):      # the context raster can be described inside `context:`
        cfg.setdefault("sources", {})[ctx["source"]] = ctx["layers"]
    os.makedirs(cfg["paths"]["work_dir"], exist_ok=True)
    return cfg


def data_path(cfg, p):
    return p if os.path.isabs(p) else os.path.join(cfg["paths"]["data_root"], p)


def work_path(cfg, *parts, is_dir=False):
    p = os.path.join(cfg["paths"]["work_dir"], *parts)
    os.makedirs(p if is_dir else os.path.dirname(p), exist_ok=True)
    return p


def terrain_params(cfg):
    """TPI window (odd, in pixels) and the DEM halo needed so features are exact at tile edges."""
    res = float(cfg["grid"]["res"])
    tpi_px = max(3, int(round(cfg["terrain"]["tpi_window_m"] / res)))
    if tpi_px % 2 == 0:
        tpi_px += 1
    halo = tpi_px // 2 + 1  # +1 for the 3x3 slope kernel
    return tpi_px, halo


def metrics(obs, pred):
    """RMSE, MAE, bias (pred - obs), R2 and relative RMSE in Mg/ha."""
    obs, pred = np.asarray(obs, float), np.asarray(pred, float)
    if obs.size == 0:
        return dict(n=0, rmse=np.nan, mae=np.nan, bias=np.nan, r2=np.nan, rel_rmse=np.nan)
    err = pred - obs
    rmse = float(np.sqrt((err ** 2).mean()))
    ss_tot = ((obs - obs.mean()) ** 2).sum()
    return dict(n=int(obs.size), rmse=rmse, mae=float(np.abs(err).mean()), bias=float(err.mean()),
                r2=float(1 - (err ** 2).sum() / ss_tot) if ss_tot > 0 else np.nan,
                rel_rmse=rmse / obs.mean() if obs.mean() > 0 else np.nan)


def load_json(path):
    with open(path) as f:
        return json.load(f)


def save_json(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


# --------------------------------------------------------------------------- band-selected VRTs
_VRT_TYPES = {"uint8": "Byte", "int8": "Int8", "uint16": "UInt16", "int16": "Int16",
              "uint32": "UInt32", "int32": "Int32", "float32": "Float32", "float64": "Float64"}


def find_tiles(cfg, key):
    pattern = data_path(cfg, cfg["sources"][key]["glob"])
    files = sorted(set(glob.glob(pattern, recursive=True)))
    if not files:
        raise FileNotFoundError(f"No GeoTIFFs found for '{key}' with pattern: {pattern}")
    return files


def band_names(src):
    return [d or f"band{i + 1}" for i, d in enumerate(src.descriptions)]


def select_bands(src, wanted, path):
    names = band_names(src)
    if wanted is None:
        return [1], [names[0]]
    if wanted == "all":                       # every band of the file (e.g. an 8-band climate stack)
        return list(range(1, src.count + 1)), names
    missing = [w for w in wanted if w not in names]
    if missing:
        raise ValueError(f"Bands {missing} not found in {path}. Available: {names}")
    return [names.index(w) + 1 for w in wanted], list(wanted)


def _sentinel(dtype):
    if dtype.startswith("float"):
        return -9999.0
    info = np.iinfo(dtype)
    return int(info.min) if info.min < 0 else 0


def build_vrts(cfg, key):
    """Mosaic all tiles of one source into VRT(s) that contain ONLY the selected bands.

    Tiles are grouped by CRS / resolution / dtype; one VRT per group. Every VRT gets a
    nodata value so gaps and the area outside the mosaic are masked when read.
    """
    scfg = cfg["sources"][key]
    groups = {}
    for f in find_tiles(cfg, key):
        with rasterio.open(f) as src:
            idx, names = select_bands(src, scfg.get("bands"), f)
            if scfg.get("band_names"):            # names for bands that carry no description (e.g. ArcGIS exports)
                if len(scfg["band_names"]) != len(idx):
                    raise ValueError(f"{key}: {len(scfg['band_names'])} band_names given but {len(idx)} bands selected")
                names = list(scfg["band_names"])
            k = (src.crs.to_wkt(), round(src.res[0], 9), round(src.res[1], 9), src.dtypes[0], tuple(idx))
            groups.setdefault(k, []).append(dict(path=os.path.abspath(f), bounds=tuple(src.bounds),
                                                 width=src.width, height=src.height, nodata=src.nodata,
                                                 block=src.block_shapes[0], names=names))
    out = []
    for gi, ((wkt, rx, ry, dtype, idx), tiles) in enumerate(sorted(groups.items(), key=lambda kv: kv[0])):
        file_nd = {t["nodata"] for t in tiles}
        if scfg.get("nodata", "auto") == "auto":
            nd = file_nd.pop() if (len(file_nd) == 1 and None not in file_nd) else scfg.get("fallback_nodata")
        else:
            nd = scfg["nodata"]
        band_nd = nd if nd is not None else _sentinel(dtype)
        minx = min(t["bounds"][0] for t in tiles); miny = min(t["bounds"][1] for t in tiles)
        maxx = max(t["bounds"][2] for t in tiles); maxy = max(t["bounds"][3] for t in tiles)
        W, H = int(round((maxx - minx) / rx)), int(round((maxy - miny) / ry))
        vtype = _VRT_TYPES[dtype]
        xml = [f'<VRTDataset rasterXSize="{W}" rasterYSize="{H}">',
               f"  <SRS>{escape(wkt)}</SRS>",
               f"  <GeoTransform>{minx!r}, {rx!r}, 0.0, {maxy!r}, 0.0, {-ry!r}</GeoTransform>"]
        for b, (si, name) in enumerate(zip(idx, tiles[0]["names"]), start=1):
            xml.append(f'  <VRTRasterBand dataType="{vtype}" band="{b}">')
            xml.append(f"    <Description>{escape(name)}</Description>")
            xml.append(f"    <NoDataValue>{band_nd}</NoDataValue>")
            for t in tiles:
                xo, yo = (t["bounds"][0] - minx) / rx, (maxy - t["bounds"][3]) / ry
                if abs(xo - round(xo)) > 0.01 or abs(yo - round(yo)) > 0.01:
                    raise ValueError(f"{t['path']} is not pixel-aligned with the other {key} tiles")
                xml += ["    <ComplexSource>",
                        f'      <SourceFilename relativeToVRT="0">{escape(t["path"])}</SourceFilename>',
                        f"      <SourceBand>{si}</SourceBand>",
                        f'      <SourceProperties RasterXSize="{t["width"]}" RasterYSize="{t["height"]}" '
                        f'DataType="{vtype}" BlockXSize="{t["block"][1]}" BlockYSize="{t["block"][0]}"/>',
                        f'      <SrcRect xOff="0" yOff="0" xSize="{t["width"]}" ySize="{t["height"]}"/>',
                        f'      <DstRect xOff="{round(xo)}" yOff="{round(yo)}" xSize="{t["width"]}" ySize="{t["height"]}"/>',
                        f"      <NODATA>{band_nd}</NODATA>",
                        "    </ComplexSource>"]
            xml.append("  </VRTRasterBand>")
        xml.append("</VRTDataset>")
        path = work_path(cfg, "vrt", f"{key}_g{gi}.vrt")
        with open(path, "w") as f:
            f.write("\n".join(xml))
        out.append(dict(vrt=path, n_tiles=len(tiles), nodata=band_nd, crs=wkt, res=[rx, ry], dtype=dtype))
    save_json(dict(key=key, bands=list(tiles[0]["names"]), groups=out), work_path(cfg, "vrt", f"{key}.json"))
    return out


# --------------------------------------------------------------------------- common grid
@dataclass
class Grid:
    crs_wkt: str
    res: float
    x0: float          # left edge of tile (0, 0)
    y0: float          # top edge of tile (0, 0)
    tile: int
    n_rows: int        # tile rows
    n_cols: int        # tile cols
    pad: int           # extra pixels available around the whole grid

    @property
    def crs(self):
        return CRS.from_wkt(self.crs_wkt)

    @property
    def transform(self):
        return Affine(self.res, 0, self.x0, 0, -self.res, self.y0)

    @property
    def padded_transform(self):
        return Affine(self.res, 0, self.x0 - self.pad * self.res, 0, -self.res, self.y0 + self.pad * self.res)

    @property
    def height(self):
        return self.n_rows * self.tile

    @property
    def width(self):
        return self.n_cols * self.tile

    def window(self, ti, tj, extra=0, n_rows=1, n_cols=1):
        """Window in the padded grid covering tiles (ti..ti+n_rows-1, tj..) plus `extra` px on all sides."""
        if extra > self.pad:
            raise ValueError(f"extra={extra} exceeds grid.pad={self.pad}")
        return Window(tj * self.tile + self.pad - extra, ti * self.tile + self.pad - extra,
                      n_cols * self.tile + 2 * extra, n_rows * self.tile + 2 * extra)

    def xy_to_pixel(self, x, y):
        col = np.floor((np.asarray(x) - self.x0) / self.res).astype(np.int64)
        row = np.floor((self.y0 - np.asarray(y)) / self.res).astype(np.int64)
        return row, col

    def save(self, path):
        save_json(asdict(self), path)

    @classmethod
    def load(cls, path):
        return cls(**load_json(path))


def make_grid(cfg, s2_groups):
    g = cfg["grid"]
    res, T = float(g["res"]), int(g["tile"])
    with rasterio.open(s2_groups[0]["vrt"]) as src:
        src_crs, src_res, (sl, sb, sr, st) = src.crs, src.res, src.bounds
    if g.get("crs", "auto") == "auto":
        projected_m = src_crs.is_projected and (src_crs.linear_units or "").lower() in ("metre", "meter", "m")
        crs = src_crs if projected_m else CRS.from_epsg(32119)
    else:
        crs = CRS.from_user_input(g["crs"])
    minx = miny = math.inf
    maxx = maxy = -math.inf
    for grp in s2_groups:
        with rasterio.open(grp["vrt"]) as src:
            b = transform_bounds(src.crs, crs, *src.bounds, densify_pts=21)
        minx, miny, maxx, maxy = min(minx, b[0]), min(miny, b[1]), max(maxx, b[2]), max(maxy, b[3])
    # Snap to the Sentinel-2 pixel lattice when it is already on the target grid (avoids resampling S2).
    if crs == src_crs and abs(src_res[0] - res) < 1e-6:
        ax, ay = sl, st
    else:
        ax, ay = 0.0, 0.0
    x0 = ax + math.floor((minx - ax) / res) * res
    y0 = ay + math.ceil((maxy - ay) / res) * res
    n_cols = math.ceil(math.ceil((maxx - x0) / res) / T)
    n_rows = math.ceil(math.ceil((y0 - miny) / res) / T)
    return Grid(crs.to_wkt(), res, x0, y0, T, n_rows, n_cols, int(g["pad"]))


def assign_tile_splits(grid, block_tiles, n_folds, test_fold, val_fold, buffer_tiles, seed):
    """Spatial blocks of block_tiles x block_tiles tiles, randomly assigned to n_folds folds.
    Returns per-tile arrays (n_rows, n_cols): fold and split in {train, val, test, buffer}, where
    buffer = train/val tiles within buffer_tiles of a test tile (dropped from training)."""
    B = int(block_tiles)
    nbr, nbc = -(-grid.n_rows // B), -(-grid.n_cols // B)
    perm = np.random.default_rng(seed).permutation(nbr * nbc)
    fold_of_block = np.empty(nbr * nbc, int)
    fold_of_block[perm] = np.arange(nbr * nbc) % n_folds
    fold_of_block = fold_of_block.reshape(nbr, nbc)
    ti, tj = np.meshgrid(np.arange(grid.n_rows), np.arange(grid.n_cols), indexing="ij")
    tile_fold = fold_of_block[ti // B, tj // B]
    is_test = tile_fold == test_fold
    near = np.zeros_like(is_test)
    b = int(buffer_tiles)
    padded = np.pad(is_test, b)
    for di in range(-b, b + 1):
        for dj in range(-b, b + 1):
            near |= padded[b + di:b + di + grid.n_rows, b + dj:b + dj + grid.n_cols]
    tile_split = np.where(is_test, "test", np.where(near, "buffer", np.where(tile_fold == val_fold, "val", "train")))
    return tile_fold, tile_split, nbc


# --------------------------------------------------------------------------- reading on the grid
def aligned_offset(src, grid, tol=1e-3):
    """(row_off, col_off) of the padded grid's origin in `src` pixels if `src` shares the grid's CRS,
    resolution and pixel lattice (then pixels are read directly, no resampling); otherwise None."""
    t, pt = src.transform, grid.padded_transform
    if src.crs != grid.crs or abs(t.a - grid.res) > 1e-6 or abs(-t.e - grid.res) > 1e-6 or t.b or t.d:
        return None
    co, ro = (pt.c - t.c) / grid.res, (t.f - pt.f) / grid.res
    if abs(co - round(co)) > tol or abs(ro - round(ro)) > tol:
        return None
    return int(round(ro)), int(round(co))


class SourceReader:
    """Reads one source (all its VRT groups) on the padded common grid.

    Sources already on the grid's CRS / 10 m lattice are read pixel-for-pixel (no resampling);
    anything else is resampled with a WarpedVRT. Opens files lazily so it is safe to create before
    forking DataLoader / multiprocessing workers.
    """

    def __init__(self, cfg, key, grid):
        meta = load_json(work_path(cfg, "vrt", f"{key}.json"))
        self.key, self.bands, self.groups, self.grid = key, meta["bands"], meta["groups"], grid
        self.resampling = Resampling[cfg["sources"][key].get("resampling", "bilinear")]
        self.valid_range = cfg["sources"][key].get("valid_range")
        self.scale = float(cfg["sources"][key].get("scale") or 1.0)   # e.g. 0.01 if stored as dB x 100
        self._h = None

    def _open(self):
        self._h = []
        g = self.grid
        for grp in self.groups:
            src = rasterio.open(grp["vrt"])
            off = aligned_offset(src, g)
            if off is not None:
                self._h.append(("direct", src, off, grp["nodata"]))
            else:
                vrt = WarpedVRT(src, crs=g.crs, transform=g.padded_transform,
                                width=g.width + 2 * g.pad, height=g.height + 2 * g.pad,
                                resampling=self.resampling, src_nodata=grp["nodata"], nodata=grp["nodata"])
                self._h.append(("resampled", src, vrt, grp["nodata"]))

    def modes(self):
        if self._h is None:
            self._open()
        return [h[0] for h in self._h]

    def read(self, window):
        """float32 array (bands, h, w) with NaN where there is no valid data."""
        if self._h is None:
            self._open()
        out = None
        for mode, src, x, nd in self._h:
            if mode == "direct":
                w = Window(window.col_off + x[1], window.row_off + x[0], window.width, window.height)
                a = src.read(window=w, boundless=True, masked=True, fill_value=nd)
            else:
                a = x.read(window=window, masked=True)
            a = a.astype("float32").filled(np.nan)
            if self.scale != 1.0:      # stored integers -> physical units (dB, metres)
                a *= self.scale
            if self.valid_range:  # physically impossible values (export artefacts) -> missing
                lo, hi = self.valid_range
                a[(a < lo) | (a > hi)] = np.nan
            out = a if out is None else np.where(np.isnan(out), a, out)
        return out

    def close(self):
        for h in self._h or []:
            if h[0] == "resampled":
                h[2].close()
            h[1].close()
        self._h = None


def read_inputs(readers, grid, i, j, extra, halo, dem_zero_outside=True):
    """Read one tile: S2/S1 with `extra` px of context, DEM with `extra + halo` px.

    Returns None if the tile has no Sentinel-2 data. With dem_zero_outside, DEM pixels that are
    exactly 0 where Sentinel-2 is missing (the black, clipped area outside NC) become NaN, so they
    are not mistaken for sea-level terrain next to real elevations.
    """
    big = grid.window(i, j, extra + halo)
    s2_big = readers["s2"].read(big)
    s2 = s2_big[:, halo:s2_big.shape[1] - halo, halo:s2_big.shape[2] - halo]
    if np.isnan(s2).all():
        return None
    s1 = readers["s1"].read(grid.window(i, j, extra))
    dem = readers["dem"].read(big)
    if dem_zero_outside:
        outside = np.isnan(s2_big).all(0) & (dem[0] == 0)
        dem[0][outside] = np.nan
    return np.ascontiguousarray(s2), s1, dem


def context_key(cfg):
    """Source fused late into the network (the `context` section, e.g. climate), or None if disabled."""
    c = cfg.get("context") or {}
    return c.get("source") if (c.get("enabled", True) and c.get("source")) else None


def late_fusion_key(cfg):
    """Context source the network fuses, if model.late_fusion is true (the switch, like weight_by_se)."""
    return context_key(cfg) if cfg.get("model", {}).get("late_fusion", False) else None


def source_keys(cfg):
    k = context_key(cfg)
    return SOURCES + ((k,) if k else ())


def read_context(readers, grid, i, j, extra, key):
    """Context layers for one tile with `extra` px of margin: (C, T+2*extra, T+2*extra), NaN = missing."""
    return readers[key].read(grid.window(i, j, extra))


def open_readers(cfg, grid):
    return {k: SourceReader(cfg, k, grid) for k in source_keys(cfg)}