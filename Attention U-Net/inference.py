"""Tile-wise inference with overlap: read S2/S1/DEM around each tile, predict, keep the centre."""
import os

import numpy as np
import torch

from common import Grid, context_key, open_readers, read_context, read_inputs, work_path
from features import Normalizer, footprint_pool, make_feature_builder
from model import build_model


class Predictor:
    def __init__(self, cfg, run_name, device):
        self.dev = torch.device(device)
        ck = torch.load(os.path.join(work_path(cfg, "runs", run_name, is_dir=True), "best.pt"),
                        map_location=self.dev, weights_only=False)
        self.run_cfg, self.meta = ck["cfg"], ck["meta"]
        self.ctx_channels = int(ck.get("ctx_channels", 0))          # > 0: climate fused late (context)
        self.model = build_model(self.run_cfg, len(self.meta["channels"]) + 1, self.ctx_channels).to(self.dev).eval()
        self.model.load_state_dict(ck["model"])
        self.fb = make_feature_builder(self.run_cfg, self.meta).to(self.dev)
        self.norm = Normalizer(ck["stats"]["mean"], ck["stats"]["std"], len(self.meta["s2_bands"])).to(self.dev)
        self.grid = Grid.load(work_path(cfg, "grid.json"))
        self.readers = open_readers(cfg, self.grid)
        self.ctx_key = context_key(self.run_cfg) if self.ctx_channels else None
        if self.ctx_key and self.ctx_key not in self.readers:
            raise SystemExit(f"model {run_name} needs context source '{self.ctx_key}'; add the sources/context "
                             f"sections to {cfg.get('_config_path', 'the config')}")
        self.margin, self.halo = cfg["predict"]["margin"], self.meta["halo"]
        self.dem_zero = cfg["sources"]["dem"].get("zero_outside_s2_is_nodata", True)
        self.scale = self.run_cfg["train"]["target_scale"]
        self.k = self.run_cfg["train"]["footprint_px"]
        self.n_s2 = len(self.meta["s2_bands"])
        self.amp = self.dev.type == "cuda"
        self.amp_dtype = torch.bfloat16 if (self.amp and torch.cuda.is_bf16_supported()) else torch.float16
        print(f"loaded {run_name} (epoch {ck['epoch']}, val RMSE {ck['val']['rmse']:.2f} Mg/ha)")

    def read(self, i, j):
        d = read_inputs(self.readers, self.grid, i, j, self.margin, self.halo, self.dem_zero)
        if d is None or not self.ctx_key:
            return d
        return d + (read_context(self.readers, self.grid, i, j, self.margin, self.ctx_key),)

    @torch.no_grad()
    def predict(self, tiles, pool=False, attention=False):
        """tiles: list of (i, j). Returns list of (T, T) AGBD arrays in Mg/ha (None if no S2 data),
        plus the finest-level attention map per tile when attention=True.
        pool=True averages over footprint_px (use when comparing with GEDI footprints)."""
        data = [self.read(i, j) for i, j in tiles]
        ok = [d is not None for d in data]
        out, att = [None] * len(tiles), [None] * len(tiles)
        if not any(ok):
            return (out, att) if attention else out
        nq = len(next(d for d in data if d is not None))
        arrs = [torch.from_numpy(np.stack([d[q] for d in data if d is not None])).to(self.dev) for q in range(nq)]
        s2, s1, dem = arrs[:3]
        ctx = arrs[3] if (self.ctx_channels and nq > 3) else None
        x = self.fb(s2, s1, dem)
        valid = torch.isfinite(x[:, :self.n_s2]).all(1, keepdim=True)
        with torch.autocast(self.dev.type, dtype=self.amp_dtype, enabled=self.amp):
            res = self.model(self.norm(x), ctx=ctx, return_attention=attention)
        pred, alphas = (res[0], res[1]) if attention else (res, None)
        pred = pred.float() * self.scale
        if pool:
            pred = footprint_pool(pred, self.k)
        pred = torch.where(valid, pred, torch.full_like(pred, float("nan")))
        m, T = self.margin, self.grid.tile
        pred = pred[:, 0, m:m + T, m:m + T].cpu().numpy()
        a = alphas[-1][:, 0, m:m + T, m:m + T].float().cpu().numpy() if (attention and alphas) else None
        it = iter(range(pred.shape[0]))
        for n, flag in enumerate(ok):
            if flag:
                q = next(it)
                out[n] = pred[q]
                att[n] = a[q] if a is not None else None
        return (out, att) if attention else out
