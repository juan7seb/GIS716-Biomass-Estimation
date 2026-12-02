"""GPU feature building (VV/VH ratio + terrain), aspect-aware augmentation and normalisation."""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

TERRAIN = ["slope", "eastness", "northness", "TPI"]


def channel_names(s2_bands, include_elevation):
    names = list(s2_bands) + ["VV", "VH", "VV_VH_ratio"]
    return names + (["elevation"] if include_elevation else []) + TERRAIN


class FeatureBuilder(nn.Module):
    """Builds the network input from raw chips, entirely on the GPU.

    s2:  (B, 10, H, W)            raw Sentinel-2 bands (clear_obs already removed)
    s1:  (B, 2, H, W)             VV, VH (n_obs already removed)
    dem: (B, 1, H+2h, W+2h)       DEM with a halo of h px so slope/TPI are exact at tile edges
    returns (B, C, H, W) with NaN where inputs are missing.

    S1 ratio: in dB, VV_dB - VH_dB = 10*log10(VV/VH), i.e. the VV/VH ratio on a log scale.
    Slope: Horn (1981) 3x3 gradient, degrees.
    Eastness / northness: components of the downslope (aspect) unit vector, sin/cos(aspect).
        They fade smoothly to 0 on flats (|grad| << tan(flat_slope_deg)) instead of being noisy.
    TPI: elevation minus the mean elevation in a tpi_px x tpi_px window.
    """

    def __init__(self, res, tpi_px, halo, s1_db=True, include_elevation=True, flat_slope_deg=0.5):
        super().__init__()
        self.res, self.tpi_px, self.halo = float(res), int(tpi_px), int(halo)
        self.s1_db, self.include_elevation = bool(s1_db), bool(include_elevation)
        self.eps = math.tan(math.radians(flat_slope_deg))
        kx = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]]) / (8 * self.res)  # dz/dx (east)
        ky = torch.tensor([[1., 2., 1.], [0., 0., 0.], [-1., -2., -1.]]) / (8 * self.res)  # dz/dy (north; rows go south)
        self.register_buffer("kernels", torch.stack([kx, ky])[:, None])                  # (2,1,3,3)

    def _extend_edges(self, z, nan):
        """Fill DEM gaps (outside NC, holes) by pushing the nearest valid elevations outward, one pixel
        per pass, for as far as any kernel can reach (halo px). Pixels near the state line / coast then
        see a flat continuation of the terrain instead of a cliff to 0 m or to the chip mean.
        The filled pixels themselves are set back to NaN after the features are computed."""
        valid = (~nan).to(z.dtype)
        zf = torch.nan_to_num(z, nan=0.0)
        k = torch.ones(1, 1, 3, 3, device=z.device, dtype=z.dtype)
        for _ in range(self.halo + 1):
            s = F.conv2d(zf * valid, k, padding=1)
            n = F.conv2d(valid, k, padding=1)
            grow = (valid == 0) & (n > 0)
            if not grow.any():
                break
            zf = torch.where(grow, s / n.clamp_min(1), zf)
            valid = torch.where(grow, torch.ones_like(valid), valid)
        mean = (zf * valid).sum((2, 3), keepdim=True) / valid.sum((2, 3), keepdim=True).clamp_min(1)
        return torch.where(valid > 0, zf, mean.expand_as(zf))

    @torch.no_grad()
    def forward(self, s2, s1, dem):
        vv, vh = s1[:, 0:1], s1[:, 1:2]
        if not self.s1_db:
            vv = 10 * torch.log10(vv.clamp_min(1e-6))
            vh = 10 * torch.log10(vh.clamp_min(1e-6))
        ratio = vv - vh

        z = dem
        nan = torch.isnan(z)
        if nan.any():
            z = self._extend_edges(z, nan)
        g = F.conv2d(F.pad(z, (1, 1, 1, 1), mode="replicate"), self.kernels)
        gx, gy = g[:, 0:1], g[:, 1:2]
        mag = torch.sqrt(gx ** 2 + gy ** 2)
        slope = torch.rad2deg(torch.atan(mag))
        denom = torch.sqrt(mag ** 2 + self.eps ** 2)
        east, north = -gx / denom, -gy / denom          # downslope direction
        k = self.tpi_px
        tpi = z - F.avg_pool2d(F.pad(z, (k // 2,) * 4, mode="replicate"), k, stride=1)

        h = self.halo
        crop = lambda t: t[..., h:-h, h:-h]
        terr = [crop(t) for t in ([z] if self.include_elevation else []) + [slope, east, north, tpi]]
        terr = torch.cat(terr, 1)
        terr = torch.where(crop(nan).expand_as(terr), torch.full_like(terr, float("nan")), terr)
        return torch.cat([s2, vv, vh, ratio, terr], 1)


def make_feature_builder(cfg, meta):
    t = cfg["terrain"]
    return FeatureBuilder(meta["res"], meta["tpi_px"], meta["halo"], meta["s1_db"],
                          t["include_elevation"], t["flat_slope_deg"])


def footprint_pool(pred, k):
    """Average the prediction over a k x k window so each ~25 m footprint is compared with ~k*res m."""
    return pred if k <= 1 else F.avg_pool2d(pred, k, stride=1, padding=k // 2, count_include_pad=False)


def augment(x, targets, east_idx, north_idx, generator=None):
    """Random flips / 90-degree rotations applied per sample to x (B,C,H,W) and every tensor in
    `targets` (list of (B,1,H,W)). Eastness/northness are rotated so they keep pointing to the
    true compass direction in the transformed image frame."""
    B = x.shape[0]
    flips = torch.randint(0, 2, (B,), generator=generator).tolist()
    rots = torch.randint(0, 4, (B,), generator=generator).tolist()
    xs, ts = [], [[] for _ in targets]
    for b in range(B):
        xb = x[b]
        tb = [t[b] for t in targets]
        if flips[b]:  # left-right mirror: east <-> west
            xb = torch.flip(xb, (-1,))
            tb = [torch.flip(t, (-1,)) for t in tb]
            xb = xb.clone(); xb[east_idx] = -xb[east_idx]
        for _ in range(rots[b]):  # torch.rot90 k=1: east edge -> north edge, south edge -> east edge
            xb = torch.rot90(xb, 1, (-2, -1))
            tb = [torch.rot90(t, 1, (-2, -1)) for t in tb]
            e, n = xb[east_idx].clone(), xb[north_idx].clone()
            xb = xb.clone(); xb[east_idx], xb[north_idx] = -n, e
        xs.append(xb)
        for i, t in enumerate(tb):
            ts[i].append(t)
    return torch.stack(xs), [torch.stack(t) for t in ts]


class Normalizer(nn.Module):
    """z-score every channel, set missing values to 0 and append a 0/1 'valid data' channel
    (1 where Sentinel-2 exists) so the network can tell the area outside NC from average land."""

    def __init__(self, mean, std, n_s2=10):
        super().__init__()
        self.n_s2 = n_s2
        self.register_buffer("mean", torch.as_tensor(mean, dtype=torch.float32)[None, :, None, None])
        self.register_buffer("std", torch.as_tensor(std, dtype=torch.float32).clamp_min(1e-6)[None, :, None, None])

    def forward(self, x):
        valid = torch.isfinite(x[:, :self.n_s2]).all(1, keepdim=True).to(x.dtype)
        return torch.cat([torch.nan_to_num((x - self.mean) / self.std, nan=0.0), valid], 1)


def running_stats(batches):
    """Per-channel mean/std over finite values from an iterable of (B,C,H,W) tensors."""
    s = s2 = n = None
    for x in batches:
        x = x.double()
        f = torch.isfinite(x)
        x = torch.where(f, x, torch.zeros_like(x))
        cs, cs2, cn = x.sum((0, 2, 3)), (x ** 2).sum((0, 2, 3)), f.sum((0, 2, 3)).double()
        s, s2, n = (cs, cs2, cn) if s is None else (s + cs, s2 + cs2, n + cn)
    mean = s / n.clamp_min(1)
    std = torch.sqrt((s2 / n.clamp_min(1) - mean ** 2).clamp_min(0))
    return mean.float().tolist(), std.float().tolist()
