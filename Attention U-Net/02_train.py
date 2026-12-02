"""Step 2 - train the attention U-Net on the chips with a masked (footprint-only) loss.


With model.late_fusion: true, the climate layers
stored in the chips are fused late into the network; their normalisation statistics come
from the training chips. 
"""
import argparse
import glob
import math
import os
import random
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader, Dataset

from common import late_fusion_key, load_config, load_json, metrics, save_json, work_path
from features import Normalizer, augment, footprint_pool, make_feature_builder, running_stats
from model import build_model

KEYS = ("s2", "s1", "dem", "label", "se")


class ChipDataset(Dataset):
    def __init__(self, paths, keys=KEYS):
        self.paths, self.keys = list(paths), tuple(keys)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, k):
        with np.load(self.paths[k]) as z:
            return {n: torch.from_numpy(z[n].astype(np.float32)) for n in self.keys}


def load_index(cfg):
    files = sorted(glob.glob(work_path(cfg, "chips", "index_part*.csv")))
    if not files:
        raise FileNotFoundError("No chips/index_part*.csv - run 01_make_chips.py first")
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)


def masked_loss(pred, label, se, valid, tc):
    m = torch.isfinite(label) & valid
    if m.sum() == 0:
        return pred.sum() * 0.0, 0
    s = tc["target_scale"]
    p, y = footprint_pool(pred, tc["footprint_px"])[m], label[m] / s
    if tc["loss"] == "huber":
        loss = F.huber_loss(p, y, delta=tc["huber_delta"] / s, reduction="none")
    else:
        loss = (p - y) ** 2
    if tc.get("weight_by_se"):
        w = 1.0 / torch.nan_to_num(se[m], nan=float("inf")).clamp_min(1.0) ** 2
        w = torch.where(torch.isfinite(w) & (w > 0), w, torch.ones_like(w))
        loss = loss * w / w.mean()
    return loss.mean(), int(m.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--run-name")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--batch-size", type=int)
    ap.add_argument("--num-workers", type=int)
    ap.add_argument("--max-chips", type=int)
    ap.add_argument("--no-attention", action="store_true")
    ap.add_argument("--se", action="store_true")
    ap.add_argument("--no-context", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    cfg = load_config(args.config)
    tc = cfg["train"]
    if args.run_name: tc["run_name"] = args.run_name
    if args.epochs: tc["epochs"] = args.epochs
    if args.batch_size: tc["batch_size"] = args.batch_size
    if args.num_workers is not None: tc["num_workers"] = args.num_workers
    if args.no_attention: cfg["model"]["attention_gates"] = False
    if args.se: cfg["model"]["se_blocks"] = True
    if args.no_context: cfg["model"]["late_fusion"] = False
    ckey = late_fusion_key(cfg)
    if cfg["model"].get("late_fusion") and not ckey:
        raise SystemExit("model.late_fusion is true but the config has no `context` section describing the climate layers")
    keys = KEYS + (("ctx",) if ckey else ())
    run_dir = work_path(cfg, "runs", tc["run_name"], is_dir=True)
    with open(os.path.join(run_dir, "config_used.yaml"), "w") as f:
        yaml.safe_dump({k: v for k, v in cfg.items() if not k.startswith("_")}, f, sort_keys=False)

    torch.manual_seed(tc["seed"]); np.random.seed(tc["seed"]); random.seed(tc["seed"])
    dev = torch.device(args.device)
    meta = load_json(work_path(cfg, "meta.json"))
    channels = meta["channels"]
    east_idx, north_idx = channels.index("eastness"), channels.index("northness")
    n_s2 = len(meta["s2_bands"])

    idx = load_index(cfg)
    tr, va = idx[idx.split == "train"], idx[idx.split == "val"]
    if args.max_chips:
        tr, va = tr.head(args.max_chips), va.head(args.max_chips)
    print(f"chips: train {len(tr)} ({tr.n_labels.sum():,} footprints) | val {len(va)} ({va.n_labels.sum():,} footprints)")
    kw = dict(num_workers=tc["num_workers"], pin_memory=dev.type == "cuda", persistent_workers=tc["num_workers"] > 0)
    dl_tr = DataLoader(ChipDataset(tr.path, keys), batch_size=tc["batch_size"], shuffle=True, drop_last=len(tr) > tc["batch_size"], **kw)
    dl_va = DataLoader(ChipDataset(va.path, keys), batch_size=tc["batch_size"], shuffle=False, **kw)

    fb = make_feature_builder(cfg, meta).to(dev)

    # normalisation statistics from training chips only
    stats_path = os.path.join(run_dir, "stats.json")
    rng = np.random.default_rng(tc["seed"])
    sample = tr.path.values[rng.permutation(len(tr))[: tc["stats_chips"]]]
    dl_s = DataLoader(ChipDataset(sample, keys), batch_size=tc["batch_size"], num_workers=tc["num_workers"])
    labels = []

    def stat_batches():
        for b in dl_s:
            labels.append(b["label"][torch.isfinite(b["label"])])
            yield fb(b["s2"].to(dev), b["s1"].to(dev), b["dem"].to(dev)).cpu()

    mean, std = running_stats(stat_batches())
    label_mean = float(torch.cat(labels).mean())
    ctx_mean = ctx_std = []
    if ckey:
        if "ctx" not in np.load(sample[0]).files:
            raise SystemExit(f"chips have no context layers; rerun 01_make_chips.py with the '{ckey}' source configured")
        ctx_mean, ctx_std = running_stats(b["ctx"] for b in dl_s)
        print(f"context '{ckey}' ({len(ctx_mean)} layers) mean: " + ", ".join(f"{v:.2f}" for v in ctx_mean))
    save_json(dict(channels=channels, mean=mean, std=std, label_mean=label_mean,
                   ctx_source=ckey, ctx_mean=ctx_mean, ctx_std=ctx_std), stats_path)
    print("channel stats:\n" + "\n".join(f"  {c:12s} mean={m:10.3f} std={s:9.3f}" for c, m, s in zip(channels, mean, std)))
    norm = Normalizer(mean, std, n_s2).to(dev)

    model = build_model(cfg, len(channels) + 1, len(ctx_mean)).to(dev)  # + valid-data mask channel
    if ctx_mean:
        model.set_context_stats(ctx_mean, ctx_std)
    with torch.no_grad():  # start the softplus head at the mean training AGBD
        y0 = max(label_mean / tc["target_scale"], 1e-3)
        model.head.bias.fill_(math.log(math.expm1(y0)))
    print(f"mean training AGBD {label_mean:.1f} Mg/ha")
    print(f"model: {'attention U-Net' if cfg['model']['attention_gates'] else 'plain U-Net'}"
          f"{' + SE' if cfg['model']['se_blocks'] else ''} | {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M params"
          f" | {len(channels)} features + valid-data mask"
          + (f" | late fusion of {len(ctx_mean)} '{ckey}' layers" if ctx_mean else ""))

    opt = torch.optim.AdamW(model.parameters(), lr=tc["lr"], weight_decay=tc["weight_decay"])
    steps = max(1, len(dl_tr)) * tc["epochs"]
    warm = max(1, len(dl_tr)) * tc["warmup_epochs"]
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else
                                              0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))
    use_amp = tc["amp"] and dev.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and amp_dtype == torch.float16)

    def forward(batch, train):
        s2, s1, dem = (batch[k].to(dev, non_blocking=True) for k in ("s2", "s1", "dem"))
        label, se = batch["label"].to(dev), batch["se"].to(dev)
        ctx = batch["ctx"].to(dev, non_blocking=True) if ckey else None
        x = fb(s2, s1, dem)
        if train and tc["augment"]:   # the context layers are flipped/rotated together with the image
            tg = [label, se] + ([ctx] if ctx is not None else [])
            x, tg = augment(x, tg, east_idx, north_idx)
            label, se = tg[0], tg[1]
            ctx = tg[2] if ctx is not None else None
        valid = torch.isfinite(x[:, :n_s2]).all(1, keepdim=True)
        with torch.autocast(dev.type, dtype=amp_dtype, enabled=use_amp):
            pred = model(norm(x), ctx=ctx)
        return pred.float(), label, se, valid

  
    n_ct = int(tc.get("curve_train_chips", 150))
    ct_paths = tr.path.values[np.random.default_rng(tc["seed"] + 1).permutation(len(tr))[:n_ct]] if n_ct > 0 else []
    dl_ct = DataLoader(ChipDataset(ct_paths, keys), batch_size=tc["batch_size"], shuffle=False, **kw) if len(ct_paths) else None
    print(f"learning curves: train subset of {len(ct_paths)} chips scored in eval mode each epoch")

    def evaluate(loader):
    
        model.eval()
        obs, prd, ls, ln = [], [], 0.0, 0
        with torch.no_grad():
            for batch in loader:
                pred, label, se, valid = forward(batch, False)
                loss, n = masked_loss(pred, label, se, valid, tc)
                ls += loss.item() * n; ln += n
                m = torch.isfinite(label) & valid
                p = footprint_pool(pred, tc["footprint_px"]) * tc["target_scale"]
                obs.append(label[m].cpu().numpy()); prd.append(p[m].cpu().numpy())
        mv = metrics(np.concatenate(obs) if obs else [], np.concatenate(prd) if prd else [])
        return ls / max(ln, 1), mv

    best, bad, hist = np.inf, 0, []
    for ep in range(1, tc["epochs"] + 1):
        t0 = time.time()
        model.train()
        tl, tn = 0.0, 0
        sq, sqn = 0.0, 0                    # running squared error (Mg/ha) over the training batches
        for batch in dl_tr:
            pred, label, se, valid = forward(batch, True)
            loss, n = masked_loss(pred, label, se, valid, tc)
            if n == 0:
                continue
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt); scaler.update(); sched.step()
            tl += loss.item() * n; tn += n
            with torch.no_grad():
                m = torch.isfinite(label) & valid
                err = footprint_pool(pred.detach(), tc["footprint_px"])[m] * tc["target_scale"] - label[m]
                sq += float((err ** 2).sum()); sqn += int(m.sum())

        val_loss, mv = evaluate(dl_va)
        row = dict(epoch=ep, train_loss=tl / max(tn, 1), val_loss=val_loss,
                   train_rmse_running=float(np.sqrt(sq / max(sqn, 1))))
        if dl_ct is not None:
            ct_loss, mct = evaluate(dl_ct)
            row.update(train_eval_loss=ct_loss, train_eval_rmse=mct["rmse"], train_eval_r2=mct["r2"])
        row.update({f"val_{k}": v for k, v in mv.items()})
        row.update(lr=opt.param_groups[0]["lr"], sec=time.time() - t0)
        hist.append(row)
        pd.DataFrame(hist).to_csv(os.path.join(run_dir, "history.csv"), index=False)
        flag = ""
        if mv["rmse"] < best:
            best, bad, flag = mv["rmse"], 0, " *"
            torch.save(dict(model=model.state_dict(), cfg={k: v for k, v in cfg.items() if not k.startswith("_")},
                            meta=meta, stats=dict(mean=mean, std=std), ctx_channels=len(ctx_mean), epoch=ep, val=mv),
                       os.path.join(run_dir, "best.pt"))
        else:
            bad += 1
        tr_rmse = row.get("train_eval_rmse", row["train_rmse_running"])
        print(f"ep {ep:3d} | loss train {row['train_loss']:.4f} val {val_loss:.4f} | RMSE train {tr_rmse:.2f} "
              f"val {mv['rmse']:.2f} Mg/ha  val R2 {mv['r2']:.3f} bias {mv['bias']:+.2f} | {row['sec']:.0f}s{flag}",
              flush=True)
        if bad >= tc["patience"]:
            print(f"early stop: no val improvement for {tc['patience']} epochs")
            break
    print(f"best val RMSE {best:.2f} Mg/ha -> {os.path.join(run_dir, 'best.pt')}")


if __name__ == "__main__":
    main()
