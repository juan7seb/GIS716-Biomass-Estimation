"""Learning curves (training vs validation) from a run's history.csv.

    python 04_plot_history.py --config config.yaml --run-name aunet_s2s1dem
    python 04_plot_history.py --config config.yaml --run-name aunet_f0 aunet_f1 aunet_f2   # one figure per run
    python 04_plot_history.py --history /path/to/history.csv                               # no config needed
Writes  <work_dir>/runs/<run>/figures/learning_curves.png  (or next to the CSV with --history)

Two curves per panel: training (a fixed set of 150 training chips, scored after every epoch exactly the way
the validation chips are scored) and validation. Left: loss; right: RMSE in Mg/ha.
Older history.csv files (before these columns were added) only have train_loss and val_*; whatever
exists is plotted.
"""
import argparse
import os

import numpy as np
import pandas as pd

TRAIN_C, TRAIN_EVAL_C, VAL_C = "#9AA5B1", "#1D6FB8", "#D85A30"


def smooth(y, k):
    return pd.Series(y).rolling(k, center=True, min_periods=1).mean().values if k > 1 else np.asarray(y)


def line(ax, h, col, label, color, k):
    """Raw curve (thin) plus a rolling mean (thick) so the trend is visible through epoch-to-epoch noise."""
    if col not in h:
        return
    if k > 1:
        ax.plot(h.epoch, h[col], color=color, lw=0.8, alpha=0.35)
        ax.plot(h.epoch, smooth(h[col], k), color=color, lw=2, label=f"{label} ({k}-epoch mean)")
    else:
        ax.plot(h.epoch, h[col], color=color, lw=1.5, label=label)


def plot_history(path, title, out, k):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    h = pd.read_csv(path)
    best = h.loc[h.val_rmse.idxmin()]
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))

    # left: loss. "training" = a fixed subset of training chips scored exactly like the validation chips
    # (falls back to the running training loss for older runs that did not log it)
    tr_loss = "train_eval_loss" if "train_eval_loss" in h else "train_loss"
    line(ax[0], h, tr_loss, "training", TRAIN_EVAL_C, k)
    line(ax[0], h, "val_loss", "validation", VAL_C, k)
    ax[0].set_ylabel("loss (mean squared error, scaled units)")
    ax[0].set_title("Loss" + ("" if "val_loss" in h else "  (validation loss not logged in this run)"), fontsize=11)

    # right: RMSE in Mg/ha
    tr_rmse = "train_eval_rmse" if "train_eval_rmse" in h else "train_rmse_running"
    line(ax[1], h, tr_rmse, "training", TRAIN_EVAL_C, k)
    line(ax[1], h, "val_rmse", "validation", VAL_C, k)
    ax[1].set_ylabel("RMSE at footprints (Mg/ha)")
    ax[1].set_title("RMSE", fontsize=11)
    ax[1].annotate(f"best epoch {int(best.epoch)}\nval RMSE {best.val_rmse:.1f} Mg/ha",
                   xy=(best.epoch, best.val_rmse), xytext=(8, 18), textcoords="offset points", fontsize=8,
                   arrowprops=dict(arrowstyle="-", color="0.4", lw=0.8))

    for a in ax:
        a.axvline(best.epoch, color="0.4", ls="--", lw=1)
        a.set_xlabel("epoch")
        a.grid(alpha=0.3)
        a.legend(fontsize=8, loc="upper right")
    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)

    gap = ""
    if "train_eval_rmse" in h:
        gap = f", train-subset RMSE {best.train_eval_rmse:.1f} (gap {best.val_rmse - best.train_eval_rmse:+.1f})"
    print(f"{title}: {len(h)} epochs, best epoch {int(best.epoch)}: val RMSE {best.val_rmse:.2f} Mg/ha{gap}")
    print(f"  -> {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--run-name", nargs="+", help="one or more runs under <work_dir>/runs/")
    ap.add_argument("--history", help="plot this history.csv directly (no config needed)")
    ap.add_argument("--smooth", type=int, default=5, help="rolling-mean window in epochs (1 = raw curves only)")
    args = ap.parse_args()

    if args.history:
        out = os.path.join(os.path.dirname(os.path.abspath(args.history)), "learning_curves.png")
        plot_history(args.history, os.path.basename(os.path.dirname(os.path.abspath(args.history))) or "run",
                     out, args.smooth)
        return

    from common import load_config, work_path
    cfg = load_config(args.config)
    for run in args.run_name or [cfg["train"]["run_name"]]:
        path = os.path.join(work_path(cfg, "runs", run, is_dir=True), "history.csv")
        if not os.path.exists(path):
            print(f"{run}: no history.csv at {path}, skipped")
            continue
        plot_history(path, run, work_path(cfg, "runs", run, "figures", "learning_curves.png"), args.smooth)


if __name__ == "__main__":
    main()
