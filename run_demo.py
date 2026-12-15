"""Run the research pipeline on synthetic data and write charts to outputs/.

    python run_demo.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

from src.research.excursions import excursion_summary
from src.research.stability_matrix import StabilityConfig, permutation_null, scan_pairs, stability_matrix
from src.research.synthetic import generate_trades

OUT = Path("outputs")
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE, RED, MID, MUTED = "#257de0", "#f47230", "#dc3c3d", "#efefef", "#c2c2c2"
NOTE = "Synthetic data: illustrates the method, not live results"
FEATURES = ["btc_ret_60s", "btc_ret_300s", "realized_vol", "rsi_14", "seconds_into_window", "entry_price"]

plt.rcParams.update(
    {
        "font.size": 10, "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2,
        "ytick.color": INK2, "axes.edgecolor": AXIS, "axes.spines.top": False,
        "axes.spines.right": False, "figure.dpi": 150,
    }
)


def footer(fig):
    fig.text(0.01, 0.01, NOTE, fontsize=8, color=INK2, ha="left", va="bottom")


def heatmap(cells, fx, fy, path):
    grid = cells.pivot(index="by", columns="bx", values="expectancy_test").sort_index(ascending=False)
    stable = cells.pivot(index="by", columns="bx", values="stable").sort_index(ascending=False)
    lim = np.nanmax(np.abs(grid.values))
    cmap = LinearSegmentedColormap.from_list("div", [RED, MID, BLUE])
    fig, ax = plt.subplots(figsize=(6.4, 5))
    im = ax.imshow(grid.values, cmap=cmap, norm=TwoSlopeNorm(0, -lim, lim))
    for (i, j), v in np.ndenumerate(grid.values):
        if np.isnan(v):
            continue
        mark = " ✓" if stable.values[i, j] else ""
        ax.text(j, i, f"{v:+.1f}{mark}", ha="center", va="center", fontsize=8,
                color="#ffffff" if abs(v) > lim * 0.6 else INK)
    ax.set_xticks(range(grid.shape[1]), [f"Q{c + 1}" for c in grid.columns])
    ax.set_yticks(range(grid.shape[0]), [f"Q{r + 1}" for r in grid.index])
    ax.set_xlabel(f"{fx} (quintile, train edges)")
    ax.set_ylabel(f"{fy} (quintile, train edges)")
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, shrink=0.8)
    cb.set_label("Test-period expectancy, % per trade", color=INK2)
    cb.outline.set_visible(False)
    ax.set_title(f"Out-of-sample expectancy by cell: {fx} × {fy}\n✓ = stable (positive in train, test lower bound > 0, n ≥ min trades)",
                 fontsize=10, loc="left")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    footer(fig)
    fig.savefig(path)
    plt.close(fig)


def stability_scatter(all_cells, cfg, path):
    c = all_cells[(all_cells.n_train >= cfg.min_trades) & (all_cells.n_test >= cfg.min_trades)]
    fig, ax = plt.subplots(figsize=(6.4, 5))
    ax.axhline(0, color=AXIS, lw=1, zorder=1)
    ax.axvline(0, color=AXIS, lw=1, zorder=1)
    rej, naive, ok = c[~c.naive_pass], c[c.naive_pass & ~c.stable], c[c.stable]
    ax.scatter(rej.expectancy_train, rej.expectancy_test, s=28, color=MUTED, edgecolor="#ffffff", lw=1,
               label=f"Rejected ({len(rej)})", zorder=2)
    ax.scatter(naive.expectancy_train, naive.expectancy_test, s=28, color=ORANGE, edgecolor="#ffffff", lw=1,
               label=f"Positive in both, but within noise ({len(naive)})", zorder=2)
    ax.scatter(ok.expectancy_train, ok.expectancy_test, s=36, color=BLUE, edgecolor="#ffffff", lw=1,
               label=f"Stable ({len(ok)})", zorder=3)
    ax.set_xlabel("Train expectancy, % per trade")
    ax.set_ylabel("Test expectancy, % per trade")
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper left")
    ax.set_title(f"Train vs test expectancy for every cell across {c[['feature_x','feature_y']].drop_duplicates().shape[0]} feature pairs\n"
                 f"(cells with ≥ {cfg.min_trades} trades in both periods)", fontsize=10, loc="left")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    footer(fig)
    fig.savefig(path)
    plt.close(fig)


def null_chart(null, real_naive, real_stable, path):
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.2), sharey=True)
    panels = (
        (axes[0], null.naive_pass, real_naive, "Old gate: positive in train and test"),
        (axes[1], null.stable, real_stable, "New gate: + test lower bound > 0"),
    )
    for ax, values, real, title in panels:
        lo, hi = min(values.min(), real), max(values.max(), real)
        bins = np.arange(lo - 0.5, hi + 1.5, max(1, (hi - lo) // 25 or 1))
        ax.hist(values, bins=bins, color=MUTED, edgecolor="#ffffff", lw=0.6)
        ax.axvline(real, color=BLUE, lw=2)
        share = (values >= real).mean()
        ax.text(real, ax.get_ylim()[1] * 0.92, f"  real data: {real}\n  noise ≥ real in {share:.0%} of runs",
                color=BLUE, fontsize=9, va="top")
        ax.set_title(title, fontsize=10, loc="left")
        ax.set_xlabel("Cells passing the gate")
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
    axes[0].set_ylabel(f"Shuffled runs (of {len(null)})")
    fig.suptitle("How many cells pass on pure noise? Outcomes shuffled, scan rerun", fontsize=11, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    footer(fig)
    fig.savefig(path)
    plt.close(fig)


def excursion_scatter(df, path):
    fig, ax = plt.subplots(figsize=(6.4, 5))
    sample = df.sample(min(1500, len(df)), random_state=1)
    for label, part, color in (("Losers", sample[~sample.win], ORANGE), ("Winners", sample[sample.win], BLUE)):
        ax.scatter(part.mae_pct, part.mfe_pct, s=10, color=color, alpha=0.55, lw=0, label=label)
    ax.set_xlabel("Max adverse excursion (MAE), %")
    ax.set_ylabel("Max favourable excursion (MFE), %")
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper left", markerscale=2)
    ax.set_title("MAE vs MFE per trade, winners vs losers", fontsize=10, loc="left")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    footer(fig)
    fig.savefig(path)
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    cfg = StabilityConfig()
    trades = generate_trades()

    all_cells = scan_pairs(trades, FEATURES, cfg)
    all_cells.to_csv(OUT / "stability_cells.csv", index=False)
    stable = all_cells[all_cells.stable]
    null = permutation_null(trades, FEATURES, cfg, n_perm=200)
    print(f"{len(trades)} synthetic trades, {len(all_cells)} cells scanned")
    print(f"Old gate (positive in both): {int(all_cells.naive_pass.sum())} real vs "
          f"{null.naive_pass.mean():.0f} on noise (mean of {len(null)} shuffles)")
    print(f"New gate (+ test lower bound > 0): {len(stable)} real vs {null.stable.mean():.0f} on noise, "
          f"so roughly {null.stable.mean() / max(len(stable), 1):.0%} of passing cells are still expected to be luck")
    null_chart(null, int(all_cells.naive_pass.sum()), len(stable), OUT / "permutation_null.png")

    heatmap(stability_matrix(trades, "btc_ret_300s", "realized_vol", cfg), "btc_ret_300s", "realized_vol",
            OUT / "stability_heatmap.png")
    stability_scatter(all_cells, cfg, OUT / "stability_scatter.png")
    excursion_scatter(trades, OUT / "mae_mfe.png")
    print(excursion_summary(trades).round(1).to_string(index=False))


if __name__ == "__main__":
    main()
