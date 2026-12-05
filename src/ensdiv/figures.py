import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from ensdiv import config, examples, style
from ensdiv.evaluate import CLASSES

PAPER = config.ROOT / "paper" / "figures"
ORDER = ["BCC", "NV", "VASC", "DF", "BKL", "SCC", "MEL", "AK"]
POOLS = [
    ("seeds_convnext", "ConvNeXt-T, 2 seeds"),
    ("seeds_swin", "Swin-T, 2 seeds"),
    ("seeds_dinov2", "DINOv2-S, 2 seeds"),
    ("trio_s0", "3 architectures (seed 0)"),
    ("fine_tuned", "6 fine-tuned"),
    ("frozen", "7 frozen encoders"),
    ("frozen_tau", "4 frozen encoders × 3 prior corrections"),
    ("mixed", "6 fine-tuned + 7 frozen"),
]
KINDS = {
    "seed": (style.BLUE, "o", "same architecture, other seed"),
    "architecture": (style.ORANGE, "s", "two fine-tuned architectures"),
    "frozen + frozen": (style.GREEN, "^", "two frozen encoders"),
    "fine-tuned + frozen": (style.PINK, "D", "fine-tuned + frozen"),
}
MEMBERS = ["ConvNeXt-T", "Swin-T", "DINOv2-S"]


def _save(fig, name: str) -> None:
    PAPER.mkdir(parents=True, exist_ok=True)
    fig.savefig(PAPER / f"{name}.pdf")
    plt.close(fig)


def decomposition(out) -> None:
    sh = pd.read_csv(out / "recalibration" / "shared_temperature.csv").set_index("pool")
    rows = [(label, sh.loc[pool]) for pool, label in POOLS]
    fig, ax = plt.subplots(figsize=(style.FULL, 3.0), layout="constrained")
    y = np.arange(len(rows))[::-1]
    left = np.array([r.D_member_Tb for _, r in rows])
    shared = np.array([r.D_raw - r.D_shared_T for _, r in rows])
    member = np.array([r.D_shared_T - r.D_member_T for _, r in rows])
    offset = np.array([r.D_member_T - r.D_member_Tb for _, r in rows])
    ax.barh(y, left, color=style.BLUE, height=0.62, label="left after recalibration")
    ax.barh(y, shared, left=left, color=style.SKY, height=0.62, label="removed by one shared temperature")
    start = left + shared
    ax.barh(y, np.clip(member, 0, None), left=start, color=style.PINK, height=0.62, label="extra removed by member temperatures")
    start = start + np.clip(member, 0, None)
    end = start + np.clip(offset, 0, None)
    ax.barh(y, np.clip(offset, 0, None), left=start, color=style.YELLOW, height=0.62, label="removed by member class offsets")
    neg = np.clip(member, None, 0) + np.clip(offset, None, 0)
    ax.barh(y, neg, color=style.YELLOW, height=0.62, hatch="////", edgecolor=style.INK, linewidth=0)
    ax.axvline(0, color=style.INK, linewidth=0.6)
    for yi, e, (_, r) in zip(y, end, rows, strict=True):
        ax.text(e + 0.006, yi, f"{r.D_raw:.3f}", va="center", fontsize=7, color=style.INK)
    ax.set_yticks(y, [label for label, _ in rows])
    ax.set_xlabel("balanced diversity $\\bar D$ (nats); the number is $\\bar D$ before recalibration")
    ax.set_xlim(-0.03, 0.52)
    fig.legend(loc="outside upper center", ncol=2)
    ax.tick_params(axis="y", length=0)
    _save(fig, "decomposition")


def per_class(out) -> None:
    t = pd.read_csv(out / "analysis" / "class_diversity.csv")
    fig, axes = plt.subplots(1, 3, figsize=(style.FULL, 2.3), sharey=False)
    x = np.arange(len(ORDER))
    specs = [("member_ce", "mean member log loss"), ("div", "diversity $D_c$ (nats)"), ("frac", "share of member loss removed")]
    for ax, (metric, label), letter in zip(axes, specs, "abc", strict=True):
        for pool, color, marker, _ in (
            ("trio_s0", style.BLUE, "o", "3 architectures"),
            ("mixed", style.PINK, "D", "6 fine-tuned + 7 frozen"),
        ):
            for cal, fill, shift in (("raw", "white", -0.14), ("Tb", color, 0.14)):
                g = t[(t.pool == pool) & (t.cal == cal) & (t.metric == metric)].set_index("cls").loc[ORDER]
                off = shift + (0.0 if pool == "trio_s0" else 0.05)
                ax.errorbar(
                    x + off,
                    g.est,
                    yerr=[g.est - g.lo, g.hi - g.est],
                    fmt=marker,
                    ms=3.6,
                    mfc=fill,
                    mec=color,
                    ecolor=color,
                    elinewidth=0.7,
                    capsize=0,
                )
        ax.set_xticks(x, ORDER, rotation=45, fontsize=7.5)
        ax.set_ylabel(label)
        ax.set_ylim(bottom=0)
        style.panel(ax, letter)
    handles = [
        Line2D([], [], color=style.BLUE, marker="o", ls="", mfc="white", label="3 architectures, raw"),
        Line2D([], [], color=style.BLUE, marker="o", ls="", label="3 architectures, recalibrated"),
        Line2D([], [], color=style.PINK, marker="D", ls="", mfc="white", label="6 fine-tuned + 7 frozen, raw"),
        Line2D([], [], color=style.PINK, marker="D", ls="", label="6 fine-tuned + 7 frozen, recalibrated"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    _save(fig, "per_class")


def sources(out) -> None:
    pairs = pd.read_csv(out / "analysis" / "pairs.csv")
    sub = pd.read_csv(out / "diversity" / "subsets" / "rows.csv")
    fig, axes = plt.subplots(1, 3, figsize=(style.FULL, 2.4))
    for ax, col, label, letter in (
        (axes[0], "gain_mean", "gain over the mean of the two members", "a"),
        (axes[1], "gain_best", "gain over the better member", "b"),
    ):
        for kind, (color, marker, name) in KINDS.items():
            g = pairs[pairs.kind == kind]
            ax.scatter(g.div_cal, 100 * g[col], s=12, color=color, marker=marker, label=name, linewidths=0, alpha=0.9)
        ax.axhline(0, color=style.LIGHT, lw=0.6, zorder=0)
        ax.set_xlabel("recalibrated diversity of the pair")
        ax.set_ylabel(f"{label}\n(balanced accuracy, points)")
        style.panel(ax, letter)
    axes[0].legend(loc="upper left", handletextpad=0.2, borderaxespad=0.1, fontsize=7)
    ax = axes[2]
    sizes = sorted(sub["size"].unique())
    cmap = plt.get_cmap("Blues")
    for s in sizes:
        g = sub[sub["size"] == s]
        ax.scatter(g.D_cal, 100 * g.gain_best, s=7, color=cmap(0.35 + 0.65 * (s - sizes[0]) / (sizes[-1] - sizes[0])), linewidths=0)
    ax.axhline(0, color=style.LIGHT, lw=0.6, zorder=0)
    ax.set_xlabel("recalibrated diversity (first half)")
    ax.set_ylabel("gain over the best member\n(second half, points)")
    handles = [
        Line2D([], [], marker="o", ls="", color=cmap(0.35 + 0.65 * (s - sizes[0]) / (sizes[-1] - sizes[0])), label=f"{s}") for s in sizes
    ]
    ax.legend(handles=handles, title="members", loc="upper left", ncol=2, handletextpad=0.1, columnspacing=0.6, fontsize=6.5)
    style.panel(ax, "c")
    fig.tight_layout()
    _save(fig, "sources")


def attributions(cfg) -> None:
    ex = examples.run(cfg)
    rand = examples.random_ig(cfg)
    n = len(ex["rows"])
    cols = [
        "image",
        "background\nblurred",
        *[f"Grad-CAM\n{m}" for m in MEMBERS],
        *[f"IG\n{m}" for m in MEMBERS],
        f"IG {MEMBERS[0]}\nrandom weights",
    ]
    fig, axes = plt.subplots(n, len(cols), figsize=(style.FULL, style.FULL * n / len(cols) * 1.02))
    for i in range(n):
        y = int(ex["y"][i])
        po, pb = ex["prob_original"][i], ex["prob_background"][i]
        panels = [ex["image"][i], ex["background"][i]]
        for j in range(3):
            panels.append(ex["cam"][i, j])
        for j in range(3):
            m = ex["ig"][i, j]
            panels.append(np.clip(m / np.quantile(m, 0.995), 0, 1))
        panels.append(np.clip(rand[i] / np.quantile(rand[i], 0.995), 0, 1))
        for j, (ax, im) in enumerate(zip(axes[i], panels, strict=True)):
            if im.ndim == 3:
                ax.imshow(np.clip(im, 0, 1))
                ax.contour(ex["lesion"][i], levels=[0.5], colors="white", linewidths=0.5)
            else:
                ax.imshow(ex["image"][i].mean(-1), cmap="gray", vmin=0, vmax=1)
                ax.imshow(im, cmap="inferno", alpha=0.6 if j < 5 else 0.8, vmin=0, vmax=1)
                ax.contour(ex["lesion"][i], levels=[0.5], colors="white", linewidths=0.4)
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if i == 0:
                ax.set_title(cols[j], fontsize=6)
        axes[i, 0].set_ylabel(CLASSES[y], fontsize=7)
        for ax, pr in ((axes[i, 0], po), (axes[i, 1], pb)):
            ax.text(
                0.03,
                0.04,
                f"{CLASSES[int(pr.argmax())]} {pr.max():.2f}",
                transform=ax.transAxes,
                fontsize=6,
                color="white",
                bbox={"facecolor": "black", "alpha": 0.55, "pad": 1.2, "lw": 0},
            )
    fig.subplots_adjust(wspace=0.03, hspace=0.05)
    _save(fig, "attributions")


def counterfactual(out) -> None:
    p = pd.read_parquet(out / "controls" / "predictions.parquet")
    p = p[p.member == "ensemble"]
    p["correct"] = p.pred == p.y
    acc = p.groupby(["fold", "view", "y"]).correct.mean().unstack("view")
    base = acc["original"]
    views = [
        ("background_15", "blur beyond 15 px of the lesion", style.BLUE, "o"),
        ("background_45", "blur beyond 45 px of the lesion", style.GREEN, "^"),
        ("background_misplaced", "blur beyond 15 px of a misplaced mask", style.MUTED, "x"),
        ("lesion", "blur the lesion", style.ORANGE, "s"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(style.FULL, 2.4), gridspec_kw={"width_ratios": [1.6, 1]})
    ax = axes[0]
    x = np.arange(len(ORDER))
    for k, (view, label, color, marker) in enumerate(views):
        d = 100 * (acc[view] - base).unstack("y")
        d.columns = [CLASSES[c] for c in d.columns]
        d = d[ORDER]
        off = (k - 1.5) * 0.19
        ax.scatter(np.repeat(x + off, len(d)), d.to_numpy().T.ravel(), s=5, color=color, alpha=0.45, linewidths=0, marker=marker)
        ax.scatter(x + off, d.mean(0), s=22, color=color, marker=marker, label=label, linewidths=0.8 if marker == "x" else 0)
    ax.axhline(0, color=style.LIGHT, lw=0.6, zorder=0)
    ax.set_xticks(x, ORDER)
    ax.set_ylabel("change in accuracy (points)")
    ax.legend(loc="lower center", ncol=2, fontsize=6.5, bbox_to_anchor=(0.5, 1.02))
    style.panel(ax, "a")
    ax = axes[1]
    mel = CLASSES.index("MEL")
    nv = CLASSES.index("NV")
    margins = [
        ("whole", "all"),
        ("background_15", "15"),
        ("background_30", "30"),
        ("background_45", "45"),
        ("original", "none"),
    ]
    g = p[p.y == mel]
    for target, label, color in ((mel, "called MEL", style.BLUE), (nv, "called NV", style.ORANGE)):
        vals = [100 * (g[g.view == v].pred == target).mean() for v, _ in margins]
        ax.plot(range(len(margins)), vals, marker="o", color=color)
        ax.text(len(margins) - 0.9, vals[-1], label, va="center", fontsize=7, color=style.INK)
    ax.set_xticks(range(len(margins)), [m for _, m in margins])
    ax.set_xlabel("blurred beyond this distance from the lesion (px)")
    ax.set_ylabel("melanomas (%)")
    ax.set_xlim(-0.3, len(margins) + 0.6)
    style.panel(ax, "b")
    fig.tight_layout()
    _save(fig, "counterfactual")


GA_POOLS = [
    ("seeds_convnext", "1 network, 2 seeds"),
    ("trio_s0", "3 architectures"),
    ("frozen", "7 frozen encoders"),
    ("mixed", "all 13 members"),
]
GA_TEXT = [
    ("bold", "About half of measured ensemble diversity was shared overconfidence."),
    ("normal", "Recalibrate members before comparing or choosing them by diversity."),
]


def graphical_abstract(out) -> None:
    """one plot and one takeaway, 130 x 50 mm, saved as pdf and 300 dpi png."""
    import textwrap

    sh = pd.read_csv(out / "recalibration" / "shared_temperature.csv").set_index("pool")
    w, h = 130.0, 50.0
    fig = plt.figure(figsize=(w * style.MM, h * style.MM))
    ax = fig.add_axes([30 / w, 11 / h, 48 / w, 30 / h])
    y = np.arange(len(GA_POOLS))[::-1]
    raw = np.array([sh.loc[p].D_raw for p, _ in GA_POOLS])
    cal = np.array([sh.loc[p].D_shared_T for p, _ in GA_POOLS])
    ax.barh(y, raw, color=style.LIGHT, height=0.62, label="as measured")
    ax.barh(y, cal, color=style.BLUE, height=0.62, label="after one shared temperature")
    for yi, r, c in zip(y, raw, cal, strict=True):
        ax.text(r + 0.008, yi, f"−{1 - c / r:.0%}", va="center", fontsize=8, color=style.INK)
    ax.set_yticks(y, [label for _, label in GA_POOLS], fontsize=8)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 0.47)
    ax.set_xticks([0, 0.2, 0.4])
    ax.set_xlabel("ensemble diversity (nats)", fontsize=8)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=7, frameon=False, handlelength=1.2, columnspacing=1.0)
    top = 38.0
    for weight, para in GA_TEXT:
        for line in textwrap.wrap(para, 25):
            fig.text(88 / w, top / h, line, ha="left", va="baseline", fontsize=9, fontweight=weight, color=style.INK)
            top -= 4.0
        top -= 3.5
    PAPER.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({"savefig.bbox": "standard"}):
        fig.savefig(PAPER / "graphical_abstract.pdf")
        fig.savefig(PAPER / "graphical_abstract.png", dpi=300)
    plt.close(fig)


def run(cfg, folds: list[int] | None = None) -> None:
    global PAPER
    PAPER = cfg.out / "figures" if cfg.is_smoke else config.ROOT / "paper" / "figures"
    style.apply()
    out = cfg.out
    decomposition(out)
    graphical_abstract(out)
    per_class(out)
    sources(out)
    attributions(cfg)
    counterfactual(out)
    print(f"figures: written to {PAPER}")
