import glob
import json

import numpy as np
import pandas as pd

from ensdiv import config, members, store

PAPER = config.ROOT / "paper" / "tables"
ARCHS = {"convnext_t": "ConvNeXt-T", "swin_t": "Swin-T", "dinov2_s": "DINOv2-S", "convnext_b": "ConvNeXt-B", "dinov2_b": "DINOv2-B"}
ROWS = [
    ("best_small", "Best small model", None),
    ("convnext_b", "ConvNeXt-B, seed 0", ["convnext_b"]),
    ("convnext_b_s1", "ConvNeXt-B, seed 1", ["convnext_b"]),
    ("dinov2_b", "DINOv2-B, seed 0", ["dinov2_b"]),
    ("dinov2_b_s1", "DINOv2-B, seed 1", ["dinov2_b"]),
    ("seeds_convnext", "ConvNeXt-T $\\times$ 2 seeds", ["convnext_t", "convnext_t"]),
    ("seeds_swin", "Swin-T $\\times$ 2 seeds", ["swin_t", "swin_t"]),
    ("seeds_dinov2", "DINOv2-S $\\times$ 2 seeds", ["dinov2_s", "dinov2_s"]),
    ("three", "3 architectures, seed 0", ["convnext_t", "swin_t", "dinov2_s"]),
    ("three_s1", "3 architectures, seed 1", ["convnext_t", "swin_t", "dinov2_s"]),
    ("six", "6 fine-tuned", ["convnext_t", "swin_t", "dinov2_s"] * 2),
    ("three_tta", "3 architectures + TTA, seed 0", None),
    ("convnext_b_tta", "ConvNeXt-B + TTA, seed 0", None),
    ("dinov2_b_tta", "DINOv2-B + TTA, seed 0", None),
    ("two_convnext_b", "ConvNeXt-B $\\times$ 2 seeds", None),
    ("two_dinov2_b", "DINOv2-B $\\times$ 2 seeds", None),
    ("frozen", "7 frozen encoders", None),
    ("all", "6 fine-tuned + 7 frozen", None),
]
COMBINERS = [
    ("best_single", "Best single member"),
    ("uniform", "No class offset"),
    ("temperature_average", "Recalibrated average"),
    ("global_weights", "Learned weights"),
    ("classwise_weights", "Learned weights per class"),
    ("topk_accuracy", "Top-$k$ by accuracy"),
    ("caruana", "Caruana selection"),
    ("greedy_balanced", "Greedy forward (primary)"),
    ("stacking", "Stacking"),
]
EXTERNAL = [("isic2018_test", "ISIC 2018 test"), ("derm7pt", "Derm7pt"), ("ph2", "PH2"), ("pad_ufes", "PAD-UFES-20")]


def num(v: float, digits: int = 1, sign: bool = False) -> str:
    """fixed-point number for latex math mode, with no negative zero."""
    t = f"{v:.{digits}f}"
    if float(t) == 0:
        t = t.lstrip("-")
    elif sign and v > 0:
        t = "+" + t
    return t


def ci(est: float, lo: float, hi: float, scale: float = 1.0, digits: int = 1, sign: bool = False) -> str:
    return f"${num(scale * est, digits, sign)}$ \\ci{{{num(scale * lo, digits)}}}{{{num(scale * hi, digits)}}}"


def _write(name: str, body: str) -> None:
    PAPER.mkdir(parents=True, exist_ok=True)
    (PAPER / f"{name}.tex").write_text(body)


def cost(out) -> dict:
    """params (millions), multiply-accumulates per 224 px image (billions) and mean training minutes per fold, per architecture."""
    import torch
    from torch.utils.flop_counter import FlopCounterMode

    res = {}
    for arch in ARCHS:
        net, _, _ = members.make(arch, pretrained=False)
        with torch.no_grad(), FlopCounterMode(display=False) as fc:
            net(torch.zeros(1, 3, 224, 224))
        secs = [
            json.loads(open(f).read())["seconds"] for f in glob.glob(str(out / "train" / f"{arch}-s*-grouped" / "fold*" / "manifest.json"))
        ]
        res[arch] = {
            "params": sum(p.numel() for p in net.parameters()) / 1e6,
            "gmacs": fc.get_total_flops() / 2e9,
            "minutes": float(np.mean(secs)) / 60,
        }
    return res


def systems(out) -> None:
    t = pd.read_csv(out / "analysis" / "systems.csv").set_index(["system", "calibration", "metric"])
    lines = []
    for key, label, _ in ROWS:
        if key not in t.index.get_level_values(0):
            continue
        r = t.loc[key]

        def cell(m, scale, digits, r=r):
            v = r.loc[("temperature", m)]
            return ci(v.est, v.lo, v.hi, scale, digits)

        lines.append(
            f"{label} & {cell('bal_acc', 100, 1)} & {cell('bal_nll', 1, 3)} & {cell('ece', 100, 1)} & {cell('mel_sens95', 100, 1)} \\\\"
        )
        if key in ("dinov2_b_s1", "seeds_dinov2", "three_s1", "two_dinov2_b"):
            lines.append("\\midrule")
    _write("systems", "\n".join(lines) + "\n")


def combiners(out) -> None:
    p = pd.read_csv(out / "stats" / "paired.csv")
    p = p[(p["pool"] == "mixed") & (p.ref_method == "uniform_bias")].set_index(["method", "metric"])
    lines = []
    for key, label in COMBINERS:
        a, n = p.loc[(key, "bal_acc")], p.loc[(key, "bal_nll")]
        lines.append(
            f"{label} & {ci(a['diff'], a.lo, a.hi, 100, 1, True)} & {a.p_holm:.2f} & "
            f"{ci(n['diff'], n.lo, n.hi, 1, 3, True)} & {n.p_holm:.2f} \\\\"
        )
    _write("combiners", "\n".join(lines) + "\n")


CLINICAL = [
    ("three", "3 architectures"),
    ("six", "6 fine-tuned"),
    ("all", "6 fine-tuned + 7 frozen"),
    ("convnext_b", "ConvNeXt-B"),
    ("dinov2_b", "DINOv2-B"),
]
LADDER = [
    ("raw", "none"),
    ("T_plain", "member temperature, plain log loss"),
    ("T_balanced", "member temperature, balanced log loss"),
    ("Tb", "member temperature and class offset"),
    ("vector", "vector scaling"),
    ("matrix", "matrix scaling"),
]


def calibration(out) -> None:
    sh = pd.read_csv(out / "recalibration" / "shared_temperature.csv").set_index("pool")
    lad = pd.read_csv(out / "recalibration" / "ladder.csv").set_index(["pool", "calibrator"])
    pools = ["trio_s0", "fine_tuned", "mixed"]
    lines = []
    for key, label in LADDER[:1] + [("shared", "one shared temperature")] + LADDER[1:]:
        cells = []
        for pool in pools:
            if key == "shared":
                d = sh.loc[pool].D_shared_T
            else:
                d = lad.loc[(pool, key)].D
            raw = sh.loc[pool].D_raw
            cells.append(f"{d:.3f} & {'--' if key == 'raw' else f'{100 * (1 - d / raw):.0f}'}")
        lines.append(f"{label} & " + " & ".join(cells) + " \\\\")
    _write("calibration", "\n".join(lines) + "\n")


def clinical(out) -> None:
    op = pd.read_csv(out / "clinical" / "operating_points.csv").set_index(["set", "system", "metric"])
    cols = [
        ("isic2019_oof", "malignant_auroc", 3),
        ("isic2019_oof", "malignant_spec_at_sens95", 1),
        ("isic2019_oof", "mel_sens_at_spec95", 1),
        ("pad_ufes", "malignant_auroc", 3),
    ]
    lines = []
    for key, label in CLINICAL:
        cells = []
        for st, m, digits in cols:
            v = op.loc[(st, key, m)]
            scale = 1 if digits == 3 else 100
            cells.append(ci(v.est, v.lo, v.hi, scale, digits))
        lines.append(f"{label} & " + " & ".join(cells) + " \\\\")
    _write("clinical", "\n".join(lines) + "\n")


def subgroups(out) -> None:
    sg = pd.read_csv(out / "clinical" / "subgroups.csv")
    sg = sg[(sg.source == "isic2019_oof") & sg.reliable]
    keep = ["three", "six", "convnext_b", "dinov2_b"]
    lines = []
    for (factor, stratum), g in sg.groupby(["factor", "stratum"], sort=False):
        g = g.set_index("system")
        if not all(k in g.index for k in keep):
            continue
        cells = " & ".join(f"{100 * g.loc[k].est:.1f}" for k in keep)
        name = str(stratum).replace("_", " ").replace(">=", "$\\ge$").replace("<", "$<$")
        lines.append(f"{factor.replace('_', ' ')}: {name} & {int(g.iloc[0].n):,} & {cells} \\\\")
    _write("subgroups", "\n".join(lines) + "\n")


def external(out) -> None:
    e = pd.read_csv(out / "clinical" / "balanced_accuracy.csv").set_index(["system", "set"])
    keep = ["convnext_b", "convnext_b_s1", "dinov2_b", "dinov2_b_s1", "three", "three_s1", "six", "all"]
    names = dict((k, v) for k, v, _ in ROWS)
    lines = []
    for key in keep:
        if (key, EXTERNAL[0][0]) not in e.index:
            continue
        cells = " & ".join(ci(e.loc[(key, s)].est, e.loc[(key, s)].lo, e.loc[(key, s)].hi, 100, 1) for s, _ in EXTERNAL)
        lines.append(f"{names[key]} & {cells} \\\\")
    _write("external", "\n".join(lines) + "\n")


def leakage(out) -> None:
    lk = pd.read_csv(out / "stats" / "leakage.csv")
    lk = lk[lk.metric == "bal_acc"].set_index("pool")
    rows = [
        ("4 frozen encoders", "frozen4", "frozen4_lesion", "frozen4_image"),
        ("3 architectures", "trio_s0", None, "trio_s0_image"),
    ]
    lines = []
    for label, g, les, img in rows:
        grouped = lk.loc[g]
        cells = [ci(grouped.est, grouped.lo, grouped.hi, 100)]
        for k in (les, img):
            if k is None:
                cells.append("-- & --")
                continue
            r = lk.loc[k]
            cells.append(f"{100 * r.est:.1f} & ${num(100 * r['diff'], 1, True)}$ \\ci{{{num(100 * r.diff_lo)}}}{{{num(100 * r.diff_hi)}}}")
        lines.append(f"{label} & " + " & ".join(cells) + " \\\\")
    _write("leakage", "\n".join(lines) + "\n")


def attribution(out) -> None:
    im = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(str(out / "explain" / "fold*" / "images.parquet")))])
    loc = pd.read_csv(out / "analysis" / "localisation.csv")
    rnd = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(str(out / "explain" / "fold*" / "randomisation.parquet")))])
    pairs = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(str(out / "explain" / "fold*" / "pairs.parquet")))])
    loc["cam_ratio"] = loc.cam_energy / loc.area
    loc["ig_ratio"] = loc.ig_blur_energy / loc.area
    names = {"ft:convnext_t:s0": "ConvNeXt-T", "ft:swin_t:s0": "Swin-T", "ft:dinov2_s:s0": "DINOv2-S"}
    ig_path = out / "sanity" / "ig_randomisation.parquet"
    ig_rand = pd.read_parquet(ig_path) if ig_path.exists() else None
    lines = []
    for mid, label in names.items():
        g, lg, rg = im[im.member == mid], loc[loc.member == mid], rnd[rnd.member == mid]
        lines.append(
            f"{label} & {100 * g.ig_blur_completeness_error.median():.1f} & "
            f"{g.ig_blur_deletion.mean():.2f} & {g.cam_deletion.mean():.2f} & {g.deletion_random.mean():.2f} & "
            f"{g.ig_blur_insertion.mean():.2f} & {g.cam_insertion.mean():.2f} & {g.insertion_random.mean():.2f} & "
            f"{lg.ig_ratio.median():.2f} & {lg.cam_ratio.median():.2f} & "
            f"{'--' if ig_rand is None else '$' + num(ig_rand[ig_rand.member == mid].abs_all.mean(), 2) + '$'} & "
            f"${num(rg.spearman_all.mean(), 2)}$ \\\\"
        )
    agree = pairs[["cam_spearman", "ig_blur_spearman", "cam_iou", "ig_blur_iou"]].mean()
    store.save_json(PAPER / "agreement.json", {k: float(v) for k, v in agree.items()})
    _write("attribution", "\n".join(lines) + "\n")


def run(cfg, folds: list[int] | None = None) -> None:
    global PAPER
    PAPER = cfg.out / "tables" if cfg.is_smoke else config.ROOT / "paper" / "tables"
    out = cfg.out
    store.save_json(PAPER / "cost.json", cost(out))
    systems(out)
    combiners(out)
    external(out)
    calibration(out)
    clinical(out)
    subgroups(out)
    leakage(out)
    attribution(out)
    print(f"tables: written to {PAPER}")
