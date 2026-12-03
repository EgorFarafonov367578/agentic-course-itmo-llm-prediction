#!/usr/bin/env python3
"""Рисунки для разбора эволюции и презентации. Читает results/, пишет docs/figures/.

    python3 tools/make_figures.py            # все рисунки
    python3 tools/make_figures.py curves     # только один (имя функции без «fig_»)

Нужны numpy и matplotlib. Данные — агрегаты из results/analysis.json,
results/journal-*.json и results/curves/*.json; закрытые построчные данные не читаются.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUT = ROOT / "docs" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

INK = "#1f2933"
MUTED = "#6b7785"
GRID = "#d9e2ec"
BLUE = "#2f6fdb"
ORANGE = "#e07b1f"
GREEN = "#2f9e6e"
RED = "#d64545"
PURPLE = "#7a5af5"
GREY = "#b8c2cc"
YELLOW = "#f2c230"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 12,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 100,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.12,
    }
)

ANALYSIS = json.loads((RESULTS / "analysis.json").read_text(encoding="utf-8"))
JOURNALS = {
    c: json.loads((RESULTS / f"journal-{c}.json").read_text(encoding="utf-8")) for c in ("c1", "c2")
}
CURVES = {
    c: json.loads((RESULTS / "curves" / f"{c}-public.json").read_text(encoding="utf-8"))
    for c in ("c1", "c2")
}
BY_ID = {(c["campaign"], c["id"]): c for c in ANALYSIS["candidates"]}


def score_of(campaign: str, candidate_id: str, split: str):
    rec = BY_ID[(campaign, candidate_id)]
    return (rec.get(split) or {}).get("score")


def save(fig, name: str) -> None:
    fig.savefig(OUT / f"{name}.png", dpi=170)
    plt.close(fig)
    print("wrote", OUT / f"{name}.png")


def public_points(campaign: str) -> list[tuple[int, float, str]]:
    pts = []
    for m in JOURNALS[campaign]["measurements"]:
        if m["split"] == "public" and m["state"] == "succeeded" and m["score"] is not None:
            pts.append((m["proposal_count_at_finish"], m["score"], m["candidate_id"]))
    if campaign == "c2":  # контроль перенесён из c1 с тем же public-замером
        pts.append((1, score_of("c1", "d5-srckernel-lgb", "public"), "d5-srckernel-lgb"))
    return sorted(pts)


# --------------------------------------------------------------------------- кривые эволюции
def fig_curves() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.6), gridspec_kw={"width_ratios": [1, 1.1]})
    ax = axes[0]
    c1 = public_points("c1")
    ax.axvline(40, color=RED, lw=1.2, ls="--")
    ax.text(
        39.2,
        1.36,
        "лимит 40 не исчерпан:\nкампания остановлена\nкомандой человека",
        color=RED,
        ha="right",
        va="top",
        fontsize=9.5,
    )
    best, xs, ys = np.inf, [], []
    for x, y, _ in c1:
        for xv in range(len(xs) and int(xs[-1]) + 1 or 1, x + 1):
            xs.append(xv)
            ys.append(best if xv < x else min(best, y))
        best = min(best, y)
    xs.append(16)
    ys.append(best)
    ax.step(
        xs, ys, where="post", color=BLUE, lw=2.6, label="лучший score на public (кривая эволюции)"
    )
    ax.scatter(
        [p[0] for p in c1],
        [p[1] for p in c1],
        s=58,
        color=ORANGE,
        zorder=4,
        edgecolor="white",
        linewidth=0.9,
        label="замер кандидата на public",
    )
    notes = [
        ("baseline: глобальные квантили 1.479", 1, 1.479230, (2.0, 1.455)),
        ("b2: + источник по тексту 1.197", 4, 1.196767, (5.0, 1.25)),
        ("c1: + kNN по эмбеддингам 1.005", 4, 1.004578, (6.2, 1.07)),
        ("d3: бленд kNN + бустинг 0.889", 13, 0.888890, (17.0, 0.985)),
        ("d4: kNN-признаки в бустинге 0.865", 14, 0.864807, (17.0, 0.905)),
        ("d5: ядро источника 0.857 — победитель", 15, 0.857196, (16.4, 0.825)),
    ]
    for text, x, y, (tx, ty) in notes:
        ax.annotate(
            text,
            (x, y),
            xytext=(tx, ty),
            fontsize=9.5,
            va="center",
            arrowprops={"arrowstyle": "-", "color": MUTED, "lw": 0.9},
        )
    ax.set_xlim(0, 41)
    ax.set_ylim(0.80, 1.56)
    ax.set_xlabel("номер предложенного решения")
    ax.set_ylabel("score на public (minimize)")
    ax.set_title(
        f"Кампания c1: 15 решений из 40\nAUC кривой {CURVES['c1']['auc']:.2f} на горизонте 15",
        loc="left",
        fontsize=12,
    )
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.legend(loc="upper right", bbox_to_anchor=(1.0, 1.0), fontsize=9.5, frameon=False)

    c2 = public_points("c2")
    ax = axes[1]
    baseline = score_of("c1", "d5-srckernel-lgb", "public")
    best, xs, ys = np.inf, [], []
    for x, y, _ in c2:
        for xv in range(len(xs) and int(xs[-1]) + 1 or 1, x + 1):
            xs.append(xv)
            ys.append(min(best, y) if xv >= x else best)
        best = min(best, y)
    xs.append(20)
    ys.append(best)
    ax.step(xs, ys, where="post", color=BLUE, lw=2.6)
    ax.axhline(baseline, color=MUTED, lw=1, ls=":")
    ax.text(
        0.3,
        baseline + 0.0010,
        "контроль d5 (из c1): 0.8572",
        color=MUTED,
        va="bottom",
        fontsize=9.5,
    )
    for x, y, cid in c2:
        if cid != "d5-srckernel-lgb":
            ax.scatter([x], [y], s=58, color=ORANGE, zorder=4, edgecolor="white", linewidth=0.9)
    notes = [
        ("e1: 26 описателей kNN, 0.861", 4, 0.861086, (1.0, 0.8690)),
        ("e2b: 0.852", 5, 0.852117, (5.6, 0.8556)),
        ("e5: первый стек, 0.841", 10, 0.841060, (6.6, 0.8338)),
        ("e9: лексические соседи, 0.839", 14, 0.838798, (6.6, 0.8482)),
        ("e10: 0.836", 15, 0.835869, (15.3, 0.8434)),
        ("e13: 0.843 · e16: 0.8356", 20, 0.843397, (13.0, 0.8712)),
        ("e15: 0.8345 · e18: 0.8349 — различие в шуме", 20, 0.834947, (7.4, 0.8280)),
    ]
    for text, x, y, (tx, ty) in notes:
        ax.annotate(
            text,
            (x, y),
            xytext=(tx, ty),
            fontsize=9.5,
            va="center",
            arrowprops={"arrowstyle": "-", "color": MUTED, "lw": 0.9},
        )
    ax.annotate(
        "",
        xy=(20, 0.835584),
        xytext=(18.9, 0.8712),
        arrowprops={"arrowstyle": "-", "color": MUTED, "lw": 0.9},
    )
    ax.plot([10], [0.9048], marker="^", color=RED, markersize=11, clip_on=False)
    ax.annotate(
        "e6: 1.715 — дефект порядка\nпризнаков в solve.py (CV был 0.881)",
        (10, 0.9048),
        xytext=(10.6, 0.8885),
        fontsize=9.5,
        color=RED,
        va="center",
        arrowprops={"arrowstyle": "-", "color": RED, "lw": 1},
    )
    ax.set_xlim(0, 21)
    ax.set_ylim(0.822, 0.905)
    ax.set_xlabel("номер предложенного решения")
    ax.set_title(
        f"Кампания c2: 20 решений из 20, лимит исчерпан\nAUC кривой {CURVES['c2']['auc']:.2f} на горизонте 20",
        loc="left",
        fontsize=12,
    )
    ax.grid(axis="y", color=GRID, lw=0.8)
    fig.text(
        0.01,
        -0.05,
        "AUC считается от baseline своей кампании (c1 — глобальные квантили, c2 — контроль d5) "
        "и на своём горизонте, поэтому значения AUC между кампаниями не сравниваются.",
        fontsize=9.5,
        color=MUTED,
    )
    save(fig, "evolution-curves")


# --------------------------------------------------------------------------- лестница family-CV
def fig_ladder() -> None:
    """Все решения по семьям, слева c1, справа c2; строка = решение, столбец = family-CV,
    точки = замеры оценщиков. У c2 ширина та же, что у c1, поэтому различия 0.87–0.90 видны."""
    fam = {"s": MUTED, "b": BLUE, "c": GREEN, "d": ORANGE, "e": PURPLE}
    titles = {
        "c1": "Кампания c1: 16 решений, направления B · C · D",
        "c2": "Кампания c2: 21 решение, контроль d5 и направление E",
    }
    fig, axes = plt.subplots(
        1, 2, figsize=(14.5, 8.4), gridspec_kw={"width_ratios": [1, 1.12], "wspace": 0.42}
    )
    for ax, campaign in zip(axes, ("c1", "c2"), strict=False):
        rows = sorted(
            (
                c
                for c in ANALYSIS["candidates"]
                if c["campaign"] == campaign and c["family_cv"] is not None
            ),
            key=lambda c: c["family_cv"],
        )
        for i, c in enumerate(rows):
            ax.barh(
                i, c["family_cv"] - 0.25, left=0.25, color=fam[c["id"][0]], height=0.66, alpha=0.6
            )
            if c["public"] is not None:
                ax.scatter(
                    c["public"]["score"],
                    i,
                    s=44,
                    color=INK,
                    zorder=4,
                    edgecolor="white",
                    linewidth=0.6,
                )
            if c["private"] is not None:
                ax.scatter(
                    c["private"]["score"],
                    i,
                    s=72,
                    marker="D",
                    color=RED,
                    zorder=5,
                    edgecolor="white",
                    linewidth=0.6,
                )
        ax.set_yticks(np.arange(len(rows)))
        ax.set_yticklabels([f"#{c['proposal']:<2} {c['id']}" for c in rows], fontsize=10)
        for tick, c in zip(ax.get_yticklabels(), rows, strict=False):
            if c["private"] is not None:
                tick.set_fontweight("bold")
                tick.set_color(INK)
        ax.set_xlim(0.25, 1.60 if campaign == "c1" else 1.75)
        ax.set_ylim(-0.7, 20.7)  # один шаг строк в обеих панелях; у c1 сверху свободно
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.set_title(titles[campaign], loc="left", fontsize=12.5)
        ax.set_xlabel("score (minimize)", fontsize=11)
        ax.axvline(ANALYSIS["oracle"]["train"]["score"], color=MUTED, ls="--", lw=1)
    axes[1].text(
        0.96,
        20.0,
        f"пунктир — оракул по своим ответам: {ANALYSIS['oracle']['train']['score']:.3f}",
        fontsize=9.5,
        color=MUTED,
        va="center",
        ha="left",
    )
    axes[1].text(
        0.96,
        18.4,
        "лимит 40 в c1 не исчерпан: кампания\nостановлена командой человека после 15 решений",
        fontsize=9.5,
        color=MUTED,
        va="center",
        ha="left",
    )
    axes[1].text(
        0.96,
        15.6,
        "у e18: CV 0.873 → public 0.835 → private 0.855;\nразница финалистов видна только на private",
        fontsize=9.5,
        color=MUTED,
        va="center",
        ha="left",
    )
    e6 = BY_ID[("c2", "e6-lexknn-lgb")]
    row = [
        c["id"]
        for c in sorted(
            (
                c
                for c in ANALYSIS["candidates"]
                if c["campaign"] == "c2" and c["family_cv"] is not None
            ),
            key=lambda c: c["family_cv"],
        )
    ].index("e6-lexknn-lgb")
    axes[1].annotate(
        "e6: 1.715 — дефект\nпорядка признаков",
        (e6["public"]["score"], row),
        xytext=(-150, -46),
        textcoords="offset points",
        fontsize=9.5,
        color=RED,
        ha="left",
        arrowprops={"arrowstyle": "-", "color": RED, "lw": 1},
    )
    handles = [
        plt.Line2D([], [], marker="o", ls="", color=INK, markersize=7, label="public"),
        plt.Line2D([], [], marker="D", ls="", color=RED, markersize=7, label="private (финалисты)"),
        plt.Line2D(
            [], [], marker="s", ls="", color=INK, markersize=7, label="столбец: family-CV на train"
        ),
        plt.Line2D([], [], color=fam["b"], lw=8, alpha=0.7, label="B: таблицы и бустинг"),
        plt.Line2D([], [], color=fam["c"], lw=8, alpha=0.7, label="C: kNN по эмбеддингам"),
        plt.Line2D([], [], color=fam["d"], lw=8, alpha=0.7, label="D: гибриды и калибровка"),
        plt.Line2D([], [], color=fam["e"], lw=8, alpha=0.7, label="E: вторая кампания"),
    ]
    markers = axes[0].legend(
        handles=handles[:3],
        loc="upper left",
        fontsize=9.5,
        frameon=False,
        ncol=3,
        bbox_to_anchor=(0.0, 1.0),
    )
    axes[0].add_artist(markers)
    axes[0].legend(
        handles=handles[3:],
        loc="upper left",
        fontsize=9.5,
        frameon=False,
        ncol=2,
        bbox_to_anchor=(0.0, 0.845),
    )
    fig.suptitle(
        "Все решения двух кампаний: train-CV против public и private",
        x=0.01,
        ha="left",
        fontsize=14,
    )
    save(fig, "cv-ladder")


# --------------------------------------------------------------------------- переобучение и разложение
def fig_splits() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw={"width_ratios": [1, 1.25]})
    ax = axes[0]
    names = [
        ("s01-baseline", "c1", "baseline"),
        ("b5-lgbens", "c1", "b5 (c1)"),
        ("c3-knn-e5len", "c1", "c3 (c1)"),
        ("d4-knnfeat-lgb", "c1", "d4 (c1)"),
        ("d5-srckernel-lgb", "c2", "d5 — контроль"),
        ("e10-blende1e6-affi", "c2", "e10"),
        ("e15-e2e9-stack", "c2", "e15"),
        ("e18-e1e4e9-stack", "c2", "e18"),
    ]
    x = np.arange(len(names))
    w = 0.27
    for k, (split, color, label) in enumerate(
        (
            ("family_cv", BLUE, "train: честный family-CV"),
            ("public", ORANGE, "public"),
            ("private", GREEN, "private"),
        )
    ):
        vals = [
            BY_ID[(c, cid)]["family_cv"]
            if split == "family_cv"
            else BY_ID[(c, cid)][split]["score"]
            for cid, c, _ in names
        ]
        ax.bar(x + (k - 1) * w, vals, w, color=color, label=label)
        for xi, v in zip(x + (k - 1) * w, vals, strict=False):
            ax.text(xi, v + 0.012, f"{v:.3f}", ha="center", va="bottom", fontsize=8.2, rotation=90)
    ax.axhline(
        ANALYSIS["oracle"]["private"]["score"],
        color=MUTED,
        ls="--",
        lw=1,
        label=f"оракул по ответам строки: {ANALYSIS['oracle']['private']['score']:.3f}",
    )
    ax.set_xticks(x)
    ax.set_xticklabels([n[2] for n in names], rotation=28, ha="right", fontsize=9.5)
    ax.set_ylim(0, 1.66)
    ax.set_ylabel("score (minimize)")
    ax.set_title("Train → public → private: разрыва нет", loc="left", fontsize=12)
    ax.legend(frameon=False, fontsize=9.5, loc="upper right")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)

    ax = axes[1]
    order = [
        ("s01-baseline", "c1", "baseline"),
        ("c3-knn-e5len", "c1", "c3 (c1)"),
        ("b5-lgbens", "c1", "b5 (c1)"),
        ("d4-knnfeat-lgb", "c1", "d4 (c1)"),
        ("d5-srckernel-lgb", "c2", "d5 — контроль"),
        ("e10-blende1e6-affi", "c2", "e10"),
        ("e15-e2e9-stack", "c2", "e15"),
        ("e18-e1e4e9-stack", "c2", "e18"),
    ]
    labels = [n[2] for n in order] + ["оракул"]
    mae = [BY_ID[(c, cid)]["private"]["mae"] for cid, c, _ in order] + [
        ANALYSIS["oracle"]["private"]["mae"]
    ]
    lo = [BY_ID[(c, cid)]["private"]["pinball_lo"] for cid, c, _ in order] + [
        ANALYSIS["oracle"]["private"]["pinball_lo"]
    ]
    hi = [BY_ID[(c, cid)]["private"]["pinball_hi"] for cid, c, _ in order] + [
        ANALYSIS["oracle"]["private"]["pinball_hi"]
    ]
    x = np.arange(len(labels))
    ax.bar(x, mae, 0.62, color=BLUE, label="MAE точечного прогноза")
    ax.bar(x, lo, 0.62, bottom=mae, color=ORANGE, label="2·pinball нижней границы")
    ax.bar(
        x,
        hi,
        0.62,
        bottom=np.array(mae) + np.array(lo),
        color=PURPLE,
        label="2·pinball верхней границы",
    )
    for xi, a, b, c_ in zip(x, mae, lo, hi, strict=False):
        total = a + b + c_
        ax.text(
            xi,
            total + 0.012,
            f"{total:.3f}",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
        )
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=28, ha="right", fontsize=9.5)
    ax.set_ylim(0, 1.66)
    ax.set_title("Из чего состоит score на private", loc="left", fontsize=12)
    ax.legend(frameon=False, fontsize=9.5, loc="upper right")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    save(fig, "splits-and-decomposition")


# --------------------------------------------------------------------------- вклад компонентов
def fig_contrib() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.8), gridspec_kw={"width_ratios": [1.35, 1]})
    ax = axes[0]
    chain = [
        ("s01-baseline", "c1", "глобальные квантили"),
        ("b2-srcquantiles", "c1", "+ источник по тексту"),
        ("b3-lgbm-lsa", "c1", "+ бустинг по признакам"),
        ("d3-knn2-lgb-blend", "c1", "+ бленд с kNN"),
        ("d4-knnfeat-lgb", "c1", "+ kNN-признаки в бустинг"),
        ("d5-srckernel-lgb", "c2", "+ ядро источника"),
        ("e9-lexknn-lgb", "c2", "+ лексические соседи"),
        ("e10-blende1e6-affi", "c2", "+ бленд с богатым kNN"),
        ("e18-e1e4e9-stack", "c2", "стек трёх веток"),
    ]
    vals = [BY_ID[(c, cid)]["family_cv"] for cid, c, _ in chain]
    y = np.arange(len(chain))[::-1]
    ax.plot(vals, y, color=BLUE, lw=2.2, marker="o", markersize=9)
    for i in range(1, len(vals)):
        ax.text(
            max(vals[i - 1], vals[i]) + 0.035,
            (y[i] + y[i - 1]) / 2,
            f"{vals[i] - vals[i - 1]:+.3f}",
            ha="left",
            va="center",
            fontsize=10.5,
            color=GREEN,
            fontweight="bold",
        )
    for yi, v in zip(y, vals, strict=False):
        ax.text(v + 0.012, yi, f"{v:.4f}", ha="left", va="center", fontsize=10.5, fontweight="bold")
    ax.set_yticks(y)
    ax.set_yticklabels([f"{c[2]}" for c in chain], fontsize=10.5)
    ax.set_xlim(0.80, 1.60)
    ax.set_ylim(-0.6, len(chain) - 0.4)
    ax.set_xlabel("score: честный family-CV на train (minimize)")
    ax.set_title("Путь к решению: что дало каждый шаг", loc="left", fontsize=12)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)

    ax = axes[1]
    branches = [
        ("e1-richknn-lgb", "e1"),
        ("e4-allfeat-lgb", "e4"),
        ("e9-lexknn-lgb", "e9"),
        ("e18-e1e4e9-stack", "e18"),
    ]
    x = np.arange(len(branches))
    raw = [BY_ID[("c2", cid)]["family_cv_raw"] for cid, _ in branches]
    cal = [BY_ID[("c2", cid)]["family_cv"] for cid, _ in branches]
    ax.bar(x, raw, 0.6, color=GREY, label="до калибровки интервалов")
    ax.bar(x, cal, 0.6, color=BLUE, label="после калибровки")
    for xi, r, c_ in zip(x, raw, cal, strict=False):
        ax.text(xi, r + 0.0015, f"{r:.3f}", ha="center", va="bottom", fontsize=10)
        ax.text(
            xi,
            c_ - 0.0015,
            f"{c_:.3f}",
            ha="center",
            va="top",
            fontsize=10,
            fontweight="bold",
            color="white",
        )
    ax.set_xticks(x)
    ax.set_xticklabels([b[1] for b in branches], fontsize=11.5)
    ax.set_xlabel(
        "e1 — kNN-описатели · e4 — все признаки · e9 — e4 + лексика · e18 — стек трёх веток",
        fontsize=9.5,
    )
    ax.set_ylim(0.84, 0.965)
    ax.set_title("Ветки e18 по отдельности и вместе", loc="left", fontsize=12)
    ax.legend(frameon=False, fontsize=10, loc="upper right")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    save(fig, "contributions")


# --------------------------------------------------------------------------- где выигрывает e18
def fig_private_breakdown() -> None:
    bd = ANALYSIS["private_breakdown"]
    fig, axes = plt.subplots(
        1, 2, figsize=(14, 5.8), gridspec_kw={"width_ratios": [1, 1.25], "wspace": 0.42}
    )
    keys = ["s01-baseline", "d5-srckernel-lgb", "e18-e1e4e9-stack"]
    colors = [GREY, ORANGE, BLUE]
    names = ["baseline", "d5 (контроль)", "e18"]
    pretty = {"DollyDataset": "Dolly", "Mbpp": "MBPP", "BigCodeBench": "BigCodeBench"}
    ax = axes[0]
    sources = sorted(bd["source"], key=lambda s: -bd["source"][s]["e18-e1e4e9-stack"])
    x = np.arange(len(sources))
    w = 0.27
    for k, key in enumerate(keys):
        vals = [bd["source"][s][key] for s in sources]
        ax.bar(x + (k - 1) * w, vals, w, color=colors[k], label=names[k])
        if k == 0:
            for xi, v in zip(x + (k - 1) * w, vals, strict=False):
                ax.text(xi, v + 0.02, f"{v:.2f}", ha="center", fontsize=10)
    for xi, s in zip(x, sources, strict=False):
        delta = bd["source"][s]["e18-e1e4e9-stack"] - bd["source"][s]["d5-srckernel-lgb"]
        ax.text(
            xi + w,
            0.05,
            f"{delta:+.3f}",
            ha="center",
            fontsize=9.5,
            color="white",
            fontweight="bold",
            rotation=90,
            va="bottom",
        )
    ax.set_xticks(x)
    ax.set_xticklabels([pretty.get(s, s) for s in sources], fontsize=10.5, rotation=22, ha="right")
    ax.tick_params(axis="x", pad=4)
    ax.set_ylim(0, 2.4)
    ax.set_ylabel("score на private (minimize)")
    ax.set_title(
        "Private по источникам запроса (7 источников, 2.5–5.2 тыс. строк)\nв синем столбце — изменение e18 − d5",
        loc="left",
        fontsize=11.5,
    )
    ax.legend(frameon=False, fontsize=10, loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=1)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)

    ax = axes[1]
    models = sorted(bd["model"], key=lambda m: bd["model"][m]["e18-e1e4e9-stack"])
    y = np.arange(len(models))
    h = 0.27
    for k, key in enumerate(keys):
        vals = [bd["model"][m][key] for m in models]
        ax.barh(y + (1 - k) * h, vals, h, color=colors[k], label=names[k])
        if k != 1:
            for yi, v in zip(y + (1 - k) * h, vals, strict=False):
                ax.text(v + 0.015, yi, f"{v:.2f}", va="center", fontsize=9.5)
    ax.set_yticks(y)
    ax.set_yticklabels([m.split("/")[-1].replace("-Instruct", "") for m in models], fontsize=10)
    ax.set_xlim(0, 2.35)
    ax.set_xlabel("score на private (minimize)")
    ax.set_title("Private по моделям (сверху — самые трудные)", loc="left", fontsize=12)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    save(fig, "private-breakdown")


# =========================================================================== схемы
def _canvas(w_in: float = 13.5, h_in: float = 7.6):
    fig = plt.figure(figsize=(w_in, h_in))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100 * h_in / w_in)
    ax.axis("off")
    return fig, ax


def _box(
    ax,
    x,
    y,
    w,
    h,
    title,
    body="",
    fc="#ffffff",
    ec=INK,
    lw=1.3,
    title_size=11,
    body_size=9.5,
    tc=INK,
):
    ax.add_patch(
        FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.25,rounding_size=1.0", fc=fc, ec=ec, lw=lw, zorder=2
        )
    )
    if body:
        ax.text(
            x + w / 2,
            y + h - 1.3,
            title,
            ha="center",
            va="top",
            fontsize=title_size,
            fontweight="bold",
            color=tc,
            zorder=3,
        )
        ax.text(
            x + w / 2,
            y + h - 4.2,
            body,
            ha="center",
            va="top",
            fontsize=body_size,
            color=INK,
            zorder=3,
            linespacing=1.3,
        )
    else:
        ax.text(
            x + w / 2,
            y + h / 2,
            title,
            ha="center",
            va="center",
            fontsize=title_size,
            fontweight="bold",
            color=tc,
            zorder=3,
        )


def _arrow(
    ax,
    start,
    end,
    label="",
    dashed=False,
    color=INK,
    both=False,
    label_dx=0.0,
    label_dy=0.8,
    fs=9,
    ha="center",
    lw=1.4,
    rad=0.0,
):
    style = "<|-|>" if both else "-|>"
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle=style,
            mutation_scale=14,
            color=color,
            lw=lw,
            linestyle="--" if dashed else "-",
            zorder=4,
            connectionstyle=f"arc3,rad={rad}",
            shrinkA=0,
            shrinkB=0,
        )
    )
    if label:
        ax.text(
            (start[0] + end[0]) / 2 + label_dx,
            (start[1] + end[1]) / 2 + label_dy,
            label,
            ha=ha,
            va="center",
            fontsize=fs,
            color=color,
            zorder=5,
            bbox={"fc": "white", "ec": "none", "pad": 0.6},
        )


def _elbow(ax, points, dashed=False, color=INK, head=True):
    xs, ys = zip(*points[:-1], strict=False)
    ax.plot(
        xs + (points[-1][0],),
        ys + (points[-1][1],),
        color=color,
        lw=1.4,
        linestyle="--" if dashed else "-",
        zorder=1,
        solid_capstyle="round",
    )
    if head:
        ax.add_patch(
            FancyArrowPatch(
                points[-2],
                points[-1],
                arrowstyle="-|>",
                mutation_scale=14,
                color=color,
                lw=1.4,
                linestyle="--" if dashed else "-",
                zorder=1,
                shrinkA=0,
                shrinkB=0,
            )
        )


def fig_arena() -> None:
    fig, ax = _canvas(13.5, 7.8)
    ax.text(
        1.5, 58.6, "Как устроена арена в этом проекте", fontsize=15, fontweight="bold", va="top"
    )
    _box(
        ax,
        2,
        45,
        22,
        9,
        "Пользователь = оператор",
        "задача + метрика; команда «старт» / «стоп»;\nтокены; private видит только он",
        fc="#eef3fb",
        body_size=8.4,
    )
    _box(
        ax,
        2,
        30,
        22,
        10,
        "Train-сервис :18990",
        "train целиком: строки, эталоны,\nзамеры по батчам, трейсы",
        fc="#ffffff",
        body_size=9,
    )
    _box(
        ax,
        2,
        4,
        22,
        17,
        "Исследователи (LLM)",
        "в c1 — три параллельных агента\nв своих worktree (B, C, D),\n"
        "в c2 — один; цикл «гипотеза →\nизменение → family-CV на train»",
        fc="#e9f5ef",
        body_size=9,
    )
    _box(
        ax,
        29,
        45,
        26,
        9,
        "Агент подготовки",
        "метрика с тестами, данные, split\nпо семействам, условия кампании",
        fc="#fdf1e3",
        body_size=9,
    )
    _box(
        ax,
        60,
        45,
        30,
        9,
        "Замороженный пакет",
        "score.py · aggregate.py · lock\ntrain 83 813 · public 27 905 · private 27 906 строк",
        fc="#fdf1e3",
        body_size=8.6,
    )
    _box(
        ax,
        29,
        26,
        26,
        13,
        "Оркестратор (LLM-сессия)",
        "план и направления поиска,\nследит за лимитом решений,\n"
        "public-замеры, ревью,\nотбор K финалистов",
        fc="#e9f5ef",
        body_size=9,
    )
    _box(
        ax,
        29,
        4,
        24,
        13,
        "Журнал search.sqlite3",
        "гипотеза, родители, снимок,\ndigest; все замеры, включая\nнеудачные; кривая и AUC",
        fc="#f4f5f7",
        body_size=9,
    )
    _box(
        ax,
        60,
        26,
        30,
        13,
        "Public-оценщик :18992",
        "60 батчей → на каждый новый\nконтейнер runner → score.py →\naggregate.py → одно число",
        fc="#ffffff",
        body_size=9,
    )
    _box(
        ax,
        60,
        4,
        30,
        16,
        "Private-оценщик :18993",
        "одна серия на K = 5 финалистов\n(снимки из журнала), та же\nметрика и те же контейнеры",
        fc="#fbeaea",
        ec=RED,
        tc=RED,
        body_size=9,
    )
    _arrow(ax, (24, 49.5), (29, 49.5))
    ax.text(26.5, 51.9, "задача,\nметрика", ha="center", va="bottom", fontsize=7.8, linespacing=1.1)
    _arrow(ax, (55, 49.5), (60, 49.5))
    _arrow(ax, (42, 45), (42, 39))
    ax.text(43.3, 42, "условия кампании", ha="left", va="center", fontsize=8.5)
    _arrow(ax, (24, 46.5), (29, 37.5), color=BLUE)
    _arrow(ax, (13, 30), (13, 21), both=True)
    ax.text(13, 25.5, "train: данные, эталоны, трейсы", ha="center", va="center", fontsize=8.5)
    _arrow(ax, (24, 14), (29, 14))
    ax.text(26.5, 15.0, "propose", ha="center", va="bottom", fontsize=8)
    _arrow(ax, (42, 26), (42, 17))
    ax.text(40.8, 22.3, "begin · замеры", ha="right", va="center", fontsize=8.5)
    _arrow(ax, (29, 29), (24, 21.5), both=True)
    ax.text(
        27.0,
        34.3,
        "направления ↓\nкандидаты ↑",
        ha="center",
        va="center",
        fontsize=7.8,
        linespacing=1.1,
    )
    _arrow(ax, (55, 32.5), (60, 32.5), both=True)
    ax.text(57.5, 35.6, "снимок →\n← число", ha="center", va="bottom", fontsize=8, linespacing=1.1)
    _elbow(ax, [(50, 26), (50, 22.8), (57.2, 22.8), (57.2, 10), (60, 10)])
    ax.text(
        43,
        19.0,
        "finalize: K финалистов из снимков журнала",
        ha="center",
        va="center",
        fontsize=8.5,
    )
    _arrow(ax, (70, 45), (70, 39))
    ax.text(71.3, 42, "score.py · aggregate.py", ha="left", va="center", fontsize=8.5)
    _arrow(ax, (90, 12), (92.4, 12), dashed=True, color=RED)
    ax.text(
        95.0,
        12,
        "private-score → только оператору",
        ha="center",
        va="center",
        fontsize=9,
        color=RED,
        rotation=90,
        fontweight="bold",
    )
    ax.text(
        2,
        1.0,
        "Изоляция: контейнер runner без сети, 4 CPU, 4 ГБ, 120 с на батч; токены — только у оператора; "
        "исследователь не читает public/private и state.",
        fontsize=8.5,
        color=MUTED,
        va="bottom",
    )
    save(fig, "arena-architecture")


def fig_protocol() -> None:
    fig, ax = _canvas(13.5, 8.0)
    actors = [
        "Исследователь",
        "Оркестратор",
        "Журнал",
        "Public-оценщик",
        "Runner-контейнеры\n(по одному на батч)",
    ]
    xs = [10, 30, 50, 70, 90]
    colors = [GREEN, BLUE, MUTED, ORANGE, PURPLE]
    top = 56
    ax.text(
        1.5,
        top + 2.4,
        "Один кандидат от propose до public-score: кто с кем обменивается данными",
        fontsize=15,
        fontweight="bold",
        va="top",
    )
    for x, name, c in zip(xs, actors, colors, strict=False):
        ax.add_patch(
            FancyBboxPatch(
                (x - 9.2, top - 4.6),
                18.4,
                4.6,
                boxstyle="round,pad=0.2,rounding_size=0.8",
                fc=c,
                ec="none",
                zorder=3,
            )
        )
        ax.text(
            x,
            top - 2.3,
            name,
            ha="center",
            va="center",
            fontsize=10,
            fontweight="bold",
            color="white",
            zorder=4,
        )
        ax.plot([x, x], [4, top - 4.6], color=GREY, lw=1, ls="--", zorder=1)
    steps = [
        (
            0,
            2,
            False,
            "1. propose — гипотеза, изменение, родители, снимок файлов; журнал выдаёт digest и номер решения",
        ),
        (1, 2, False, "2. begin — замер регистрируется в журнале в момент отправки, до результата"),
        (
            1,
            3,
            False,
            "3. pack + submit — снимок кандидата и токен оператора; оценка получает свой id",
        ),
        (3, 4, False, "4. на каждый из 60 батчей — новый контейнер: без сети, 4 CPU, 4 ГБ, 120 с"),
        (4, 3, True, "5. ответ батча: {id: {pred, lo, hi}} — числа в токенах для каждой строки"),
        (3, 3, False, "6. score.py (эталон + ответ) → по батчу только сумма потерь и число строк"),
        (3, 3, False, "7. aggregate.py: Σ потерь / Σ строк по всем батчам = одно число"),
        (
            3,
            1,
            True,
            "8. wait → одно число; finish --score пишет замер в журнал: score, время, номер решения",
        ),
        (1, 0, True, "9. исследователь получает только это число — ни строк, ни эталонов"),
        (
            1,
            2,
            False,
            "10. после лимита или команды «стоп»: finalize → ровно K финалистов из снимков → private-серия",
        ),
    ]
    y = top - 8.2
    for a, b, dashed, text in steps:
        if a == b:
            xa = xs[a]
            ax.plot([xa, xa + 6.5, xa + 6.5], [y, y, y - 1.5], color=INK, lw=1.3, zorder=4)
            ax.add_patch(
                FancyArrowPatch(
                    (xa + 6.5, y - 1.5),
                    (xa, y - 1.5),
                    arrowstyle="-|>",
                    mutation_scale=13,
                    color=INK,
                    lw=1.3,
                    zorder=4,
                    shrinkA=0,
                    shrinkB=0,
                )
            )
            ax.text(xa - 1.0, y - 0.75, text, ha="right", va="center", fontsize=9.2)
        else:
            _arrow(ax, (xs[a], y), (xs[b], y), dashed=dashed, lw=1.4)
            ax.text(min(xs[a], xs[b]) + 1.0, y + 1.0, text, ha="left", va="bottom", fontsize=9.2)
        y -= 4.55
    ax.text(
        1.5,
        1.0,
        "Шаги 1–9 повторяются для каждого решения; шаг 10 выполняется один раз. Private идёт тем же "
        "пути (3–8), но токен и результаты — только у оператора.",
        fontsize=9,
        color=MUTED,
        va="bottom",
    )
    save(fig, "protocol-scenario")


def fig_pipeline() -> None:
    fig, ax = _canvas(13.5, 7.8)
    ax.text(
        1.5,
        57.4,
        "Как итоговое решение e18 получает pred / lo / hi для одной строки",
        fontsize=15,
        fontweight="bold",
        va="top",
    )
    _box(
        ax,
        2,
        49.5,
        96,
        5.2,
        "вход: текст запроса · имя модели (13) · input_tokens   →   выход: pred, lo, hi в токенах",
        fc="#eef3fb",
        title_size=10.5,
    )
    _box(
        ax,
        2,
        37.5,
        30,
        9.5,
        "Признаки текста — 62",
        "длина, слова, строки, цифры,\nмаркеры кода, префиксы",
        fc="#ffffff",
    )
    _box(
        ax,
        35,
        37.5,
        30,
        9.5,
        "TF-IDF → две вещи",
        "LR-классификатор источника: 7 вероятностей\n(источник в входе нет — он "
        "предсказывается;\nOOF-accuracy 0.91) · SVD-100 = лексика",
        fc="#ffffff",
        body_size=8.6,
    )
    _box(
        ax,
        68,
        37.5,
        30,
        9.5,
        "Эмбеддинги запроса",
        "bge-small + e5-small, 256 токенов → 768-d\n(семантика) · PCA-64",
        fc="#ffffff",
    )
    _arrow(ax, (17, 49.5), (17, 47), both=False)
    _arrow(ax, (50, 49.5), (50, 47))
    _arrow(ax, (83, 49.5), (83, 47))
    _box(
        ax,
        35,
        26.5,
        63,
        8.5,
        "Взвешенный kNN по той же модели",
        "топ-50 по косинусу среди train-пар этой модели; вес соседа = "
        "exp(Δs / 0.1) · exp(−|Δlog tokens| / 0.5) · p(источник соседа)^0.4;\nкаждый сосед вносит свои записанные ответы "
        "(5–30 длин) с весом w / k",
        fc="#e9f5ef",
        body_size=8.6,
    )
    _arrow(ax, (50, 37.5), (50, 35))
    _arrow(ax, (83, 37.5), (83, 35))
    _box(
        ax,
        35,
        16.5,
        63,
        8.5,
        "Описатели окрестности",
        "6 свёрток (взвешенные квантили 0.1 / 0.5 / 0.9, близость, вес) + 26 "
        "статистик распределения\n(моменты, 7 квантилей, доли ниже порогов) — в семантическом и в лексическом "
        "пространствах",
        fc="#ffffff",
        body_size=8.6,
    )
    _arrow(ax, (66.5, 26.5), (66.5, 25))
    _box(
        ax,
        2,
        5.5,
        96,
        9.5,
        "Три ветки квантильного LightGBM (α = 0.1 / 0.5 / 0.9) → стек → калибровка",
        "e1: 108 признаков · e4: 278 · e9: 304 → три тройки (lo, pred, hi) в log1p →\nвеса-симплекс по «источник × "
        "терциль длины» (в среднем 0.37 / 0.20 / 0.42) → аффинная калибровка lo и hi по таблицам «источник × терциль»",
        fc="#eef3fb",
        body_size=8.8,
    )
    _arrow(ax, (66.5, 16.5), (66.5, 15))
    _elbow(ax, [(17, 37.5), (17, 15)], head=False)
    _arrow(ax, (17, 15.6), (17, 15), lw=1.4)
    save(fig, "solution-pipeline")


def _tree(
    campaign: str, pos: dict, lanes: dict, highlight: set, origin: list, name: str, title: str
) -> None:
    fig = plt.figure(figsize=(13.5, 8.0))
    ax = fig.add_axes([0.02, 0.33, 0.96, 0.62])
    cands = {c["id"]: c for c in ANALYSIS["candidates"] if c["campaign"] == campaign}
    color = {"s": MUTED, "b": BLUE, "c": GREEN, "d": ORANGE, "e": PURPLE}
    for parent, child in origin:
        (px, pl), (x, py) = pos[parent], pos[child]
        ax.annotate(
            "",
            xy=(x, py),
            xytext=(px, pl),
            arrowprops={
                "arrowstyle": "-|>",
                "color": RED,
                "lw": 1.6,
                "ls": ":",
                "shrinkA": 14,
                "shrinkB": 14,
            },
        )
    for cid, c in cands.items():
        x, lane = pos[cid]
        for parent in c["parents"]:
            if parent not in pos:
                continue
            px, pl = pos[parent]
            on = cid in highlight and parent in highlight
            ax.annotate(
                "",
                xy=(x, lane),
                xytext=(px, pl),
                arrowprops={
                    "arrowstyle": "-|>",
                    "color": RED if on else GREY,
                    "lw": 2.2 if on else 1.2,
                    "shrinkA": 15,
                    "shrinkB": 15,
                    "mutation_scale": 12,
                },
            )
    for cid, c in cands.items():
        x, lane = pos[cid]
        pub = (c.get("public") or {}).get("score")
        priv = (c.get("private") or {}).get("score")
        code = cid.split("-")[0]
        final = priv is not None
        measured = pub is not None or priv is not None
        ax.scatter(
            [x],
            [lane],
            s=640,
            color="white" if final else color[cid[0]],
            edgecolor=RED if final else INK,
            linewidth=2.6 if final else 1.1,
            zorder=3,
            alpha=1.0 if measured else 0.45,
        )
        ax.text(
            x,
            lane,
            code,
            ha="center",
            va="center",
            fontsize=10,
            fontweight="bold",
            color=RED if final else "white",
            zorder=4,
        )
    for lane, label in lanes.items():
        ax.text(
            max(p[0] for p in pos.values()) + 1.3,
            lane,
            label,
            ha="left",
            va="center",
            fontsize=10,
            color=INK,
        )
    ax.set_xlim(0, max(p[0] for p in pos.values()) + 12)
    ax.set_ylim(-0.7, 2.65)
    ax.axis("off")
    ax.set_title(title, loc="left", fontsize=14, fontweight="bold")
    handles = [
        plt.Line2D(
            [],
            [],
            marker="o",
            ls="",
            markerfacecolor="white",
            markeredgecolor=RED,
            markersize=12,
            markeredgewidth=2.4,
            label="финалист (измерен на private)",
        ),
        plt.Line2D([], [], color=RED, lw=2.2, label="родословная победителя"),
        plt.Line2D([], [], color=GREY, lw=1.2, label="родословная остальных"),
        plt.Line2D([], [], color=RED, lw=1.5, ls=":", label="происхождение из c1"),
        plt.Line2D(
            [],
            [],
            marker="o",
            ls="",
            markerfacecolor=GREY,
            alpha=0.45,
            markersize=11,
            label="бледный — не измерялся на public",
        ),
    ]
    ax.legend(
        handles=handles,
        loc="lower left",
        bbox_to_anchor=(0.0, -0.02),
        fontsize=9,
        frameon=False,
        ncol=5,
    )
    table = fig.add_axes([0.02, 0.01, 0.96, 0.30])
    table.axis("off")
    ordered = sorted(cands.values(), key=lambda c: c["proposal"])
    ncol = 3
    per = -(-len(ordered) // ncol)
    for i, c in enumerate(ordered):
        col, row = divmod(i, per)
        pub = (c.get("public") or {}).get("score")
        priv = (c.get("private") or {}).get("score")
        parts = []
        if pub is not None:
            parts.append(f"public {pub:.4f}")
        if priv is not None:
            parts.append(f"private {priv:.4f}")
        rest = " · ".join(parts)
        table.text(
            col / ncol,
            1 - row / per,
            f"{c['id']}  ·  CV {c['family_cv']:.4f}" + (f"  ·  {rest}" if rest else ""),
            fontsize=9.3,
            transform=table.transAxes,
            va="top",
            color=INK,
        )
    table.text(
        0,
        -0.06,
        "CV — честный family-CV на train; public и private — замеры оценщика. "
        "У контроля d5 в c2 те же замеры, что в c1 (digest совпадает).",
        fontsize=8.6,
        color=MUTED,
        transform=table.transAxes,
        va="top",
    )
    save(fig, name)


def fig_tree_c1() -> None:
    pos = {
        "s01-baseline": (1, 1),
        "b1-modelquantiles": (2, 1),
        "b2-srcquantiles": (3, 1),
        "b3-lgbm-lsa": (6, 1),
        "b4-srclambda": (7, 1),
        "b5-lgbens": (10, 1),
        "c1-knn-minilm": (4, 0),
        "c2-knn-e5": (5, 0),
        "c3-knn-e5len": (8, 0),
        "c4-knn-ens3len": (9, 0),
        "d1-knn-lambda": (11, 2),
        "d2-knn-lgb-blend": (12, 2),
        "d3-knn2-lgb-blend": (13, 2),
        "d4-knnfeat-lgb": (14, 2),
        "d5-srckernel-lgb": (15, 2),
    }
    lanes = {0: "C — kNN по эмбеддингам", 1: "B — таблицы и бустинг", 2: "D — гибриды и калибровка"}
    _tree(
        "c1",
        pos,
        lanes,
        {
            "s01-baseline",
            "b1-modelquantiles",
            "b2-srcquantiles",
            "b3-lgbm-lsa",
            "c1-knn-minilm",
            "c2-knn-e5",
            "c3-knn-e5len",
            "c4-knn-ens3len",
            "d3-knn2-lgb-blend",
            "d4-knnfeat-lgb",
            "d5-srckernel-lgb",
        },
        [],
        "genealogy-c1",
        "Родословная c1: 15 решений, три параллельных направления, победитель d5",
    )


def fig_tree_c2() -> None:
    pos = {
        "d5-srckernel-lgb": (1, 1),
        "e1-richknn-lgb": (2, 0),
        "e2-dense-text-lgb": (3, 0),
        "e2b-dense-text-lgb": (5, 0),
        "e4-allfeat-lgb": (6, 0),
        "e6-lexknn-lgb": (8, 0),
        "e9-lexknn-lgb": (11, 0),
        "e3-hetero-blend": (4, 1),
        "e5-stack-affi": (7, 1),
        "e7-blende1e6-affi": (9, 1),
        "e8-stack2-affi": (10, 1),
        "e10-blende1e6-affi": (12, 1),
        "e11-stack2-affi": (13, 1),
        "e13-lite-stack": (14, 1),
        "e14-e2b-cal5": (15, 1),
        "e15-e2e9-stack": (16, 2),
        "e16-e4e9-stack": (17, 2),
        "e17-e2e4e9-stack": (18, 2),
        "e18-e1e4e9-stack": (19, 2),
        "e19-e4e9knn-stack": (20, 2),
    }
    lanes = {
        0: "ветки: по одной модели на ветку",
        1: "бленды и первые стеки",
        2: "стеки двух-трёх веток",
    }
    _tree(
        "c2",
        pos,
        lanes,
        {
            "e1-richknn-lgb",
            "e2b-dense-text-lgb",
            "e4-allfeat-lgb",
            "e6-lexknn-lgb",
            "e9-lexknn-lgb",
            "e18-e1e4e9-stack",
            "d5-srckernel-lgb",
        },
        [("d5-srckernel-lgb", "e1-richknn-lgb"), ("d5-srckernel-lgb", "e2-dense-text-lgb")],
        "genealogy-c2",
        "Родословная c2: 20 решений от контроля d5 (из c1) до победителя e18",
    )


if __name__ == "__main__":
    wanted = sys.argv[1:] or [
        "curves",
        "ladder",
        "splits",
        "contrib",
        "private_breakdown",
        "arena",
        "protocol",
        "pipeline",
        "tree_c1",
        "tree_c2",
    ]
    for name in wanted:
        globals()[f"fig_{name}"]()
