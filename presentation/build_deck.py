#!/usr/bin/env python3
"""Презентация защиты AR-09: 16:9, русский язык, 15 слайдов.

Запуск из любого каталога (нужны uv и рисунки из docs/figures/):

    uv run --no-project --with python-pptx --with pillow python presentation/build_deck.py

Числа читаются из results/analysis.json и results/scores.csv, поэтому слайды не разойдутся
с разбором. Пишет presentation/ar09-defense.pptx; заметки докладчика — в notes каждого слайда,
план по времени и ответы на вопросы — в docs/talk.md.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "docs" / "figures"
OUT = Path(__file__).resolve().parent / "ar09-defense.pptx"

W, H, M = 13.333, 7.5, 0.5
FONT, MONO = "Arial", "Consolas"
BG = "FFFFFF"
INK = "1F2933"
MUTED = "6B7785"
RULE = "D9E2EC"
PRIMARY = "2F6FDB"
ACCENT = "E07B1F"
GREEN = "2F9E6E"
GREY = "B8C2CC"
SOFT = "EEF3FC"  # светлый оттенок основного цвета
LIGHT = "C9D3DD"  # подписи на тёмном фоне
BASELINE = "s01-baseline"
CONTROL = "d5-srckernel-lgb"
E18 = "e18-e1e4e9-stack"
E15 = "e15-e2e9-stack"
E1 = "e1-richknn-lgb"
B5 = "b5-lgbens"
C3 = "c3-knn-e5len"
D4 = "d4-knnfeat-lgb"


def rgb(hex_color: str) -> RGBColor:
    return RGBColor.from_string(hex_color)


def ru(value: float, digits: int = 4) -> str:
    return f"{value:.{digits}f}".replace("-", "\u2212").replace(".", ",")


def ci(pair: dict, digits: int = 4) -> str:
    lo, hi = pair["a_minus_b"]["ci95"]
    return f"{ru(lo, digits)}…{ru(hi, digits)}"


prs = Presentation()
prs.slide_width, prs.slide_height = Inches(W), Inches(H)

A = json.loads((ROOT / "results" / "analysis.json").read_text(encoding="utf-8"))
BY_ID = {c["id"]: c for c in A["candidates"]}
CV = {r["id"]: r for r in csv.DictReader((ROOT / "results" / "scores.csv").open(encoding="utf-8"))}
PAIRS = {(p["split"], p["a"], p["b"]): p for p in A["paired_bootstrap"]}


def score(candidate_id: str, split: str, digits: int = 4) -> str:
    return ru(BY_ID[candidate_id][split]["score"], digits)


def family_cv(candidate_id: str, digits: int = 4) -> str:
    return ru(float(BY_ID[candidate_id]["family_cv"]), digits)


def new_slide(dark: bool = False, number: int | None = None, source: str = ""):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = rgb(INK if dark else BG)
    if source:
        text(slide, M, H - 0.5, W - 2 * M - 1.2, 0.3, source, size=12, color=MUTED)
    if number is not None:
        text(
            slide,
            W - M - 1.2,
            H - 0.5,
            1.2,
            0.3,
            f"{number} / 15",
            size=12,
            color=MUTED,
            align=PP_ALIGN.RIGHT,
        )
    return slide


def text(
    slide,
    x,
    y,
    w,
    h,
    content,
    size=18,
    bold=False,
    color=INK,
    align=PP_ALIGN.LEFT,
    anchor=MSO_ANCHOR.TOP,
    font=FONT,
    spacing=0,
):
    """content — строка, список абзацев или список абзацев из бегов [(текст, {style})]."""
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = anchor
    paragraphs = content if isinstance(content, list) else [content]
    for i, paragraph in enumerate(paragraphs):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.space_after = Pt(spacing)
        runs = paragraph if isinstance(paragraph, list) else [(paragraph, {})]
        for chunk, style in runs:
            r = p.add_run()
            r.text = chunk
            f = r.font
            f.name = style.get("font", font)
            f.size = Pt(style.get("size", size))
            f.bold = style.get("bold", bold)
            f.color.rgb = rgb(style.get("color", color))
    return box


def title(slide, value: str, sub: str = "") -> None:
    text(slide, M, 0.42, W - 2 * M, 0.75, value, size=28, bold=True)
    if sub:
        text(slide, M, 1.12, W - 2 * M, 0.4, sub, size=16, color=MUTED)


def rule(slide, x, y, w, color=RULE) -> None:
    line = slide.shapes.add_connector(
        MSO_CONNECTOR.STRAIGHT, Inches(x), Inches(y), Inches(x + w), Inches(y)
    )
    line.line.color.rgb = rgb(color)
    line.line.width = Pt(0.75)


def picture(slide, name: str, x, y, max_w, max_h) -> tuple[float, float]:
    pic = slide.shapes.add_picture(str(FIG / name), Inches(x), Inches(y))
    ratio = pic.height / pic.width
    w = max_w
    h = w * ratio
    if h > max_h:
        h, w = max_h, max_h / ratio
    pic.width, pic.height = Inches(w), Inches(h)
    return w, h


def stat(
    slide,
    x,
    y,
    w,
    number,
    label,
    color=ACCENT,
    size=64,
    label_size=16,
    dark=False,
    label_height=0.8,
) -> float:
    text(slide, x, y, w, size / 72 * 1.3, number, size=size, bold=True, color=color)
    text(
        slide,
        x,
        y + size / 72 * 1.18,
        w,
        label_height,
        label,
        size=label_size,
        color=LIGHT if dark else MUTED,
    )
    return size / 72 * 1.18 + label_height


def rows(
    slide,
    x,
    y,
    w,
    items,
    number_w=1.9,
    number_size=32,
    text_size=16,
    row_h=1.05,
    colors=None,
    dark=False,
) -> float:
    """Список строк «крупное число → пояснение», разделённых тонкими линиями."""
    colors = colors or [PRIMARY] * len(items)
    for i, ((number, caption), color) in enumerate(zip(items, colors, strict=True)):
        top = y + i * row_h
        if i:
            rule(slide, x, top - 0.12, w, color="4A5560" if dark else RULE)
        text(
            slide,
            x,
            top,
            number_w,
            row_h - 0.2,
            number,
            size=number_size,
            bold=True,
            color=color,
            anchor=MSO_ANCHOR.MIDDLE,
        )
        text(
            slide,
            x + number_w,
            top,
            w - number_w,
            row_h - 0.2,
            caption,
            size=text_size,
            color=LIGHT if dark else INK,
            anchor=MSO_ANCHOR.MIDDLE,
            spacing=2,
        )
    return y + len(items) * row_h


def stack(
    slide, x, y, w, items, row_h, lead_size=20, text_size=14, colors=None, dark=False, bottom=6.75
) -> float:
    """Узкая колонка: крупный лид строки, под ним пояснение; между строками тонкая линия."""
    colors = colors or [PRIMARY] * len(items)
    lead_h = lead_size / 72 * 1.45
    for i, ((lead, caption), color) in enumerate(zip(items, colors, strict=True)):
        top = y + i * row_h
        if i:
            rule(slide, x, top - 0.14, w, color="4A5560" if dark else RULE)
        text(slide, x, top, w, lead_h, lead, size=lead_size, bold=True, color=color)
        text(
            slide,
            x,
            top + lead_h,
            w,
            min(row_h, bottom - top) - lead_h - 0.08,
            caption,
            size=text_size,
            color=LIGHT if dark else INK,
            spacing=2,
        )
    return y + len(items) * row_h


def notes(slide, value: str) -> None:
    slide.notes_slide.notes_text_frame.text = value


def box(slide, x, y, w, h, lines, fill=None, line=PRIMARY, color=INK, size=16):
    shape = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h)
    )
    shape.adjustments[0] = 0.08
    if fill:
        shape.fill.solid()
        shape.fill.fore_color.rgb = rgb(fill)
    else:
        shape.fill.background()
    if line:
        shape.line.color.rgb = rgb(line)
        shape.line.width = Pt(1)
    else:
        shape.line.fill.background()
    tf = shape.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    for i, value in enumerate(lines if isinstance(lines, list) else [lines]):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = PP_ALIGN.CENTER
        r = p.add_run()
        r.text = value
        r.font.name, r.font.size, r.font.bold = FONT, Pt(size), i == 0 and len(lines) > 1
        r.font.color.rgb = rgb(color)
    return shape


def label_points(chart, values_by_series, size=11) -> None:
    """Свои подписи точек — с запятой в дроби, как в остальном тексте."""
    for series, values in zip(chart.series, values_by_series, strict=True):
        for point, value in zip(series.points, values, strict=True):
            dl = point.data_label
            dl.has_text_frame = True
            dl.text_frame.text = ru(value, 3)
            for paragraph in dl.text_frame.paragraphs:
                for run in paragraph.runs:
                    run.font.name, run.font.size = FONT, Pt(size)
                    run.font.color.rgb = rgb(INK)
            dl.position = XL_LABEL_POSITION.OUTSIDE_END


def style_chart(chart, legend=True, maximum=None) -> None:
    chart.font.name = FONT
    chart.font.size = Pt(12)
    chart.font.color.rgb = rgb(MUTED)
    chart.has_legend = legend
    if legend:
        chart.legend.position = XL_LEGEND_POSITION.TOP
        chart.legend.include_in_layout = False
        chart.legend.font.size = Pt(12)
        chart.legend.font.color.rgb = rgb(INK)
    plot = chart.plots[0]
    plot.gap_width = 60
    plot.overlap = -10
    plot.has_data_labels = True
    va = chart.value_axis
    va.has_major_gridlines = False
    va.tick_labels.font.size = Pt(12)
    va.tick_labels.number_format = "0.0"
    va.tick_labels.number_format_is_linked = False
    if maximum:
        va.maximum_scale = maximum
    va.minimum_scale = 0
    va.visible = False
    chart.has_title = False
    chart.category_axis.tick_labels.font.size = Pt(13)
    chart.category_axis.tick_labels.font.color.rgb = rgb(INK)
    chart.category_axis.format.line.color.rgb = rgb(RULE)


# ================================================================ 1. титул
s = new_slide(dark=True)
text(s, M + 0.2, 0.6, 8, 0.4, "Трек B · AR-09 · арена решений", size=16, color="8FB4F5", bold=True)
text(
    s,
    M + 0.2,
    1.75,
    W - 2 * M - 0.4,
    1.9,
    "Прогноз длины ответа LLM:\nдве кампании на арене",
    size=48,
    bold=True,
    color=BG,
)
text(
    s,
    M + 0.2,
    3.85,
    W - 2 * M - 0.4,
    0.5,
    "Егор Фарафонов · ИТМО · защита проекта · 04.12.2026",
    size=20,
    color=LIGHT,
)
gap = 0.65
col = (W - 2 * M - 0.4 - 2 * gap) / 3
rel = (BY_ID[BASELINE]["private"]["score"] - BY_ID[E18]["private"]["score"]) / BY_ID[BASELINE][
    "private"
]["score"]
ci_lo, ci_hi = PAIRS[("private", E18, BASELINE)]["a_minus_b"]["ci95"]
lo_rel, hi_rel = (
    -ci_hi / BY_ID[BASELINE]["private"]["score"],
    -ci_lo / BY_ID[BASELINE]["private"]["score"],
)
for i, (number, label, color) in enumerate(
    [
        (f"\u2212{ru(rel * 100, 1)} %", "к baseline на private\n(1,4848 \u2192 0,8550)", ACCENT),
        ("35", "решений в двух кампаниях,\nобе доведены до private", BG),
        ("0", "LLM-вызовов\nв решателе и метрике", BG),
    ]
):
    x = M + 0.2 + i * (col + gap)
    stat(
        s,
        x,
        4.95,
        col,
        number,
        label,
        color=color,
        size=60,
        label_size=15,
        dark=True,
        label_height=1.0,
    )
    if i:
        vline = s.shapes.add_connector(
            MSO_CONNECTOR.STRAIGHT,
            Inches(x - gap / 2),
            Inches(5.0),
            Inches(x - gap / 2),
            Inches(6.75),
        )
        vline.line.color.rgb = rgb("4A5560")
        vline.line.width = Pt(0.75)
notes(
    s,
    "Приветствие. Тема — AR-09, прогноз длины ответа LLM; трек B, решение выращено на арене. "
    "Главное число на слайде: на закрытом private-разделе решение лучше baseline на 42 %. "
    "Дальше по порядку: задача, как устроена арена, как шёл поиск, что получилось и что я понял.",
)

# ================================================================ 2. задача
s = new_slide(number=2, source="case/campaign/campaign.md · results/analysis.json (oracle)")
title(s, "Задача: сколько токенов займёт ответ модели на запрос")
for i, label in enumerate(["запрос (текст)", "модель — одна из 13", "input_tokens"]):
    box(s, M, 1.45 + i * 0.85, 2.7, 0.62, label, fill=None, line=PRIMARY, size=15)
arrow = s.shapes.add_shape(
    MSO_SHAPE.RIGHT_ARROW, Inches(3.4), Inches(2.38), Inches(0.6), Inches(0.4)
)
arrow.fill.solid()
arrow.fill.fore_color.rgb = rgb(PRIMARY)
arrow.line.fill.background()
box(
    s,
    4.2,
    1.45,
    3.7,
    2.12,
    ["pred — медиана", "lo … hi — интервал 10–90 %", "в токенах"],
    fill=PRIMARY,
    line=None,
    color=BG,
    size=17,
)
text(s, M, 4.05, 7.4, 0.35, "Метрика, minimize:", size=15, color=MUTED, bold=True)
text(
    s,
    M,
    4.4,
    7.4,
    0.5,
    "MAE(pred) + 2·pinball₀,₁(lo) + 2·pinball₀,₉(hi)",
    size=22,
    bold=True,
    color=PRIMARY,
)
text(s, M, 4.95, 7.4, 0.4, "в шкале log1p(токенов), среднее по строкам", size=15, color=MUTED)
rule(s, M, 5.55, 7.4)
text(
    s,
    M,
    5.75,
    7.4,
    1.0,
    [
        [("Данные CASTILLO: ", {"bold": True}), ("13 моделей, 7 источников — код и чат.", {})],
        [
            ("Train / public / private: ", {"bold": True}),
            ("83 813 / 27 905 / 27 906 строк; разделены по семействам запросов.", {}),
        ],
    ],
    size=15,
    color=INK,
    spacing=4,
)
x0 = 8.55
text(s, x0, 1.45, W - M - x0, 0.4, "Почему это трудно", size=20, bold=True)
text(
    s,
    x0,
    1.95,
    W - M - x0,
    1.0,
    "Одна и та же пара «запрос × модель» при 10 повторах даёт ответы, отличающиеся примерно вдвое.",
    size=16,
    color=INK,
)
y = 3.1
y += stat(
    s,
    x0,
    y,
    W - M - x0,
    score(BASELINE, "private"),
    "baseline: одна тройка на все строки",
    color=MUTED,
    size=48,
    label_size=15,
    label_height=0.6,
)
rule(s, x0, y + 0.1, W - M - x0)
y += 0.4
y += stat(
    s,
    x0,
    y,
    W - M - x0,
    ru(A["oracle"]["private"]["score"], 3),
    "пол: оракул знает ответы самой строки — ниже не опуститься",
    color=ACCENT,
    size=48,
    label_size=15,
    label_height=0.9,
)
notes(
    s,
    "Вход — текст запроса, имя модели и длина запроса в токенах. Выход — три числа: медиана и "
    "интервал 10–90 %. Метрика штрафует и неточную медиану, и плохой интервал; интервалы — около "
    "половины итога. Трудность в шуме генерации: один и тот же запрос даёт разные ответы, поэтому "
    "у задачи есть пол — оракул 0,284. Baseline — одна тройка на все строки, 1,485.",
)

# ================================================================ 3. арена
s = new_slide(number=3, source="docs/arena.md · docs/figures/arena-architecture.png")
title(s, "Арена: исследователь видит train и одно число public")
w, _ = picture(s, "arena-architecture.png", M, 1.25, 9.0, 5.5)
stack(
    s,
    M + w + 0.4,
    1.35,
    W - 2 * M - w - 0.4,
    [
        ("Лимит", "Единственный ресурс — число предложённых решений: 40 в c1, 20 в c2."),
        (
            "Журнал",
            "Гипотеза, изменение, родители и снимок у каждого предложения. Неудачные остаются.",
        ),
        ("Private", "Один замер в конце для K = 5 финалистов. Результат видит только оператор."),
    ],
    row_h=1.72,
    colors=[INK, INK, INK],
)
notes(
    s,
    "Арена — это протокол, а не фреймворк. Три оценщика: train, public, private. Исследователь "
    "работает с train целиком, за public получает только общий score, private не видит. Каждое "
    "предложение расходует место лимита и остаётся в журнале со снимком. В конце ровно пять "
    "финалистов идут на private, и результат видит только оператор.",
)

# ================================================================ 4. протокол
s = new_slide(
    number=4, source="docs/arena.md · docs/figures/protocol-scenario.png · results/journal-c2.json"
)
title(s, "Один кандидат: кто с кем обменивается данными")
w, _ = picture(s, "protocol-scenario.png", M, 1.3, 8.6, 5.45)
x0 = M + w + 0.4
text(s, x0, 1.3, W - M - x0, 0.4, "Пример: e18, кампания c2", size=18, bold=True)
stack(
    s,
    x0,
    1.85,
    W - M - x0,
    [
        ("propose", "Журнал: снимок, digest, родители — решение № 19 из 20."),
        ("begin", "Замер регистрируется в журнале в момент отправки."),
        ("60 контейнеров", "По одному на батч, без сети, по 43 с."),
        ("0,8349", "Единственное, что возвращается исследователю."),
        ("0 строк", "Строки, эталоны и ответы остаются у оценщика."),
    ],
    row_h=0.97,
    lead_size=17,
    text_size=13,
    colors=[INK, INK, PRIMARY, ACCENT, MUTED],
)
notes(
    s,
    "Протокол одного решения. Исследователь предлагает кандидата: журнал сохраняет снимок и "
    "выдаёт номер. Замер регистрируется до отправки. Оценщик на каждый из 60 батчей запускает "
    "новый контейнер без сети; метрика считает по батчу только суммы потерь, агрегация даёт одно "
    "число. Исследователь получает только его и записывает в журнал. Строки и эталоны не выходят.",
)

# ================================================================ 5. кривая c1
s = new_slide(number=5, source="docs/figures/evolution-curves.png · results/curves/c1-public.json")
title(s, "Кампания c1: три уступа на кривой")
w, _ = picture(s, "evolution-curves.png", M, 1.3, 9.1, 4.85)
x0 = M + w + 0.25
text(s, x0, 1.3, W - M - x0, 0.4, "Лучший public-score", size=18, bold=True)
stack(
    s,
    x0,
    1.85,
    W - M - x0,
    [
        ("1,20", "b2: источник запроса, предсказанный по тексту"),
        ("1,00", "c1: kNN по эмбеддингам, соседи той же модели"),
        ("0,86", "d3–d5: бустинг над соседями, калибровка"),
    ],
    row_h=1.15,
    lead_size=26,
    colors=[PRIMARY, PRIMARY, ACCENT],
)
text(
    s,
    x0,
    5.35,
    W - M - x0,
    1.3,
    "15 решений из 40: кампания остановлена командой человека. AUC кривой 16,5 на горизонте 15.",
    size=14,
    color=MUTED,
)
notes(
    s,
    "Кривая — лучший public-score по номеру решения. Первый уступ — источник запроса, второй — "
    "kNN по эмбеддингам, дальше наклон меньше: бустинг, гибриды. Кампания остановлена моей "
    "командой на 15-м решении из 40: три направления сошлись, остальное я решил изучить во второй "
    "кампании. AUC — площадь под кривой; между кампаниями его сравнивать нельзя.",
)

# ================================================================ 6. родословная c1
s = new_slide(number=6, source="docs/figures/genealogy-c1.png · docs/evolution.md")
title(s, "Родословная c1: три направления сошлись в гибрид d5")
w, _ = picture(s, "genealogy-c1.png", M, 1.2, 8.75, 5.55)
x0 = M + w + 0.3
text(s, x0, 1.28, W - M - x0, 0.4, "Три направления", size=18, bold=True)
stack(
    s,
    x0,
    1.8,
    W - M - x0,
    [
        ("B — таблицы, бустинг", "b3: квантильный LightGBM + калибровка интервалов"),
        ("C — kNN по эмбеддингам", "c3: + ядро длины запроса"),
        ("D — гибриды", "d4: соседи как признаки бустинга. d5: ядро источника"),
    ],
    row_h=1.2,
    lead_size=17,
    colors=[PRIMARY, GREEN, ACCENT],
)
rule(s, x0, 5.55, W - M - x0)
text(
    s,
    x0,
    5.7,
    W - M - x0,
    1.0,
    [
        [
            ("d5 на private: ", {}),
            (score(CONTROL, "private"), {"bold": True, "color": ACCENT}),
            (" против ", {}),
            (score(BASELINE, "private"), {"bold": True}),
            (" у baseline", {}),
        ],
    ],
    size=15,
)
notes(
    s,
    "Три параллельных исследователя. Направление B — таблицы и бустинг, C — kNN по эмбеддингам, "
    "D — гибриды. D собрал находки обоих: соседи стали признаками бустинга, добавлены ядра длины "
    "и источника, калибровка интервалов по источнику. Победитель d5 — 0,883 на private.",
)

# ================================================================ 7. мутации и тупики
s = new_slide(
    number=7, source="results/scores.csv (family-CV на train, public оценщика) · docs/evolution.md"
)
title(s, "Что дало скачки, а что нет")
table = [
    ("b2", "источник запроса — предсказан по тексту", "b2-srcquantiles"),
    ("c1", "kNN по эмбеддингам среди той же модели", "c1-knn-minilm"),
    ("b3", "квантильный LightGBM + калибровка интервалов", "b3-lgbm-lsa"),
    ("d3", "смесь kNN и бустинга: ошибки декоррелированы", "d3-knn2-lgb-blend"),
    ("d4", "kNN-признаки внутри бустинга", D4),
    ("d5", "ядро источника в весе соседа", CONTROL),
]
x0, tw = M, 7.9
text(s, x0, 1.32, 0.9, 0.35, "Шаг", size=13, bold=True, color=MUTED)
text(s, x0 + 0.95, 1.32, 4.6, 0.35, "Что добавилось", size=13, bold=True, color=MUTED)
text(s, x0 + 5.65, 1.32, 1.1, 0.35, "CV", size=13, bold=True, color=MUTED, align=PP_ALIGN.RIGHT)
text(s, x0 + 6.8, 1.32, 1.1, 0.35, "Public", size=13, bold=True, color=MUTED, align=PP_ALIGN.RIGHT)
rule(s, x0, 1.7, tw, color=INK)
for i, (short, what, cid) in enumerate(table):
    top = 1.8 + i * 0.62
    last = i == len(table) - 1
    text(
        s,
        x0,
        top,
        0.9,
        0.5,
        short,
        size=17,
        bold=True,
        color=ACCENT if last else PRIMARY,
        anchor=MSO_ANCHOR.MIDDLE,
    )
    text(s, x0 + 0.95, top, 4.6, 0.5, what, size=15, anchor=MSO_ANCHOR.MIDDLE)
    text(
        s,
        x0 + 5.65,
        top,
        1.1,
        0.5,
        family_cv(cid),
        size=15,
        bold=last,
        align=PP_ALIGN.RIGHT,
        anchor=MSO_ANCHOR.MIDDLE,
        color=ACCENT if last else INK,
    )
    text(
        s,
        x0 + 6.8,
        top,
        1.1,
        0.5,
        score(cid, "public"),
        size=15,
        bold=last,
        align=PP_ALIGN.RIGHT,
        anchor=MSO_ANCHOR.MIDDLE,
        color=ACCENT if last else INK,
    )
    rule(s, x0, top + 0.54, tw)
text(
    s,
    M,
    5.68,
    tw,
    0.9,
    "Сами по себе модель и её размер почти ничего не объясняют: R² медианы "
    "длины по модели — 0,006.",
    size=14,
    color=MUTED,
)
x1 = M + tw + 0.45
text(s, x1, 1.32, W - M - x1, 0.45, "Тупики", size=22, bold=True)
rows(
    s,
    x1,
    1.9,
    W - M - x1,
    [
        ("1,12", "соседи из других моделей — против 0,98 у своей"),
        ("108 с", "три эмбеддинга при лимите 120 с на батч"),
        ("0,002", "дали калибровка и веса по модели — не стоит"),
        ("1,226", "наивный Байес для источника против 1,210"),
    ],
    number_w=1.25,
    number_size=19,
    text_size=14,
    row_h=1.2,
    colors=[MUTED] * 4,
)
notes(
    s,
    "Ключевые мутации по порядку. Самый большой вклад — источник запроса: код, чат и инструкции "
    "дают разную длину, и источник выводится из текста. Второй — kNN: похожие по смыслу запросы "
    "дают похожие ответы. Дальше бустинг, смесь двух механизмов, соседи как признаки, ядро "
    "источника. Справа — что не сработало. Важно: имя модели почти ничего не даёт.",
)

# ================================================================ 8. кампания c2
s = new_slide(
    number=8, source="docs/figures/genealogy-c2.png · docs/adr/0003-second-campaign-with-control.md"
)
title(s, "Кампания c2: от контроля d5 к стеку e18")
w, _ = picture(s, "genealogy-c2.png", M, 1.2, 8.75, 5.55)
x0 = M + w + 0.3
text(s, x0, 1.28, W - M - x0, 0.4, "20 решений, другой агент", size=18, bold=True)
stack(
    s,
    x0,
    1.8,
    W - M - x0,
    [
        ("e1", "26 описателей распределения в окрестности"),
        ("e4", "все 278 признаков в одном бустере"),
        ("e9", "+ лексические соседи по TF-IDF"),
        ("e18 = e1 + e4 + e9", "стек с выученными весами"),
    ],
    row_h=0.9,
    lead_size=17,
    colors=[PRIMARY, PRIMARY, PRIMARY, ACCENT],
)
rule(s, x0, 5.55, W - M - x0)
text(
    s,
    x0,
    5.7,
    W - M - x0,
    1.0,
    [
        [
            ("e6: CV 0,881, public 1,715. ", {"bold": True, "color": ACCENT}),
            ("Дефект порядка признаков в solve.py, а не метод — поймали закрытым замером.", {}),
        ],
    ],
    size=14,
)
notes(
    s,
    "Вторая кампания: лимит 20, старт — победитель первой как контроль, другой агент-исследователь. "
    "Он не нашёл нового механизма, а углубил тот же: описал форму распределения в окрестности, "
    "собрал все признаки в один бустер, добавил лексических соседей и смешал три ветки. Отдельно "
    "про e6: метод был верен, но в снимке перепутан порядок признаков. Это увидел только закрытый "
    "public — честный family-CV на train такого не ловит.",
)

# ================================================================ 9. решение
s = new_slide(
    number=9,
    source="docs/solution.md · docs/figures/solution-pipeline.png · case/ways/e18-e1e4e9-stack",
)
title(s, "Итоговое решение e18: бустинг над окрестностью запроса")
w, _ = picture(s, "solution-pipeline.png", M, 1.25, 9.0, 5.55)
x0 = M + w + 0.25
text(s, x0, 1.3, W - M - x0, 0.8, "Идея: длина ответа — свойство запроса", size=17, bold=True)
stack(
    s,
    x0,
    2.25,
    W - M - x0,
    [
        ("50", "соседей из train той же модели"),
        ("26", "описателей распределения их ответов"),
        ("3", "квантильных бустинга → стек → калибровка"),
        ("43 с", "на батч из 500 строк; лимит 120 с"),
    ],
    row_h=1.12,
    lead_size=26,
    colors=[PRIMARY, PRIMARY, ACCENT, INK],
)
notes(
    s,
    "Как работает решение. Для запроса берём до 50 ближайших train-запросов той же модели. Вес "
    "соседа зависит от смысловой близости, совпадения длины запроса и источника. Распределение "
    "ответов соседей сжимаем в 26 чисел — моменты, квантили, доли. На них учим квантильный бустинг. "
    "Три такие ветки смешиваем весами по источнику и длине, затем калибруем интервалы. 43 секунды "
    "на батч, без LLM и без сети.",
)

# ================================================================ 10. результат
s = new_slide(
    number=10, source="results/analysis.json · парный бутстреп по семействам, 4000 повторов"
)
title(s, "Результат на private: 1,4848 → 0,8550")
x0, w0 = M, 5.5
text(s, x0, 1.2, w0, 1.35, f"\u2212{ru(rel * 100, 1)} %", size=88, bold=True, color=ACCENT)
text(
    s,
    x0,
    2.6,
    w0,
    0.7,
    f"к baseline; 95 % интервал {ru(lo_rel * 100, 1)}…{ru(hi_rel * 100, 1)} %",
    size=16,
    color=MUTED,
)
rule(s, x0, 3.3, w0)
gap_closed = A["gap_closed_towards_oracle_private"][E18] * 100
text(s, x0, 3.45, 2.3, 0.8, f"{ru(gap_closed, 0)} %", size=48, bold=True, color=PRIMARY)
text(s, x0 + 2.4, 3.5, w0 - 2.4, 0.8, "пути до оракула закрыто\n(оракул — 0,284)", size=15)
rule(s, x0, 4.55, w0)
diff = -PAIRS[("private", E18, CONTROL)]["a_minus_b"]["mean"]
text(s, x0, 4.7, 2.3, 0.8, f"\u2212{ru(diff, 3)}", size=48, bold=True, color=PRIMARY)
text(
    s,
    x0 + 2.4,
    4.75,
    w0 - 2.4,
    0.8,
    f"к победителю c1 (d5, 0,883);\nинтервал {ci(PAIRS[('private', E18, CONTROL)], 3)}",
    size=15,
)
rule(s, x0, 5.75, w0)
text(
    s,
    x0,
    5.9,
    w0,
    0.9,
    "Интервал в 1,8 раза уже при большем покрытии: 0,827 против 0,811.",
    size=15,
    color=MUTED,
)
data = CategoryChartData()
data.categories = ["baseline", "d5 (c1)", "e18 (c2)"]
values_by_series = []
for name, split in (
    ("Train: family-CV", "family_cv"),
    ("Public", "public"),
    ("Private", "private"),
):
    values = [
        float(BY_ID[cid]["family_cv"]) if split == "family_cv" else BY_ID[cid][split]["score"]
        for cid in (BASELINE, CONTROL, E18)
    ]
    values_by_series.append(values)
    data.add_series(name, values)
chart = s.shapes.add_chart(
    XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(6.5), Inches(1.2), Inches(6.33), Inches(5.5), data
).chart
style_chart(chart, maximum=1.7)
for series, color in zip(chart.series, (GREY, PRIMARY, ACCENT), strict=True):
    series.format.fill.solid()
    series.format.fill.fore_color.rgb = rgb(color)
label_points(chart, values_by_series)
notes(
    s,
    "Главный слайд. На private e18 набирает 0,855 против 1,485 у baseline — минус 42 %, "
    "доверительный интервал далеко от нуля. Закрыто 52 % пути до оракула. Относительно победителя "
    "первой кампании — минус 0,028, тоже значимо. Справа: train, public и private согласованы, "
    "разрыва между ними нет.",
)

# ================================================================ 11. где ошибается
s = new_slide(number=11, source="docs/figures/private-breakdown.png · results/analysis.json")
title(s, "Где ошибается: чат втрое труднее кода")
w, _ = picture(s, "private-breakdown.png", M, 1.3, 9.55, 4.75)
x0 = M + w + 0.3
stack(
    s,
    x0,
    1.35,
    W - M - x0,
    [
        ("0,39–0,70", "кодовые источники"),
        ("1,08–1,17", "чатовые: Alpaca, ShareGPT, Dolly"),
        ("1,31", "на коротких ответах — против 0,59 на средних"),
        ("35 %", "ошибки дают 9,4 % строк"),
    ],
    row_h=1.2,
    lead_size=22,
    text_size=13,
    colors=[GREEN, ACCENT, INK, INK],
    bottom=6.0,
)
text(
    s,
    M,
    6.12,
    w,
    0.6,
    "У кода 44–58 % ошибки — шум генерации, у чата лишь 24–26 %: объём "
    "ответа не выводится из текста.",
    size=15,
)
notes(
    s,
    "Где решение ошибается. По коду score 0,4–0,7, и около половины этого — уже неустранимый шум. "
    "По чату — 1,1, и шум там только четверть: по чатовому запросу не угадать объём. Короткие "
    "ответы труднее: в лог-шкале та же относительная ошибка стоит дороже. Треть ошибки дают 9 % "
    "строк.",
)

# ================================================================ 12. что подтвердилось
s = new_slide(number=12, source="results/analysis.json · парный бутстреп по семействам на private")
title(s, "Что подтвердилось на private")
assert all(
    BY_ID[a]["private"]["score"] < BY_ID[b]["private"]["score"]
    for a, b in ((CONTROL, D4), (D4, B5), (B5, C3))
)
e1_diff = BY_ID[E1]["private"]["score"] - BY_ID[CONTROL]["private"]["score"]
rows(
    s,
    M,
    1.35,
    W - 2 * M,
    [
        (
            "0,883 < 0,885\n< 0,945 < 0,960",
            "Порядок финалистов c1 совпал с family-CV: d5 < d4 < b5 < c3 — и в CV, и на private",
        ),
        (
            f"\u2212{ru(diff, 3)}",
            [
                "Вторая кампания действительно продвинулась: e18 лучше контроля d5.",
                [
                    ("95 % интервал ", {"color": MUTED}),
                    (ci(PAIRS[("private", E18, CONTROL)], 3), {"color": MUTED, "bold": True}),
                ],
            ],
        ),
        (
            f"+{ru(e1_diff, 3)}",
            [
                "e1 не лучше контроля — как говорили CV (+0,0075) и public (+0,004).",
                [
                    ("95 % интервал ", {"color": MUTED}),
                    (ci(PAIRS[("private", E1, CONTROL)], 3), {"color": MUTED, "bold": True}),
                ],
            ],
        ),
        (
            "±0,000",
            [
                "e18 и e15 неразличимы: преимущество e18 в CV (0,0038) было в пределах шума.",
                [
                    ("95 % интервал ", {"color": MUTED}),
                    (ci(PAIRS[("private", E18, E15)], 3), {"color": MUTED, "bold": True}),
                ],
            ],
        ),
    ],
    number_w=3.3,
    number_size=26,
    text_size=16,
    row_h=1.2,
    colors=[PRIMARY, GREEN, ACCENT, MUTED],
)
text(
    s,
    M,
    6.15,
    W - 2 * M,
    0.5,
    "Разрыва train → public → private нет: все решения на public лучше "
    "своего CV на 0,02–0,04, включая baseline.",
    size=15,
    color=MUTED,
)
notes(
    s,
    "Вопрос, который задают чаще всего: что из train и public подтвердилось на private. Порядок "
    "финалистов первой кампании совпал. Вторая кампания реально продвинулась — интервал не "
    "накрывает ноль. e1 не лучше контроля — подтвердилось. А вот e18 и e15 оказались неразличимы: "
    "преимущество e18 на train было в пределах шума. Переобучения нет: train, public и private "
    "согласованы.",
)

# ================================================================ 13. что понял
s = new_slide(
    number=13, source="docs/evolution.md · results/analysis.json · results/family-cv.json"
)
title(s, "Что я понял о задаче")
text(s, M, 1.3, 5.9, 0.4, "Что объясняет медиану длины ответа (R²)", size=16, bold=True)
data = CategoryChartData()
data.categories = ["модель", "источник", "модель × источник"]
r2 = [0.006, 0.144, 0.255]
data.add_series("R² медианы длины", r2)
chart = s.shapes.add_chart(
    XL_CHART_TYPE.BAR_CLUSTERED, Inches(M), Inches(1.7), Inches(5.9), Inches(3.15), data
).chart
style_chart(chart, legend=False, maximum=0.3)
chart.plots[0].gap_width = 80
chart.series[0].format.fill.solid()
chart.series[0].format.fill.fore_color.rgb = rgb(PRIMARY)
chart.series[0].points[2].format.fill.solid()
chart.series[0].points[2].format.fill.fore_color.rgb = rgb(ACCENT)
label_points(chart, [r2])
rows(
    s,
    6.8,
    1.3,
    W - M - 6.8,
    [
        (
            "\u22120,039",
            "даёт калибровка интервалов: без неё стек e18 (0,913) хуже контроля (0,892)",
        ),
        (
            "1,0–2,0",
            "разброс медиан между строками у чата против 0,4–0,7 у кода; шум генерации одинаков",
        ),
        (
            "1,02 / 0,32",
            "честный CV и замер на train у kNN: без family-CV поиск остановился бы на первом kNN",
        ),
    ],
    number_w=2.3,
    number_size=24,
    text_size=14,
    row_h=1.6,
    colors=[ACCENT, PRIMARY, INK],
)
text(
    s,
    M,
    5.0,
    5.9,
    1.7,
    "Задача про запрос, а не про модель. Пол виден — оракул 0,284; решение "
    "втрое лучше baseline и втрое хуже оракула.",
    size=19,
    bold=True,
)
notes(
    s,
    "Что интересного нашлось. Первое: задача про запрос, а не про модель — модель объясняет "
    "меньше одного процента разброса. Второе: калибровка интервалов — компонент того же порядка, "
    "что и сама модель; без неё вторая кампания не обошла бы первую. Третье: чат труден не из-за "
    "шума генерации, он одинаков, а из-за того, что объём не выводится из текста. Четвёртое: "
    "честный family-CV обязателен — замер на train показывает втрое лучше правды.",
)

# ================================================================ 14. демо
s = new_slide(
    number=14, source="demo/README.md · demo/traces/ · docs/adr/0004-model-cli-instead-of-skill.md"
)
title(s, "Демо: модель как командная строка")
panel = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(M), Inches(1.3), Inches(7.9), Inches(5.3))
panel.fill.solid()
panel.fill.fore_color.rgb = rgb(INK)
panel.line.fill.background()
cmd, out, head_c, good = (
    {"color": "8FB4F5"},
    {"color": BG},
    {"color": "8FB4F5"},
    {"color": "F2C230"},
)
code = [
    [("$ python3 demo/predict.py predict \\ ", cmd)],
    [('    "Write a Python function that returns the', out)],
    [('     n-th Fibonacci number …" \\', out)],
    [("    --model Qwen/Qwen2.5-7B-Instruct-1M", out)],
    [("модель: снимок e18-e1e4e9-stack · без сети, 4 CPU · 17 с", {"color": LIGHT})],
    [("id         input_tokens    pred   lo (10%)   hi (90%)", head_c)],
    [("row-1                 30     361        164        623", {"color": BG, "bold": True})],
    [("", {})],
    [("$ python3 demo/predict.py demo --split public --n 40 --seed 1", cmd)],
    [("                              score      MAE  покрытие   ширина", head_c)],
    [("baseline (квантили train)    1,4011   0,7089     0,805    2,565", {"color": LIGHT})],
    [
        (
            "e18 (выращенная модель)      0,7918   0,4386     0,863    1,470",
            {"color": BG, "bold": True},
        )
    ],
    [("", {})],
    [("→ проверка метрикой: все строки валидны, модель лучше — код 0", good)],
]
text(s, M + 0.3, 1.55, 7.3, 4.9, code, size=12, font=MONO, color=BG, spacing=4)
x0 = M + 7.9 + 0.45
stack(
    s,
    x0,
    1.35,
    W - M - x0,
    [
        ("Тот же снимок", "e18, что измерялся на private: тот же образ, без сети, 4 CPU, 4 ГБ"),
        (
            "Проверка программная",
            "код возврата 0 — только если все строки валидны и score ниже baseline",
        ),
        ("Без навыка", "B-8 не оформлял: решение — модель с CLI, а не агентский навык"),
    ],
    row_h=1.75,
    lead_size=19,
    colors=[INK, INK, INK],
)
notes(
    s,
    "Демо. Одна команда — модель отвечает тремя числами за 17 секунд, без сети. Вторая — "
    "сравнение с baseline на случайных строках public с проверкой метрикой. Решение не "
    "оборачивал в навык: это модель, ей пользуются и без агента; обёртка была бы формальной. "
    "Если попросят — покажи вживую английский запрос.",
)

# ================================================================ 15. итог
s = new_slide(dark=True)
text(s, M + 0.2, 0.7, 8, 0.9, "Итог", size=44, bold=True, color=BG)
items = [
    (
        "35",
        "решений в двух полных кампаниях: c1 — 15 из 40, остановлена мной; c2 — лимит 20 исчерпан",
    ),
    (
        "\u221242 %",
        "к baseline на private; 52 % пути до оракула; порядок решений на train, public и private совпал",
    ),
    ("3", "главных вывода: задача про запрос, калибровка — половина результата, пол задачи виден"),
]
y = 1.85
for number, caption in items:
    text(s, M + 0.2, y, 2.6, 0.9, number, size=44, bold=True, color=ACCENT)
    text(
        s,
        M + 3.0,
        y - 0.05,
        W - 2 * M - 3.2,
        1.0,
        caption,
        size=18,
        color=BG,
        anchor=MSO_ANCHOR.MIDDLE,
    )
    y += 1.25
    if number != "3":
        rule(s, M + 0.2, y - 0.22, W - 2 * M - 0.4, color="4A5560")
rule(s, M + 0.2, 5.75, W - 2 * M - 0.4, color="4A5560")
text(
    s,
    M + 0.2,
    5.95,
    9.3,
    0.9,
    "Чего нет: навык B-8 не оформлялся — решение доступно как CLI "
    "(ADR-0004). Все числа, журналы и трейсы — в репозитории.",
    size=16,
    color=LIGHT,
)
text(s, W - M - 2.6, 5.95, 2.6, 0.6, "Вопросы?", size=28, bold=True, color=BG, align=PP_ALIGN.RIGHT)
notes(
    s,
    "Итог. Две полные кампании, обе доведены до private. Минус 42 % к baseline, половина пути "
    "до теоретического пола. И честно: навык не оформлялся — решение доступно как командная "
    "строка. Готов к вопросам.",
)

prs.save(OUT)
print(f"wrote {OUT} ({len(prs.slides)} slides)")
