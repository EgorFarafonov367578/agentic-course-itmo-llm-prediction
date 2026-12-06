# Результаты: журналы, замеры, трейсы

Все числа доклада и презентации берутся из этого каталога. Здесь только агрегаты: построчные данные public и private, эталоны и ответы кандидатов в Git не попадают — они лежат у оператора в `~/arena-ar09-c1` и `~/arena-ar09-c2`.

| Файл | Что внутри | Как получен |
| --- | --- | --- |
| [`scores.csv`](scores.csv) | Все 35 решений двух кампаний: family-CV на train, замер train-сервиса, public и private (score, MAE, покрытие) | `tools/analyze_traces.py` |
| [`analysis.json`](analysis.json) | То же в машиночитаемом виде, плюс oracle, парный бутстреп, разрезы private по источникам и моделям, профиль ошибки | `tools/analyze_traces.py` |
| [`journal-c1.json`](journal-c1.json), [`journal-c2.json`](journal-c2.json) | Экспорт журналов: каждое предложение с гипотезой, изменением, родителями, digest и временем; каждый замер с состоянием, score и номером решения на момент завершения | `tools/export_journal.py` |
| [`family-cv.json`](family-cv.json) | Честный family-CV (5 фолдов по семействам) всех решений — до (`raw`) и после калибровки интервалов | Перенесён из досок кампаний: `case/campaigns/*/board` |
| [`curves/c1-public.json`](curves/c1-public.json), [`curves/c2-public.json`](curves/c2-public.json) | Кривая эволюции и AUC так, как их считает арена (`curve` журнала) | `case/campaigns/*/records/curve-public.json` |
| [`traces/public-c1.json`](traces/public-c1.json), [`traces/public-c2.json`](traces/public-c2.json), [`traces/private-c1.json`](traces/private-c1.json), [`traces/private-c2.json`](traces/private-c2.json) | Трейсы оценщиков: для каждого кандидата и каждого батча — число строк, число валидных строк, суммы потерь (loss, MAE, покрытие, ширина) и время решателя | `tools/analyze_traces.py` читает state оценщиков |
| [`../docs/figures/`](../docs/figures/) | 10 рисунков для доклада и презентации | `tools/make_figures.py` |

## Журналы

| Кампания | Файл журнала | Размер | sha256 (первые 16 знаков) | Предложений | Основание завершения |
| --- | --- | --- | --- | --- | --- |
| c1 | `~/arena-ar09-c1/search/search.sqlite3` | 1.52 ГБ | `3edf0f97ab407625` | 15 из 40 | команда человека: «Давай останавливать компанию. Следующие направления изучим в следующей компании», 25.11.2026 |
| c2 | `~/arena-ar09-c2/search/search.sqlite3` | 3.23 ГБ | `b41a2a95a8a7031a` | 20 из 20 | лимит исчерпан |

В Git журналы не входят: в них лежат снимки файлов всех кандидатов с артефактами. Экспорт без снимков весит меньше мегабайта и позволяет проверить каждое утверждение разбора: у какого решения какая гипотеза, какие родители, что показал замер. Неудачные замеры (`state: failed`) сохранены — например, public-замер e6 со score 1.715 после дефекта порядка признаков.

Экспорт читает базу только на чтение (`mode=ro`); хэш файла записан в сам экспорт.

```bash
python3 tools/export_journal.py ~/arena-ar09-c1/search/search.sqlite3 results/journal-c1.json
python3 tools/export_journal.py ~/arena-ar09-c2/search/search.sqlite3 results/journal-c2.json
```

## Трейсы и пересчёт по ним

`analyze_traces.py` читает закрытые state оценщиков (`~/arena-ar09-c1`, `~/arena-ar09-c2`), находит кандидата по digest снимка в журнале, пересчитывает score по батчу из сумм потерь и сверяет с записанным числом (расхождение не больше 1e-9). Затем считает то, чего в журнале нет:

- парный бутстреп по семействам (4000 повторов, seed 20261203) — доверительные интервалы разниц на private и public;
- разрезы private по источнику запроса, по модели и по терцилю истинной длины;
- oracle — квантили по собственным ответам строки, нижняя граница для любого предсказателя по запросу;
- профиль ошибки e18: квантили MAE по строкам, доля строк с MAE > 1.0.

```bash
/home/egor/study/agents/project/arena-main/cases/ar09/harness/.venv/bin/python tools/analyze_traces.py \
    --data case/dataset/data --state-c1 ~/arena-ar09-c1 --state-c2 ~/arena-ar09-c2 --out results
```

Нужны numpy и локальные данные (`python3 case/dataset/generate.py`). Для рисунков — ещё matplotlib:

```bash
python3 tools/make_figures.py            # все рисунки в docs/figures/
python3 tools/make_figures.py curves     # один рисунок: curves, ladder, splits, contrib, private_breakdown,
                                         # arena, protocol, pipeline, tree_c1, tree_c2
```

## Главная таблица

Score `ar09-quantile-v1` (минимизируется). Train — честный family-CV на 5 фолдов по семействам; public и private — замеры оценщиков на всех 27 905 и 27 906 строках.

| Решение | Кампания | Train (CV) | Public | Private |
| --- | --- | --- | --- | --- |
| baseline: глобальные квантили | c1 #1 | 1.5094 | 1.4792 | 1.4848 |
| квантили по модели | c1 #2 | 1.4767 | — | — |
| квантили «модель × источник» (источник предсказан) | c1 #3 | 1.2095 | 1.1968 | — |
| kNN по эмбеддингам | c1 #4 | 1.0186 | 1.0046 | — |
| d5 — победитель c1, контроль c2 | c1 #15 | 0.8919 | 0.8572 | 0.8832 |
| **e18 — итоговое решение** | c2 #19 | **0.8735** | 0.8349 | **0.8550** |
| oracle по ответам строки | — | 0.2867 | 0.2821 | 0.2841 |

Полная таблица — `scores.csv`, разбор — в [`docs/evolution.md`](../docs/evolution.md).

Замер train-сервиса (`train_service` в `scores.csv`) — это обучение на всём train и прогноз того же train, то есть выборочное число: у kNN он равен 0.32. Он показывает, что решение работает и укладывается в лимит времени, но качеством не является; качество меряется family-CV.
