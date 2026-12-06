# agentic-course-itmo-llm-prediction: AR-09 на арене

Репозиторий трека B: решение, выращенное на арене. Тема — **AR-09, прогноз длины ответа LLM**: по паре «запрос × модель» предсказать число выходных токенов и интервал 10–90 %. Проведены две кампании, обе доведены до private. Итог: **на private 1,4848 → 0,8550, на 42 % лучше baseline**. Решение — предсказательная модель с интерфейсом командной строки; в агентский навык оно не оборачивалось ([ADR-0004](docs/adr/0004-model-cli-instead-of-skill.md)).

ТЗ: [B-arena-skill.md](https://github.com/deeppavlov/agentic-course-itmo/blob/main/projects/B-arena-skill.md). Реестр тем: [arena-registry.md](https://github.com/deeppavlov/agentic-course-itmo/blob/main/projects/arena-registry.md). Рабочая копия кейса для арены находится в `arena-main/cases/ar09`; этот репозиторий хранит описание кейса, код всех кандидатов, результаты и разбор.

## Статус

Обе кампании завершены, private-серии `ar09-c1-v1` и `ar09-c2-v1` выполнены. Кампания c1 (18–25.11.2026): 15 решений из 40, остановлена командой человека. Кампания c2 (01–02.12.2026): 20 решений из 20, лимит исчерпан; победитель `e18-e1e4e9-stack` — итоговое решение. Версия к защите зафиксирована 04.12.2026.

## С чего начать

| Что | Где |
| --- | --- |
| Отчёт: кривая, родословная, мутации, тупики, вклад компонентов, переобучение, результат | [`docs/evolution.md`](docs/evolution.md) |
| Итоговое решение: идея, алгоритм по шагам, где ломается | [`docs/solution.md`](docs/solution.md) |
| Устройство арены: схема, роли, протокол одного кандидата, граница изоляции | [`docs/arena.md`](docs/arena.md) |
| Числа: таблица всех решений, журналы, трейсы оценщиков, разрезы private | [`results/README.md`](results/README.md) → [`scores.csv`](results/scores.csv), [`analysis.json`](results/analysis.json), [`traces/`](results/traces/) |
| Презентация (15 слайдов) и план рассказа с ответами на вопросы | [`presentation/ar09-defense.pptx`](presentation/ar09-defense.pptx), [`docs/talk.md`](docs/talk.md) |
| Демо модели: команды и сохранённые прогоны | [`demo/README.md`](demo/README.md), [`demo/traces/`](demo/traces/) |
| Код всех 35 кандидатов с кратким описанием | [`case/ways/README.md`](case/ways/README.md) |
| Условия кампаний, доски исследователей, ревью, отбор финалистов | [`case/campaigns/`](case/campaigns/) |

## Итог в одной таблице

Score `ar09-quantile-v1` в шкале `log1p`, минимизируется. Train — честный family-CV на 5 фолдах по семействам; public и private — замеры закрытых оценщиков на всех строках.

| | Train | Public | Private |
| --- | --- | --- | --- |
| Baseline: глобальные квантили | 1.5094 | 1.4792 | 1.4848 |
| Классический подход: квантили по модели | 1.4767 | — | — |
| Классический подход: модель × источник (источник предсказан) | 1.2095 | 1.1968 | — |
| Победитель c1: `d5-srckernel-lgb` | 0.8919 | 0.8572 | 0.8832 |
| **Выращенное решение: `e18-e1e4e9-stack`** | **0.8735** | 0.8349 | **0.8550** |
| Оракул по собственным ответам строки | 0.2867 | 0.2821 | 0.2841 |

Разница e18 − baseline на private: −0.6298, 95 % интервал [−0.6654; −0.5945] (парный бутстреп по семействам). Закрыто 52 % расстояния до оракула. Лимиты предложенных решений: **40** в c1 (израсходовано 15), **20** в c2 (исчерпан). AUC кривой: 16.545 на горизонте 15 (c1) и 16.929 на горизонте 20 (c2); между кампаниями AUC не сравнивается. Для сравнения MAE на public: baseline 0.743, по модели 0.734, «модель × источник» 0.635, e18 — 0.434.

## Задача и метрика

Вход батча: `{"rows": [{"id", "prompt", "model", "input_tokens"}, ...]}`. Выход: `{"<id>": {"pred", "lo", "hi"}, ...}` — точечный прогноз и интервал 10–90 % в токенах. `pred` — медиана, `lo`/`hi` — квантили 0.1/0.9.

Метрика минимизируется: `MAE(pred) + 2·pinball_0.1(lo) + 2·pinball_0.9(hi)` в шкале `log1p(токенов)` против каждого записанного ответа строки, среднее по строкам. Невалидная строка получает штраф `40`. Метрика без LLM, решатель тоже без LLM.

## Запуск и воспроизведение

```bash
# 0. Тесты и линтер (uv ставит pytest и ruff по pyproject.toml)
uv run --extra dev pytest case/tests case/dataset/tests -q      # 86 passed
uv run --extra dev ruff check .                                 # All checks passed!

# 1. Данные: скачивание CASTILLO, склейка повторов, split по семействам, батчи
python3 case/dataset/generate.py
python3 case/dataset/batch.py

# 2. Демо итоговой модели: нужен Docker, образ arena-ar09-runner:c1-20261104 и снимок e18
#    (как восстановить снимок из журнала — в demo/README.md)
python3 demo/predict.py predict "Write a Python function that returns the n-th Fibonacci number." \
    --model Qwen/Qwen2.5-7B-Instruct-1M
python3 demo/predict.py demo --split public --n 40 --seed 1     # против baseline, с проверкой метрикой

# 3. Рисунки и таблицы. Нужны state оценщиков ~/arena-ar09-c1 и ~/arena-ar09-c2 и numpy/matplotlib;
#    готовые результаты уже лежат в results/, эти шаги — чтобы пересчитать их заново
python3 tools/export_journal.py ~/arena-ar09-c1/search/search.sqlite3 results/journal-c1.json
python3 tools/export_journal.py ~/arena-ar09-c2/search/search.sqlite3 results/journal-c2.json
python3 tools/analyze_traces.py --data case/dataset/data \
    --state-c1 ~/arena-ar09-c1 --state-c2 ~/arena-ar09-c2 --out results
python3 tools/make_figures.py                                    # все рисунки в docs/figures/

# 4. Презентация
uv run --no-project --with python-pptx --with pillow python presentation/build_deck.py
```

Для шага 3 нужен Python с numpy и matplotlib (например, окружение `case/harness` из `arena-main`); `analyze_traces.py` читает закрытые state только на чтение и сверяет пересчитанные score с записанными. Как разворачивались оценщики и запускались кампании — в [`case/campaigns/c1/deploy/`](case/campaigns/c1/deploy/README.md) и `start.md` каждой кампании.

Проверки кейса в рабочей копии арены: `uv run pytest cases/ar09/tests cases/ar09/dataset/tests -q` — 92 passed (04.12.2026). Свидетельства подготовки — в [`case/campaigns/c1/preparation.md`](case/campaigns/c1/preparation.md) и [`case/campaigns/c2/preparation.md`](case/campaigns/c2/preparation.md).

## Структура

```text
README.md                этот файл: итог, запуск, воспроизведение
docs/evolution.md        разбор эволюции обеих кампаний (кривая, родословная, мутации, private)
docs/solution.md         итоговое решение e18: идея, алгоритм, ограничения
docs/arena.md            арена: схема, роли, протокол, изоляция, отличия от штатной методологии
docs/talk.md             план рассказа: тайминг, сценарий демо, ответы на вопросы
docs/domain.md           обзор домена и классических подходов (до кампаний)
docs/adr/                архитектурные решения: батчи, склейка повторов, вторая кампания, CLI
docs/figures/            10 рисунков доклада и презентации
case/                    кейс: metric, dataset, ways/ (код 35 кандидатов), campaigns/ (условия,
                         доски, ревью, отбор), analysis/ (скрипты исследователей), harness/ (образ)
results/                 журналы без снимков, scores.csv, analysis.json, трейсы по батчам
demo/                    CLI итоговой модели и сохранённые прогоны
presentation/            презентация и скрипт её сборки
tools/                   экспорт журнала, пересчёт по трейсам, рисунки
skill/                   шаблон навыка курса; навык не оформлялся (ADR-0004)
```

## Соответствие требованиям

| Требование | Где выполнено |
| --- | --- |
| B-2.1 Обзор домена и классических подходов | [`docs/domain.md`](docs/domain.md), сопоставление — [`docs/evolution.md`](docs/evolution.md) |
| B-2.2 Свой baseline | [`case/ways/baseline`](case/ways/baseline/README.md) — решение №1 кампании c1 |
| B-3 Понимание арены | [`docs/arena.md`](docs/arena.md) |
| B-4 Кейс: задача, данные, метрика с тестами, лимит, подготовка | [`case/README.md`](case/README.md), [`case/campaign/`](case/campaign/campaign.md) |
| B-5.1 Полная кампания до private | [`case/campaigns/c1/`](case/campaigns/c1/README.md) — 15 решений, финализация, private |
| B-5.2 Журнал сохранён целиком | [`results/journal-c1.json`](results/journal-c1.json), [`journal-c2.json`](results/journal-c2.json) — с неудачными замерами |
| B-5.3 Вторая кампания (бонус) | [`case/campaigns/c2/`](case/campaigns/c2/README.md), [ADR-0003](docs/adr/0003-second-campaign-with-control.md) |
| B-6.1 Кривая, AUC, родословная | [`docs/evolution.md`](docs/evolution.md), рисунки в [`docs/figures/`](docs/figures/) |
| B-6.2 Ключевые мутации и тупики | [`docs/evolution.md`](docs/evolution.md) |
| B-6.3 Сопоставление с доменом | [`docs/evolution.md`](docs/evolution.md) |
| B-6.4 Вклад компонентов | [`docs/evolution.md`](docs/evolution.md) |
| B-6.5 Переобучение: train, public, private | [`docs/evolution.md`](docs/evolution.md) |
| B-6.6 Результат на private против baseline | [`docs/evolution.md`](docs/evolution.md), [`results/analysis.json`](results/analysis.json) |
| B-7 Экспертиза решения | [`docs/solution.md`](docs/solution.md) |
| B-8 Навык | **Не оформлен.** Решение доступно как CLI с программной проверкой: [`demo/`](demo/README.md); причины — [ADR-0004](docs/adr/0004-model-cli-instead-of-skill.md) |
| B-9 Рассказ на 10–15 минут | [`presentation/ar09-defense.pptx`](presentation/ar09-defense.pptx), [`docs/talk.md`](docs/talk.md) |

Просьба преподавателей к защите: запуск и воспроизведение командами — раздел выше; отчёт, результаты и трейсы открываются из таблицы «С чего начать»; архитектура и взаимодействия — [`docs/figures/arena-architecture.png`](docs/figures/arena-architecture.png); протокол одного кандидата — [`docs/figures/protocol-scenario.png`](docs/figures/protocol-scenario.png) и [`docs/arena.md`](docs/arena.md); метрики в графиках и таблицах с условиями и выводами — [`docs/evolution.md`](docs/evolution.md).

## Данные

CASTILLO (`sanitized`, ревизия `fb93f412e6bed3f3b834f0ded23e0865c286ed6c`, CC BY 4.0): 13 open-source моделей, 11 395 запросов из 7 источников. Train / public / private — 83 813 / 27 905 / 27 906 строк и 175 / 60 / 59 батчей. Строки с одинаковым `sample_id` склеены; split сделан по семействам похожих запросов, пересечений семейств между разделами нет.

Подробности и обоснование размеров — в [`case/dataset/README.md`](case/dataset/README.md), хэши и параметры — в `case/dataset/manifest.json` и `case/dataset/batches.json`. Public и private не коммитятся: они восстанавливаются генератором и остаются у оператора. Обученные артефакты кандидатов тоже не коммитятся: они восстанавливаются из журнала арены по digest.

## Модели

Исследователи и оркестратор: в c1 — Claude Opus 5.5 (`claude-opus-5-5`) в Claude Code, три параллельных исследователя в worktree; в c2 — DeepSeek V4.1 (`deepseek-v4.1`) в Codex, один агент. Решатель и метрика LLM не используют. Модель-учитель и внешние модели в оценке не участвуют.
