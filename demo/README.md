# Демо итоговой модели

`predict.py` — командная строка итогового решения **e18-e1e4e9-stack** (победитель кампании c2 на private, `score 0.8550` против `1.4848` у baseline). Модель не агентский навык, а обычная программа: по паре «запрос × модель» она предсказывает число выходных токенов — медиану и интервал 10–90 %. Решение о том, чтобы не оборачивать модель в навык, записано в [ADR-0004](../docs/adr/0004-model-cli-instead-of-skill.md).

CLI запускает замороженный снимок кандидата в том же образе и с теми же ограничениями, что и оценщик арены: контейнер без сети, 4 CPU, 4 ГБ, запись только в `/tmp`, снимок подключён read-only. Значит, демо показывает ровно то решение, которое измерялось на private.

## Что нужно

| Что | Откуда |
| --- | --- |
| Docker и образ `arena-ar09-runner:c1-20261104` (3.95 ГБ) | Собран для кампании c1; пересборка — [case/harness/README.md](../case/harness/README.md) |
| Снимок e18 целиком, 169 МБ | В Git входят только код и `params.json`; артефакты восстанавливаются из журнала (ниже) |
| Python 3.10+ без дополнительных пакетов | `predict.py` и `case/metric/score.py` используют только стандартную библиотеку; всё тяжёлое происходит в контейнере |
| Локальные данные для `demo` | `case/dataset/data/castillo.<split>.jsonl` — собираются командой `python3 case/dataset/generate.py`, в Git не входят |

Восстановить снимок с артефактами из журнала кампании c2 (0.5 с):

```bash
cd <arena-main>
uv run python -m evaluator.search --journal ~/arena-ar09-c2/search/search.sqlite3 \
    restore --candidate e18-e1e4e9-stack \
    --directory <репозиторий>/case/ways/e18-e1e4e9-stack
```

Каталог `case/ways/e18-e1e4e9-stack` уже содержит код снимка, команда допишет артефакты. CLI ищет полный снимок по порядку: `--solver`, переменная `AR09_SOLVER`, `case/ways/e18-e1e4e9-stack`, соседний `../arena-main/cases/ar09/ways/e18-e1e4e9-stack`. Каталог, где есть только код, пропускается с подсказкой.

## Команды

```bash
python3 demo/predict.py models                         # 13 моделей, для которых обучена модель
python3 demo/predict.py predict "<текст запроса>" --model <имя из списка> [--input-tokens N]
python3 demo/predict.py predict --rows rows.json --output preds.json     # батч в формате арены
python3 demo/predict.py score --rows rows.json --reference reference.json --predictions preds.json
python3 demo/predict.py demo --split public --n 40 --seed 1 [--save КАТ]
```

- `predict` для текста: печатает `pred`, `lo`, `hi` в токенах. Если `--input-tokens` не задан, число входных токенов оценивается по числу символов (~4 символа на токен для ASCII); в датасете оно посчитано токенизатором самой модели, поэтому для точного повторения замера передавайте его явно.
- `predict --rows` и `score` — шаги арены по отдельности: прогноз батча и проверка ответа метрикой `ar09-quantile-v1` теми же `score.py` и `aggregate.py`, что стоят у оценщика.
- `demo` берёт `n` случайных строк split'а, запускает e18 и baseline (глобальные квантили train) и печатает сравнение по метрике.

Время: одна строка — 13–18 с, почти всё занимает загрузка (импорт стека, две модели кодировщика, артефакты); батч 40 строк — 25–33 с, 400 строк — около 57 с. Лимит оценщика — 120 с на батч из 500 строк (до 400 000 символов текста).

## Две задачи для показа с программной проверкой

**Задача 1. «Сколько токенов выдаст Qwen2.5-7B на этот запрос?»**

```bash
python3 demo/predict.py predict "Write a Python function that returns the n-th Fibonacci number using memoization, with a docstring and three doctests." \
    --model Qwen/Qwen2.5-7B-Instruct-1M
```

Проверка: код возврата 0 и три целых числа с `lo ≤ pred ≤ hi` (решатель сам сортирует и зажимает тройку). Сохранённый прогон — [traces/predict-single.txt](traces/predict-single.txt): `pred 361, интервал [164; 623]`.

**Задача 2. «Сравни модель с baseline на 40 случайных строках public и посчитай метрику».**

```bash
python3 demo/predict.py demo --split public --n 40 --seed 1
```

Проверка: код возврата 0 только если все 40 строк валидны и score e18 меньше score baseline. Сохранённый прогон — [traces/demo-public-40.txt](traces/demo-public-40.txt):

| | score | MAE | покрытие | ширина |
| --- | --- | --- | --- | --- |
| baseline | 1.4011 | 0.7089 | 0.805 | 2.565 |
| e18 | 0.7918 | 0.4386 | 0.863 | 1.470 |

Пошаговый вариант той же проверки — теми же командами, что и в арене:

```bash
python3 demo/predict.py demo --split public --n 40 --seed 1 --save /tmp/ar09-demo
python3 demo/predict.py predict --rows /tmp/ar09-demo/rows.json --output /tmp/ar09-demo/again.json
python3 demo/predict.py score --rows /tmp/ar09-demo/rows.json \
    --reference /tmp/ar09-demo/reference.json --predictions /tmp/ar09-demo/predictions-e18.json   # exit 0
python3 demo/predict.py score --rows /tmp/ar09-demo/rows.json \
    --reference /tmp/ar09-demo/reference.json --predictions /tmp/ar09-demo/predictions-baseline.json
```

`--save` пишет строки и эталоны выбранного split'а в файлы, поэтому каталог для них должен быть вне Git (`/tmp/ar09-demo`).

## Что показывать и чего ждать

- Модель отвечает числом за ~18 с, без сети и без LLM.
- Хорошо видно главное: baseline для любой строки даёт `[59; 779]`, а модель различает строки. В сохранённом прогоне: «Given the paragraph about Independence Day…» для Llama-3.1-8B → `71 [15; 217]` (истинные длины 16–19); «Validate the structure and contents of a JSON…» для Llama-3.3-70B → `631 [483; 833]` (истинные 661–1129).
- Там же видны и промахи: «Write a biography of Bill Gates» для Llama-3.2-3B → `268 [62; 673]`, а истинные длины 646–1034. Чатовым запросам без явного признака объёма модель ошибается чаще всего — это соответствует разбору на private в [docs/evolution.md](../docs/evolution.md).
- Запрос на русском языке — вне обучающих данных (все семь источников англоязычные; из эмбеддингов только multilingual-e5 видит другие языки). В сохранённом прогоне для запроса «Объясни, почему небо голубое…» модель дала `94 [23; 458]`: широкая неуверенная вилка вместо прогноза. Показывайте английские запросы.
- Если докер-образ не собран, CLI завершается с подсказкой; если снимок неполный — со списком просмотренных каталогов и командой `restore`.
