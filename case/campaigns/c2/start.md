# Отдельный запуск поиска AR-09 / c2

Выполни `prompts/start.md` для кейса `cases/ar09` и кампании `cases/ar09/campaigns/c2`, затем работай по `prompts/orchestrator.md`. Этот файл применяется только по отдельной команде пользователя после завершения подготовки. Git-коммиты не создавай без команды пользователя.

До предложений прочитай `README.md`, `AGENTS.md`, [campaign.md](campaign.md), [preparation.md](preparation.md), README кейса, `dataset/README.md`, ADR-0001 и ADR-0002, README замороженной метрики `campaigns/c1/metric/README.md`, `harness/README.md`, [provenance.md](provenance.md) и [deploy/README.md](deploy/README.md). Если в `preparation.md` есть незакрытый пробел, перечисли его, укажи на отдельный запуск `prompts/prepare.md` и заверши запуск. Подготовку не выполняй, установку и условия не меняй. Состояние c1 (`cases/ar09/campaigns/c1`, `~/arena-ar09-c1`) не меняй.

## Проверки перед первым ходом и каждым возобновлением

1. `cases/ar09/campaigns/c2/deploy/service.sh train status` — train работает на `http://127.0.0.1:18990`.
2. Public подключён оператором: `curl -fsS http://127.0.0.1:18992/healthz` и есть `~/arena-ar09-c2/secrets/public-token`.
3. Защита private — авторизованный readiness. Обязательны `mode=campaign`, `gate_enabled=true`, `journal_ready=true`, `evaluation_enabled=true`, `max_solutions=20`, `finalists=5`, `output_count=5`, `release_id=ar09-c2-v1`. Сохрани дату и ответ без токена:

```bash
uv run python -m evaluator.client search-readiness --url http://127.0.0.1:18993 --token-file ~/arena-ar09-c2/secrets/private-token --require-campaign --max-solutions 20 --finalists 5 --output-count 5 --release-id ar09-c2-v1
```

4. Журнал `/home/egor/arena-ar09-c2/search/search.sqlite3`: перед первым поиском 1 предложение (контроль `d5-srckernel-lgb`, digest `72d849ce3fa0a5c0b533f9112446a5880a96c77ad2ea0d59c1589336a9f4d2d8`) и 19 свободных мест; при возобновлении восстанавливается фактическая история. Ноль предложений или другой digest контроля означает неверный журнал: остановись и опиши пробел. Журнал не обнуляют и не копируют в каталоги работников.

Ошибка любой проверки означает незавершённую подготовку: опиши пробел и заверши запуск, не предлагай кандидатов и не отправляй private. `/healthz` private и старые записи readiness не заменяют.

## Условия

Единственный журнал для всех работников — `/home/egor/arena-ar09-c2/search/search.sqlite3`, общая папка состояния — `cases/ar09/campaigns/c2` в основном checkout. Лимит — 20 предложенных решений, включая контроль, baseline (если он будет предложен) и неудачные. На private уходят ровно K = 5 финалистов: контроль и 4 новых решения, не предлагавшихся в c1; оператор видит все N = 5 оценок. Правило выбора — в [campaign.md](campaign.md).

Контроль `d5-srckernel-lgb` уже занимает первое место и первое из пяти финалистских мест. Его уровень сравнения: family-CV 0.89194, public 0.85720. Повторно его не регистрируй и не замеряй в train/public.

Каждое новое предложение начинай в `change` с `origin: ...; c1_sources: ...; c1_measurements: ...; diff: ...` по [provenance.md](provenance.md). Для `origin: c1-derived` digest обязан отличаться от всех 15 digest-ов c1; для `origin: c1-transfer` допустим только контроль.

Решатель и метрика без LLM, MLflow не используется. Метрика `ar09-quantile-v1` минимизируется, ориентиры на public — в `campaign.md`, различимая разница — около 0.015. Train-ID для сопоставимых замеров: `--dataset castillo-batched-v2 --conditions ar09-c2-conditions-v1`; состав условий описан в `preparation.md`.

Кандидат — каталог с `solve.py` по протоколу немодельного runner (`common/runner-contract.md`), без `solution.json`. Образ, ограничения и доступные библиотеки и модели — в `harness/README.md`: 4 CPU, 4 ГБ, без сети, только чтение кроме `/tmp`, 120 с на батч. Предсказание строки зависит только от её входа. У каждого претендента на private должен быть тест на перестановку и прореживание батча, как `tests/test_baseline.py`.

## Train

Для обучения и анализа разрешён `cases/ar09/dataset/data/castillo.train.jsonl` с `meta` (например, `family` для CV по семействам). Замер кандидата идёт через train-сервис по зарегистрированному снимку:

```bash
uv run python -m evaluator.train submit --url http://127.0.0.1:18990 --token-file ~/arena-ar09-c2/secrets/train-token --journal /home/egor/arena-ar09-c2/search/search.sqlite3 --candidate <id> --measurement <id> --dataset castillo-batched-v2 --conditions ar09-c2-conditions-v1 --train-data /home/egor/arena-ar09-c2/train/dataset.jsonl
```

`--example-id train-0001` (повторяемый) выбирает подвыборку батчей. Ждать прогон одной фоновой командой, без опроса моделью:

```bash
uv run python cases/ar09/tools/train_wait.py --url http://127.0.0.1:18990 --token-file ~/arena-ar09-c2/secrets/train-token --journal /home/egor/arena-ar09-c2/search/search.sqlite3 --evaluation-id <id> --measurement <id> --output <record.json>
```

Код выхода 0 — FINISHED, 3 — FAILED, 1 — ошибка; при 0 и 3 замер в журнале уже закрыт. Средние MAE, покрытие и ширину считай из `statistics` батчей в record.

## Public и private

Public возвращает только общий score кандидата: `evaluator.client pack` → `submit` → `wait` с `--url http://127.0.0.1:18992` и public-токеном. Private после завершения поиска: `prompts/finalists.md`, пакет ровно из 5 кандидатов (контроль + 4 новых) с `ARENA_MAX_BUNDLE_BYTES=1073741824`, `--url http://127.0.0.1:18993` и private-токеном. Private возвращает только статус.

Не открывай `~/arena-ar09-c2/{public,private}`, state сервисов, `train.env` и другие операторские файлы, кроме выданных токенов. Не открывай закрытые каталоги c1 и не запускай `dataset/generate.py`, не обращайся к huggingface.co и CASTILLO. Train-сведения и их происхождение фиксируй по `common/research-protocol.md`.

Продолжай до исчерпания 20 предложений или явной команды человека остановить поиск. Ревью претендентов — в ходе поиска.
