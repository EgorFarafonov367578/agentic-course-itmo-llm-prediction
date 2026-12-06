# Отдельный запуск поиска AR-09 / c1

Выполни `prompts/start.md` для кейса `cases/ar09` и кампании `cases/ar09/campaigns/c1`, затем работай по `prompts/orchestrator.md`. Этот файл применяется только по отдельной команде пользователя после завершения подготовки. Git-коммиты не создавай без команды пользователя.

До предложений прочитай `README.md`, `AGENTS.md`, `campaign.md`, `preparation.md`, README кейса, `dataset/README.md`, ADR-0001 и ADR-0002, README замороженной метрики `campaigns/c1/metric/README.md`, `harness/README.md` и `deploy/README.md`. Если в `preparation.md` есть незакрытый пробел, перечисли его, укажи на отдельный запуск `prompts/prepare.md` и заверши запуск. Подготовку не выполняй, установку и условия не меняй.

## Проверки перед первым ходом и каждым возобновлением

1. `cases/ar09/campaigns/c1/deploy/service.sh train status` — train работает на `http://127.0.0.1:18990`.
2. Public подключён оператором: `curl -fsS http://127.0.0.1:18992/healthz` и есть `~/arena-ar09-c1/secrets/public-token`.
3. Защита private — авторизованный readiness. Обязательны `mode=campaign`, `gate_enabled=true`, `journal_ready=true`, `evaluation_enabled=true`, `max_solutions=40`, `finalists=5`, `output_count=5`, `release_id=ar09-c1-v1`. Сохрани дату и ответ без токена:

```bash
uv run python -m evaluator.client search-readiness --url http://127.0.0.1:18993 --token-file ~/arena-ar09-c1/secrets/private-token --require-campaign --max-solutions 40 --finalists 5 --output-count 5 --release-id ar09-c1-v1
```

4. Журнал `/home/egor/arena-ar09-c1/search/search.sqlite3`: перед первым поиском 0 предложений и 40 свободных мест; при возобновлении восстанавливается фактическая история. Журнал не обнуляют и не копируют в каталоги работников.

Ошибка любой проверки означает незавершённую подготовку: опиши пробел и заверши запуск, не предлагай кандидатов и не отправляй private. `/healthz` private и старые записи readiness не заменяют.

## Условия

Единственный журнал для всех работников — `/home/egor/arena-ar09-c1/search/search.sqlite3`, общая папка состояния — `cases/ar09/campaigns/c1` в основном checkout. Лимит — 40 предложенных решений, включая baseline и неудачные. На private уходят ровно K = 5 финалистов, включая baseline, оператор видит все N = 5 оценок. Правило выбора — в `campaign.md`.

Решатель и метрика без LLM, MLflow не используется. Метрика `ar09-quantile-v1` минимизируется, ориентиры на public — в `campaign.md`, различимая разница — около 0.015. Train-ID для сопоставимых замеров: `--dataset castillo-batched-v2 --conditions ar09-c1-conditions-v1`; состав условий описан в `preparation.md`.

Кандидат — каталог с `solve.py` по протоколу немодельного runner (`common/runner-contract.md`), без `solution.json`. Образ, ограничения и доступные библиотеки и модели — в `harness/README.md`: 4 CPU, 4 ГБ, без сети, только чтение кроме `/tmp`, 120 с на батч. Предсказание строки зависит только от её входа. У каждого претендента на private должен быть тест на перестановку и прореживание батча, как `tests/test_baseline.py`. Baseline (`ways/baseline`, квантили 59 / 367 / 779) становится решением только после регистрации в журнале и занимает одно место.

## Train

Для обучения и анализа разрешён `cases/ar09/dataset/data/castillo.train.jsonl` с `meta` (например, `family` для CV по семействам). Замер кандидата идёт через train-сервис по зарегистрированному снимку:

```bash
uv run python -m evaluator.train submit --url http://127.0.0.1:18990 --token-file ~/arena-ar09-c1/secrets/train-token --journal /home/egor/arena-ar09-c1/search/search.sqlite3 --candidate <id> --measurement <id> --dataset castillo-batched-v2 --conditions ar09-c1-conditions-v1 --train-data /home/egor/arena-ar09-c1/train/dataset.jsonl
```

`--example-id train-0001` (повторяемый) выбирает подвыборку батчей. Ждать прогон одной фоновой командой, без опроса моделью:

```bash
uv run python cases/ar09/tools/train_wait.py --url http://127.0.0.1:18990 --token-file ~/arena-ar09-c1/secrets/train-token --journal /home/egor/arena-ar09-c1/search/search.sqlite3 --evaluation-id <id> --measurement <id> --output <record.json>
```

Код выхода 0 — FINISHED, 3 — FAILED, 1 — ошибка; при 0 и 3 замер в журнале уже закрыт. Средние MAE, покрытие и ширину считай из `statistics` батчей в record.

## Public и private

Public возвращает только общий score кандидата: `evaluator.client pack` → `submit` → `wait` с `--url http://127.0.0.1:18992` и public-токеном. Private после завершения поиска: `prompts/finalists.md`, пакет из 5 кандидатов с `ARENA_MAX_BUNDLE_BYTES=1073741824`, `--url http://127.0.0.1:18993` и private-токен. Private возвращает только статус.

Не открывай `~/arena-ar09-c1/{public,private}`, state сервисов, `train.env` и другие операторские файлы, кроме выданных токенов. Не запускай `dataset/generate.py`, не обращайся к huggingface.co и CASTILLO: так восстанавливаются эталоны public и private. Train-сведения и их происхождение фиксируй по `common/research-protocol.md`.

Продолжай до исчерпания 40 предложений или явной команды человека остановить поиск. Ревью претендентов — в ходе поиска.
