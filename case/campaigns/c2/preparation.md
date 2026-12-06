# Подготовка AR-09 / c2

Статус на 01.12.2026: **подготовка c2 завершена; public и private подключены оператором, реальный readiness private совпал с условиями.** Метрика взята из c1 без переупаковки, образ runner тот же, канонический журнал создан, контроль `d5-srckernel-lgb` зарегистрирован первым предложением (1 из 20), синтетическая приёмка train и закрытого контура пройдена. Работают train-, public- и private-сервисы c2. Поиск не запускался и решений, кроме контроля, не предлагалось; private-допуск не израсходован. Подключение закрытых оценщиков описано ниже, в разделе «Подключение public и private». Поисковый запуск по [start.md](start.md) перед первым ходом и при каждом возобновлении повторяет проверки готовности, включая авторизованный readiness.

## Команда и связь серий

Пользователь 01.12.2026 назначил кампанию c2 и отдельную private-серию на тех же данных: «я назначаю отдельную private-серию на тех же данных. Предыдущая серия ar09-c1-v1 завершена». Зафиксировано в [campaign.md](campaign.md): release ID `ar09-c2-v1`, предыдущая серия `ar09-c1-v1` завершена, private state и журнал c2 отдельные, пакет и результаты c1 не меняются. Команда уже получена; повторного разрешения не требуется.

Кампания c1 закрыта. Её файлы в `cases/ar09/campaigns/c1` и состояние `~/arena-ar09-c1` этой подготовкой не изменялись; оттуда только читались журнал, метрика и материалы.

## Условия и их ID

Условия — [campaign.md](campaign.md): release `ar09-c2-v1`, метрика `ar09-quantile-v1` (minimize), данные `castillo-batched-v2` (train 175 батчей / 83 813 строк, public 60 / 27 905, private 59 / 27 906), лимит 20, K = 5 (контроль + 4 новых), N = 5, `ARENA_RUNNER_TIMEOUT=120`, таймаут метрики 30 с на батч и 120 с на агрегацию.

`conditions_id = ar09-c2-conditions-v1` обозначает для журнала и train-сервиса c2 такой набор:

- пакет метрики `ar09-quantile-v1` из [../c1/metric/](../c1/metric/), без переупаковки; установленная копия — `~/arena-ar09-c2/metric`, побайтно совпадает с замороженным пакетом и проходит `prepare verify`;
- данные `castillo-batched-v2`, `dataset_id = castillo-batched-v2`;
- образ `arena-ar09-runner:c1-20261104`, image ID `sha256:409bffcfcab1148b931b2190db87ea8bf5abd4a944ba6d3a06728373531b94dd`, собранный из [harness/](../../harness/README.md) с его `uv.lock` и ревизиями моделей;
- один харнес по умолчанию: без `solution.json`, `ARENA_HARNESSES={}`, build и выбор материалов выключены, без `/assets`;
- runner: `--network none`, 4 CPU, `4g`, pids 256, `/tmp` 512m noexec, 120 с на батч; метрика — 30 с на батч и 120 с на агрегацию;
- оценщик из ревизии арены `eaf9fd4` (`evaluator/` и `runner/` не менялись относительно ревизии c1 `9c1cf7e`), `uv.lock` корня, Python 3.12.3;
- `ARENA_MAX_BODY_BYTES=1140850688`, клиентский `ARENA_MAX_BUNDLE_BYTES=1073741824`.

ID условий отличается от c1 только ключом кампании; содержание метрики, данных, образа и лимитов то же. Это разделяет кривые и замеры двух журналов, не меняя условий сравнения.

## Метрика

Пакет не пересобирался и не копировался в `cases/ar09/campaigns/c2/metric`. Источник — [../c1/metric/](../c1/metric/): `metric.json`, `score.py`, `aggregate.py`, `README.md`, `metric.lock.json`. Установленная копия `~/arena-ar09-c2/metric` создана копированием и переведена в режим только для чтения.

Проверки:

- `uv run python -m evaluator.prepare verify --metric ~/arena-ar09-c2/metric` → `{"action": "verify", "files": 4, "semantic_tests_run": false}`;
- `diff -r cases/ar09/campaigns/c1/metric ~/arena-ar09-c2/metric` → без расхождений;
- `acceptance/reference_check.py` на настоящем train (175 батчей) → `passed: true`, проверки `valid_answers`, `empty_is_penalty`, `oracle_beats_baseline` пройдены;
- синтетический train-прогон ниже показал score, равный прямому расчёту метрики.

Формула и невалидность — в [../c1/metric/README.md](../c1/metric/README.md); они не менялись.

## Данные

`~/arena-ar09-c2/train/dataset.jsonl` — копия `cases/ar09/dataset/data/castillo.train.batched.jsonl` (`castillo-batched-v2`), только для чтения; `cmp` расхождений не нашёл. `acceptance/data_check.py` на открытом train прошёл. Public и private подготовка не открывала: их подключил оператор 01.12.2026, копии побайтно совпадают с данными серии c1.

## Контроль

Контроль — `d5-srckernel-lgb` из c1 без изменений. Снимок восстановлен из `~/arena-ar09-c1/search/search.sqlite3` командой:

```bash
uv run python -m evaluator.search --journal ~/arena-ar09-c1/search/search.sqlite3 restore \
  --candidate d5-srckernel-lgb --directory /tmp/ar09-c2-control/d5-srckernel-lgb
```

Digest восстановленного каталога совпал с требуемым: `72d849ce3fa0a5c0b533f9112446a5880a96c77ad2ea0d59c1589336a9f4d2d8`. Затем снимок зарегистрирован в журнале c2 командой `propose` с ID `d5-srckernel-lgb`, `parents: []`, `origin: c1-transfer`; digest в журнале c2 тот же. Повторное восстановление уже из журнала c2 дало тот же digest.

Контроль занимает предложение 1 из 20 и одно из пяти финалистских мест. В `change` сохранены c1-происхождение (`c1_proposal: 15`, `c1_id`, `c1_digest`, `c1_parents`) и исходное описание механизма. Затраты подготовки перенесены из c1 (`tokens: 150000`, `tokens_complete: false`, `seconds: 21600`) и не являются новым расходом c2. Новые train/public-замеры контроля не выполнялись; уровень сравнения — c1 family-CV `0.89194` и public `0.85720`.

## Журнал

Канонический журнал: `/home/egor/arena-ar09-c2/search/search.sqlite3`, создан командой `evaluator.search init --max-solutions 20`. Текущее состояние: `proposed=1`, `remaining_proposals=19`, `running=[]`, `completed_measurements=0`, остановки и финализации нет. Единственное предложение — контроль с digest `72d849…d2d8`.

## Train-сервис и приёмка

Train-сервис c2 запущен с `~/arena-ar09-c2/train.env`: `127.0.0.1:18990`, pid 18044, `/healthz` отвечает. Он использует установленную метрику c2, train-копию c2 и `--conditions ar09-c2-conditions-v1`.

Синтетическая приёмка train (`cases/ar09/acceptance/train_service_check.py`, вымышленные батчи, отдельные state/токен/журнал, рабочий образ) прошла в `~/arena-ar09-c2/acceptance/run-2`:

| Кандидат | Статус | Score | Ожидание | Код `train_wait` | Журнал |
| --- | --- | --- | --- | --- | --- |
| baseline | FINISHED | 3.102146 | 3.102146 | 0 | succeeded |
| baseline + файл 256 МиБ | FINISHED | 3.102146 | 3.102146 | 0 | succeeded |
| мусорный ответ | FINISHED | 40.0 | 40.0 | 0 | succeeded |
| падающий `solve.py` | FAILED | нет | нет | 3 | failed, `evaluation_failed` |

Токены решателя и оценщика нулевые, время решателя и оценщика измерено раздельно; пик памяти train-сервиса на кандидате 256 МиБ — 1673.5 МиБ, как в c1. Первый прогон `run-1` остановился на правах каталога слотов (групповая запись); каталог приведён к `755`, как в c1, после чего `run-2` прошёл.

Синтетическая проверка закрытого контура (`cases/ar09/acceptance/closed_service_check.py` с шаблонами c2, лимитом 20 и release `ar09-c2-v1`) прошла в `~/arena-ar09-c2/acceptance/closed-1`: public baseline `complete` со score прямого расчёта, мусорный ответ `40`, падающий решатель `failed` с кодом `wait` 3; ответ public содержит только `status`, `evaluation_id`, `scores`. Синтетический private readiness вернул `mode=campaign`, `gate_enabled=true`, `journal_ready=true`, `evaluation_enabled=true`, `max_solutions=20`, `finalists=5`, `output_count=5`, `release_id=ar09-c2-v1`; с неверным лимитом readiness завершился ошибкой. Настоящий private-допуск не расходовался, реальные public/private данные не использовались.

## Проверки и среда

| Команда | Результат |
| --- | --- |
| `uv run pyright` | 0 errors |
| `uv run pyright -p cases/ar09/pyrightconfig.json` | 0 errors |
| `uv run pytest` | 1750 passed |
| `uv run pytest cases/ar09/tests cases/ar09/dataset/tests` | 92 passed |
| `uv run python -m evaluator.smoke` | passed |
| `uv run python cases/ar09/acceptance/data_check.py` | passed |
| `uv run python cases/ar09/acceptance/reference_check.py --batches ...train.batched.jsonl` | passed |
| `uv run ruff check .` | 28 замечаний: 7 в `archive/` и 21 в `cases/ar09/dataset/` — те же, что в c1; файлы подготовки и c2 чистые |

`pytest` и `smoke` запускались вне sandbox Codex: внутри него Starlette `TestClient` зависает на старте event-loop потока, воспроизводится минимальным примером без кода арены. Вне sandbox и тесты, и smoke проходят. Это ограничение проверочной среды, а не кампании.

Хост: Python 3.12.3 в `.venv`, uv 0.13.7, Docker 29.10.0, 16 ядер, 15 ГБ RAM, без GPU. Изменения не закоммичены.

## Изменения в репозитории

Добавлен каталог `cases/ar09/campaigns/c2/` (условия, подготовка, происхождение, развёртывание, стартовый промпт, доска). Общие acceptance-скрипты `train_service_check.py` и `closed_service_check.py` получили параметры кампании с прежними значениями c1 по умолчанию. В корневой `pyproject.toml` добавлены `venvPath`/`venv`, чтобы `uv run pyright` разрешал зависимости `.venv`. Обновлён `cases/ar09/README.md` и `cases/ar09/pyrightconfig.json`. Файлы c1 и состояние `~/arena-ar09-c1` не менялись.

## Подключение public и private (оператор, 01.12.2026)

Оператор выполнил шаги [deploy/README.md](deploy/README.md) после отчёта о подготовке. Серия `ar09-c2-v1` — новое отдельное состояние, принятое состояние c1 не менялось.

- Данные: `~/arena-ar09-c2/public/dataset.jsonl` и `~/arena-ar09-c2/private/dataset.jsonl` — копии `castillo.public.batched.jsonl` и `castillo.private.batched.jsonl` версии `castillo-batched-v2` из репозитория курса, режим 0444. Копии побайтно совпадают с установленными данными серии c1; digest датасета private в state — `e53700e3f914ad4651ed83fad6d87114bab52fbeb9a2494d65132dd83c750aad`, тот же, что у серии c1.
- Каталоги `public`, `private`, `public/state`, `private/state` и `search-control` — режим 0700; `search-control` пуст, свидетельства остановки нет.
- Токены `~/arena-ar09-c2/secrets/public-token` и `private-token` созданы, режим 0600. Исследователь получает пути к train-, public- и private-токенам; значения токенов в отчёты не входят.
- `~/arena-ar09-c2/public.env` и `private.env` — побайтные копии шаблонов из [deploy/](deploy/README.md), режим 0600, пути не менялись. Отличия от установленных настроек c1 — только пути `~/arena-ar09-c2`, release ID `ar09-c2-v1`, путь журнала и лимит 20; образ, лимиты runner, таймауты, метрика, K = 5 и N = 5 совпадают с train и [campaign.md](campaign.md).
- Сервисы запущены командами `deploy/service.sh public start` и `deploy/service.sh private start`: public на `127.0.0.1:18992` (pid 33137), private на `127.0.0.1:18993` (pid 33161), оба слушают только loopback и отвечают на `/healthz`; train работает с подготовки (pid 18044, порт 18990).

Защита private проверена авторизованным readiness с теми же адресом и токеном, которые получит исследователь. Команда и ответ без токена, 01.12.2026 03:05 MSK:

```bash
uv run python -m evaluator.client search-readiness --url http://127.0.0.1:18993 --token-file ~/arena-ar09-c2/secrets/private-token --require-campaign --max-solutions 20 --finalists 5 --output-count 5 --release-id ar09-c2-v1
```

```json
{"mode": "campaign", "gate_enabled": true, "journal_ready": true, "evaluation_enabled": true, "max_solutions": 20, "finalists": 5, "output_count": 5, "release_id": "ar09-c2-v1"}
```

Ответ совпал с условиями кампании, код выхода 0. Рядом проверено: readiness с неверным лимитом (`--max-solutions 40`) завершился ошибкой `search readiness differs from expected max_solutions`; запрос к private без токена получает 401; public принимает public-токен (запрос несуществующей оценки возвращает 404 `no_evaluation`). После проверок в `~/arena-ar09-c2/private/state` нет `record.json`: серия `ar09-c2-v1` не начата, private-допуск не израсходован; журнал не менялся (1 предложение, 19 свободных мест).

## Инцидент и перезапуск сервисов (оператор, 01.12.2026)

В 08:47:25 MSK ядро из-за нехватки памяти завершило локальный процесс `python` (10,7 ГБ), запущенный из сессии исследования. Сервисы c2 были запущены из той же сессии и находились в одном cgroup с приложением; по правилу `OOMPolicy=stop` systemd остановил весь cgroup, и все три сервиса завершились по SIGTERM в 08:47:26–27. Перезагрузки машины не было. На private это не повлияло: серия `ar09-c2-v1` не начата, её state без `record.json`.

Оборвалась public-проверка `e3-hetero-blend` (digest `30327ffa…b3b3`, начата в 08:43): сервис public записал её как `failed`, и его кэш отклоняет повторную отправку того же снимка. Замер `m-e3-public` остаётся открытым в журнале поиска. Журнал оператором не менялся: 5 предложений, 15 свободных мест, одна выполняющаяся проверка, 6 завершённых.

В 13:36–13:37 MSK оператор запустил train, public и private заново тем же скриптом `deploy/service.sh`, но в собственных cgroup (`systemd-run --user --scope --unit=arena-ar09-c2-<сервис>`, см. [deploy/README.md](deploy/README.md)): train pid 484934 (порт 18990), public pid 485105 (порт 18992), private pid 485131 (порт 18993). Readiness повторён в 13:38 MSK и вернул тот же ответ, что в 03:05.

## Дальнейшие действия оператора

1. Поиск запускается отдельной командой пользователя по [start.md](start.md); поисковый запуск перед первым ходом и при каждом возобновлении повторяет readiness.
2. При досрочной остановке поиска по команде человека оператор создаёт `~/arena-ar09-c2/search-control/stop.json`, связанный с digest отправленного пакета, временем остановки, её причиной и источником команды; без этого свидетельства private не открывает допуск. При исчерпании лимита 20 свидетельство не требуется.
3. Итоги private-серии `ar09-c2-v1` читает оператор в закрытом state; исследователь получает только статус.

## Ограничения

- Исследователь, оператор и сервисы работают под одной учётной записью с доступом к Docker. Граница к public/private, токенам, state и журналу здесь организационная; закрытые данные лучше держать под другой учётной записью.
- Реальный readiness private пройден 01.12.2026 (раздел «Подключение public и private»); private-допуск не израсходован, серия `ar09-c2-v1` ещё не начата.
- Контроль уже занимает 1 из 20 мест и одно из пяти финалистских мест; новых предложений подготовка не делала.
- Каталоги `~/arena-ar09-c2/acceptance` и `/tmp/ar09-c2-control*` — временные, их можно удалить; пакет финалистов собирается только восстановлением снимков из журнала.
