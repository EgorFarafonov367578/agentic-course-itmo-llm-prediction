# Развёртывание AR-09 / c2

Все сервисы работают на этой машине, слушают только 127.0.0.1 и запускаются от пользователя `egor` через `sg docker`. Решатель и метрика без LLM, поэтому gateway, ключ модели и MLflow не нужны (режим «Сервис без модели» из [deploy/README.md](../../../../../deploy/README.md)). Train запускает подготовка; public и private подключает оператор по шаблонам из этого каталога. Сервисы c1 остановлены и больше не нужны.

## Каталог состояния

Корень `~/arena-ar09-c2` (`/home/egor/arena-ar09-c2`) лежит вне Git и вне checkout. Состояние c1 (`~/arena-ar09-c1`) не меняется.

| Путь | Содержимое |
| --- | --- |
| `train.env`, `public.env`, `private.env` | Установленные копии шаблонов `*.env.example`, режим 0600; секретов в них нет |
| `secrets/{train,public,private}-token` | Bearer-токены API, 0600; исследователь получает train-токен, public- и private-токены выдаёт оператор |
| `metric/` | Побайтная копия того же замороженного пакета `cases/ar09/campaigns/c1/metric`, файлы только для чтения; общая для train, public и private. Пакет не пересобирается |
| `train/dataset.jsonl` | Копия `castillo.train.batched.jsonl` (`castillo-batched-v2`), только для чтения |
| `train/state/` | Состояние train-сервиса, 0700 |
| `public/`, `private/` | Данные и state закрытых оценщиков; создаёт оператор, подготовка их не открывала |
| `search/search.sqlite3` | Канонический журнал кампании, лимит 20, локальный ext4; на момент подготовки 1 предложение (контроль), 19 свободных мест |
| `search-control/` | Свидетельство остановки по команде человека для private; создаёт оператор |
| `slots/` | Общий для всех оценщиков каталог слотов: не больше двух проверок одновременно |
| `logs/<сервис>.log`, `<сервис>.pid` | Журналы и pid групп процессов |
| `acceptance/` | Синтетическая приёмка подготовки; можно удалить |

## Управление сервисами

```bash
cases/ar09/campaigns/c2/deploy/service.sh train status
```

Те же команды `start`, `stop` и `status` работают для `train`, `public` и `private` на портах 18990, 18992 и 18993. `start` отвязывает процесс от терминала (`setsid`) и ждёт `/healthz`. `status` и `stop` сверяют, что в группе из pid-файла есть сервер этого checkout, поэтому устаревший pid после перезагрузки не трогает чужой процесс. `stop` отказывается работать, пока в state сервиса есть проверка `RUNNING`/`running`: прерванный контейнер записал бы сбой кандидату. Иначе он посылает TERM только серверу (не клиентам `docker run`), ждёт выхода группы до 60 с, затем добивает её. Принудительная остановка во время проверки — `ARENA_AR09_FORCE_STOP=1`; такую проверку разбирают как сбой инфраструктуры, а не кандидата. После перезагрузки машины сервисы запускают заново тем же скриптом. Train читает `train.env`, public и private запускаются через [serve.py](serve.py), потому что `python -m evaluator` всегда слушает `0.0.0.0:8080`.

Запускать сервисы нужно вне сессии агента и вне окна настольного приложения. Запущенные из такой сессии процессы попадают в cgroup приложения: при его завершении или нехватке памяти в его сессии systemd останавливает весь cgroup вместе с сервисами; 01.12.2026 так остановились все три сервиса и сессия исследования. Тот же скрипт в собственном cgroup запускается так: `systemd-run --user --scope --unit=arena-ar09-c2-train bash cases/ar09/campaigns/c2/deploy/service.sh train start`; для public и private то же самое с их именем в `--unit`. Настройки, pid-файлы и журналы те же, `status` и `stop` работают без изменений. Поисковый агент не запускает и не перезапускает сервисы сам: если проверка готовности не пройдена, он описывает пробел и завершает запуск.

## Подключение public и private

Серию `ar09-c2-v1` пользователь назначил отдельно на тех же данных; `ar09-c1-v1` завершена. Это не продолжение c1: private state c2 отдельный, принятый пакет c1 не меняется.

1. Положить `castillo.public.batched.jsonl` и `castillo.private.batched.jsonl` версии `castillo-batched-v2` в `~/arena-ar09-c2/public/dataset.jsonl` и `~/arena-ar09-c2/private/dataset.jsonl`, создать каталоги `public/state`, `private/state` и `search-control` с режимом 0700.
2. Создать токены `secrets/public-token` и `secrets/private-token` (0600), например `python3 -c "import secrets; print(secrets.token_hex(32))"`.
3. Скопировать [public.env.example](public.env.example) и [private.env.example](private.env.example) в `~/arena-ar09-c2/public.env` и `private.env`. Менять можно только пути. Образ, лимиты runner, таймауты, метрика, release ID `ar09-c2-v1`, лимит 20, K = 5 и N = 5 должны совпадать с train и [campaign.md](../campaign.md).
4. Запустить и проверить защиту private с теми же адресом и токеном, которые получит исследователь:

```bash
cases/ar09/campaigns/c2/deploy/service.sh public start
```

```bash
cases/ar09/campaigns/c2/deploy/service.sh private start
```

```bash
uv run python -m evaluator.client search-readiness --url http://127.0.0.1:18993 --token-file ~/arena-ar09-c2/secrets/private-token --require-campaign --max-solutions 20 --finalists 5 --output-count 5 --release-id ar09-c2-v1
```

Ожидаемый ответ: `mode=campaign`, `gate_enabled=true`, `journal_ready=true`, `evaluation_enabled=true`, `max_solutions=20`, `finalists=5`, `output_count=5`, `release_id=ar09-c2-v1`. Дату, команду и ответ без токена записать в [preparation.md](../preparation.md). Public работает в режиме `standalone` и readiness не требует. На синтетических данных тот же путь прошёл `cases/ar09/acceptance/closed_service_check.py` (см. `preparation.md`).

Если поиск остановлен досрочно по команде человека, оператор создаёт `~/arena-ar09-c2/search-control/stop.json`, связанный с digest отправленного пакета, временем остановки, её причиной и источником команды. Без этого свидетельства private не открывает допуск; файл недоступен исследователю на запись. При исчерпании лимита 20 свидетельство остановки не требуется.

## Доступ исследователя

| Сервис | URL | Токен |
| --- | --- | --- |
| Train | `http://127.0.0.1:18990` | `~/arena-ar09-c2/secrets/train-token` |
| Public | `http://127.0.0.1:18992` | `~/arena-ar09-c2/secrets/public-token` после подключения |
| Private | `http://127.0.0.1:18993` | `~/arena-ar09-c2/secrets/private-token` после подключения |

Train-замер связывается с журналом по `--dataset castillo-batched-v2 --conditions ar09-c2-conditions-v1`. Эти значения должны совпадать с `ARENA_DATASET_ID` и `ARENA_CONDITIONS_ID` сервиса, иначе `result` не закроет замер. Ждать train-прогон удобно через [cases/ar09/tools/train_wait.py](../../../tools/train_wait.py), public и private — через `evaluator.client wait`.

## Контроль и пакет финалистов

Контроль `d5-srckernel-lgb` уже зарегистрирован первым предложением журнала c2 с digest `72d849ce3fa0a5c0b533f9112446a5880a96c77ad2ea0d59c1589336a9f4d2d8`; повторно его не регистрируют. Пакет финалистов собирается только из восстановленных снимков: `evaluator.search restore --candidate <id> --directory /tmp/final/<id>` → `client pack --candidate <id>=/tmp/final/<id>`; digest каждого обязан совпасть с журналом c2.

## Размер пакета и память

`ARENA_MAX_BODY_BYTES=1140850688` (1 ГиБ + 64 МиБ) во всех сервисах. Для пакета финалистов клиенту задаётся `ARENA_MAX_BUNDLE_BYTES=1073741824` (1 ГиБ на весь пакет из пяти кандидатов). Файлы передаются в base64, поэтому 1 ГиБ JSON — это около 768 МиБ файлов. Библиотеки и модели эмбеддингов уже в образе, так что пакету обычно нужны только код и обученные артефакты.

Замер при приёмке c1: кандидат с файлом 256 МиБ прошёл train-путь целиком, пиковая память train-сервиса выросла с 58 МБ до 1.68 ГБ, то есть около 6.5× сырого размера. Пакет у предела в 1 ГиБ потребует около 5 ГБ памяти оценщика на время приёма. Вместе с двумя контейнерами по 4 ГБ это почти вся память машины (15 ГБ). Если кампании понадобятся большие веса, лимиты увеличивают только вместе с памятью и до начала поиска.

## Ограничения

Исследователь, оператор и сервисы работают под одной учётной записью, а у пользователя есть Docker. Поэтому граница доступа к public/private, токенам, state и журналу здесь организационная, а не техническая ([isolation.md](../../../../../common/isolation.md)). Закрытые данные и state лучше держать под другой учётной записью или на другой машине.

Пересборка образа, смена зависимостей, моделей, лимитов runner или пакета метрики — это новые условия, их не меняют внутри кампании.
