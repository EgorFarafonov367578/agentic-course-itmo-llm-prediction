# Образ runner AR-09

Единственный харнес кампании c1: немодельный режим комплектного [runner/main.py](../../../runner/main.py). Он запускает `/candidate/solve.py`, тот получает `{"input", "assets_dir", ...}` и печатает `{"answer": "..."}`. Образ добавляет к протоколу окружение решателя. Реестр харнесов пуст (`ARENA_HARNESSES={}`), `solution.json` кандидату не нужен, `build` и выбор материалов выключены, `/assets` не подключается.

Тег `arena-ar09-runner:c1-20261104` собирается из корня репозитория:

```bash
sg docker -c "docker build -f cases/ar09/harness/Dockerfile -t arena-ar09-runner:c1-20261104 ."
```

Контекст сборки ограничен [Dockerfile.dockerignore](Dockerfile.dockerignore): в образ попадают только `runner/main.py`, `pyproject.toml`, `uv.lock`, `models.json` и `fetch_models.py`. Данных кейса и секретов в нём нет.

## Состав

- База `python:3.12-slim-bookworm` (Python 3.12.16) и `uv` 0.13.7, обе закреплены digest в [Dockerfile](Dockerfile); из apt — только `libgomp1` для LightGBM.
- `/opt/venv`: зависимости из [uv.lock](uv.lock) ([pyproject.toml](pyproject.toml)), байткод скомпилирован при сборке. Основные версии: numpy 2.5.4, pandas 3.1.1, scipy 1.18.1, scikit-learn 1.9.1, lightgbm 4.7.0, xgboost-cpu 3.4.1, catboost 1.2.10, torch 2.15.0+cpu, transformers 5.22.1, sentence-transformers 6.2.0, huggingface-hub 2.4.0, tokenizers 0.23.3. CUDA-пакетов нет: torch взят из CPU-индекса PyTorch, xgboost — CPU-сборка.
- `/opt/models`: модели эмбеддингов с закреплёнными ревизиями из [models.json](models.json), только safetensors, конфигурация и токенизатор:

| Каталог | Репозиторий | Лицензия | Размерность | `max_seq_length` |
| --- | --- | --- | --- | --- |
| `all-MiniLM-L6-v2` | `sentence-transformers/all-MiniLM-L6-v2` | Apache-2.0 | 384 | 256 |
| `bge-small-en-v1.5` | `BAAI/bge-small-en-v1.5` | MIT | 384 | 512 |
| `multilingual-e5-small` | `intfloat/multilingual-e5-small` | MIT | 384 | 512 |

Модель загружается по пути, без сети: `SentenceTransformer(os.environ["ARENA_MODELS_DIR"] + "/all-MiniLM-L6-v2", device="cpu")`. Список моделей с ревизиями лежит в `/opt/models/models.json`.

## Условия исполнения

Оценщик запускает контейнер с `--network none`, `--read-only`, UID 10001, 4 CPU, 4 ГБ памяти, 256 pids и `/tmp` на 512 МБ (noexec). Пакет кандидата монтируется только для чтения в `/candidate`. Вне `/tmp` писать нельзя, домашний каталог — `/tmp`, кэши — `/tmp/.cache`, `MPLCONFIGDIR=/tmp/matplotlib`. Hugging Face работает только офлайн (`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`). Лимит батча — 120 с от запуска контейнера до ответа, включая импорт и загрузку моделей.

`OMP_NUM_THREADS`, `MKL_NUM_THREADS`, `OPENBLAS_NUM_THREADS` и `RAYON_NUM_THREADS` равны 4, `torch.get_num_threads()` тоже 4. `os.cpu_count()` при этом показывает все 16 ядер хоста, а cgroup даёт только 4 CPU. Поэтому `n_jobs=-1` или пул по `os.cpu_count()` создаст лишние потоки и упрётся в лимит pids или время; задавай 4 явно.

Чего нет в образе, кандидат приносит в своём пакете (код, обученные модели, индексы). Пакет до 1 ГиБ проходит транспорт; подробности — в [deploy/README.md](../campaigns/c1/deploy/README.md). Предобученные веса извне в пакет не берутся, потому что доступ исследователя к huggingface.co закрыт ([dataset/README.md](../dataset/README.md)).

## Замер на самом длинном батче train

`acceptance/runtime_check.py` прогоняет зонд окружения и baseline через `DockerRunner` оценщика с рабочими настройками. Берутся самый длинный батч `train-0007` (477 строк, 399 997 символов входа) и батч `train-0000` с наибольшим числом строк (500 строк, 399 641 символ). Скрипт завершается ошибкой при любом расхождении лимитов, UID, сети, записи, времени или ответа baseline. Время — от запуска контейнера до ответа; между запусками оно колеблется на 1–3 с.

| Что | Время | В том числе |
| --- | --- | --- |
| Импорт всего стека, обучение и прогноз трёх бустингов на игрушечных данных, `train-0007` | 5.9 с | — |
| То же и кодирование всех запросов `all-MiniLM-L6-v2`, `train-0007` | 14.8 с | кодирование — 9.1 с |
| То же с `bge-small-en-v1.5`, `train-0007` | 34.3 с | кодирование — 28.5 с |
| То же с `multilingual-e5-small`, `train-0007` | 36.1 с | кодирование — 28.7 с |
| То же с `multilingual-e5-small`, `train-0000` | 37.8 с | кодирование — 30.3 с |
| Baseline, оба батча | 0.5 с | 0 невалидных строк |

Зонд подтвердил: cgroup `cpu.max = 400000 100000`, `memory.max = 4294967296`, `pids.max = 256`, UID 10001, сеть недоступна, запись разрешена только в `/tmp`, `sys.executable = /opt/venv/bin/python`.
