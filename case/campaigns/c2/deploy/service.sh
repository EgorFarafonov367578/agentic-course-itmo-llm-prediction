#!/usr/bin/env bash
# Сервисы AR-09 / c2 на 127.0.0.1: service.sh <train|public|private> start|stop|status.
# Настройки — $ROOT/<сервис>.env, журнал — $ROOT/logs/<сервис>.log. Процесс отвязан от терминала
# (setsid), Docker доступен через группу docker (sg). ARENA_AR09_ROOT и ARENA_AR09_PORT
# переопределяют каталог и порт, например для синтетической приёмки. stop отказывается, пока
# в state сервиса есть идущая проверка: её прерывание записало бы сбой кандидату. Принудительно —
# ARENA_AR09_FORCE_STOP=1.
set -euo pipefail

NAME=${1:-}
ACTION=${2:-}
ROOT=${ARENA_AR09_ROOT:-$HOME/arena-ar09-c2}
REPO=$(cd "$(dirname "$0")/../../../../.." && pwd)
case $NAME in
train) DEFAULT_PORT=18990 ;;
public) DEFAULT_PORT=18992 ;;
private) DEFAULT_PORT=18993 ;;
*)
    echo "usage: $0 train|public|private start|stop|status" >&2
    exit 2
    ;;
esac
PORT=${ARENA_AR09_PORT:-$DEFAULT_PORT}
PID_FILE=$ROOT/$NAME.pid

alive() {
    [[ -f $PID_FILE ]] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null
}

server() {
    # Процесс сервера этого checkout в группе из pid-файла; чужой процесс с тем же pid не подходит.
    pgrep -g "$(cat "$PID_FILE")" -f "^$REPO/.venv/bin/python " | head -n 1 || true
}

running() {
    alive && [[ -n $(server) ]]
}

healthy() {
    curl -fsS --max-time 5 "http://127.0.0.1:$PORT/healthz" >/dev/null 2>&1
}

active_checks() {
    local state
    state=$(set -a && . "$ROOT/$NAME.env" && echo "$ARENA_STATE_DIR")
    python3 -c '
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
records = [root / "record.json", *root.glob("evaluations/*/record.json"),
           *root.glob("public/*/record.json")]
active = 0
for path in records:
    try:
        active += json.loads(path.read_text()).get("status") in {"RUNNING", "running"}
    except (OSError, ValueError):
        pass
print(active)
' "$state"
}

case $ACTION in
start)
    if running; then
        echo "$NAME running pid=$(cat "$PID_FILE") port=$PORT"
        exit 0
    fi
    if [[ $NAME == train ]]; then
        COMMAND="python -m evaluator.train serve --host 127.0.0.1 --port $PORT"
    else
        COMMAND="python cases/ar09/campaigns/c2/deploy/serve.py --port $PORT"
    fi
    cd "$REPO"
    set -a
    # shellcheck source=/dev/null
    . "$ROOT/$NAME.env"
    set +a
    mkdir -p "$ROOT/logs"
    setsid sg docker -c "exec uv run --frozen $COMMAND" \
        >>"$ROOT/logs/$NAME.log" 2>&1 </dev/null &
    echo $! >"$PID_FILE"
    for _ in $(seq 60); do
        if healthy && running; then
            echo "$NAME started pid=$(cat "$PID_FILE") port=$PORT"
            exit 0
        fi
        alive || break
        sleep 1
    done
    echo "$NAME did not become healthy; see $ROOT/logs/$NAME.log" >&2
    exit 1
    ;;
stop)
    if running; then
        ACTIVE=$(active_checks)
        if [[ $ACTIVE != 0 && ${ARENA_AR09_FORCE_STOP:-} != 1 ]]; then
            echo "$NAME has $ACTIVE running check(s); wait or set ARENA_AR09_FORCE_STOP=1" >&2
            exit 1
        fi
        GROUP=$(cat "$PID_FILE")
        # TERM только серверу: клиенты docker run в группе передали бы сигнал контейнерам.
        kill -TERM "$(server)"
        for _ in $(seq 60); do
            kill -0 -- "-$GROUP" 2>/dev/null || break
            sleep 1
        done
        kill -KILL -- "-$GROUP" 2>/dev/null || true
        rm -f "$PID_FILE"
        echo "$NAME stopped"
    else
        rm -f "$PID_FILE"
        echo "$NAME not running"
    fi
    ;;
status)
    if running && healthy; then
        echo "$NAME running pid=$(cat "$PID_FILE") port=$PORT healthz=ok"
    else
        echo "$NAME not running" >&2
        exit 1
    fi
    ;;
*)
    echo "usage: $0 train|public|private start|stop|status" >&2
    exit 2
    ;;
esac
