#!/usr/bin/env bash
# Этап D: нагрузочный прогон 500 VU против pg-профиля приложения.
# Один вызов поднимает сервер (встроенный PostgreSQL + uvicorn), гоняет locust
# и сохраняет результаты в loadtests/results/.
# Использование: loadtests/run_load.sh [VU] [RAMP] [DURATION] [TAG]
set -euo pipefail
cd "$(dirname "$0")/.."

VU="${1:-500}"
RAMP="${2:-50}"
DURATION="${3:-3m}"
TAG="${4:-load}"

mkdir -p loadtests/results
SERVER_LOG="loadtests/results/${TAG}_server.log"

python -u scripts/run_load_server.py --port 8800 --users 3000 > "$SERVER_LOG" 2>&1 &
SERVER_PID=$!
trap 'kill $SERVER_PID 2>/dev/null || true' EXIT

# Ждём готовности healthz (до 60 с)
for i in $(seq 1 60); do
  if curl -sf http://127.0.0.1:8800/healthz > /dev/null 2>&1; then
    break
  fi
  sleep 1
done
curl -sf http://127.0.0.1:8800/healthz | head -c 400; echo

# Прогрев: 20 VU на 30 с
locust -f loadtests/locustfile.py --headless -u 20 -r 10 --run-time 30s \
  --host http://127.0.0.1:8800 --only-summary --csv "loadtests/results/${TAG}_warmup" > /dev/null 2>&1 || true

echo "=== pool before ==="
curl -sf http://127.0.0.1:8800/metrics | grep -E "cardio_db_pool" || true

echo "=== main run: ${VU} VU, ramp ${RAMP}/s, ${DURATION} ==="
locust -f loadtests/locustfile.py --headless -u "$VU" -r "$RAMP" --run-time "$DURATION" \
  --host http://127.0.0.1:8800 --only-summary \
  --csv "loadtests/results/${TAG}" --html "loadtests/results/${TAG}.html" \
  --loglevel INFO 2>&1 | tee "loadtests/results/${TAG}_summary.log"

echo "=== pool after ==="
curl -sf http://127.0.0.1:8800/metrics | grep -E "cardio_db_pool" || true

echo "DONE: results in loadtests/results/${TAG}*"
