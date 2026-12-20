#!/usr/bin/env bash
# The same load against 1, 2 and 4 uvicorn workers, with the CPU time the gateway used.
set -euo pipefail
cd "$(dirname "$0")/../.."
compose="docker compose -f deploy/docker-compose.bench.yml"
concurrency=${CONCURRENCY:-1000} duration=${DURATION:-40}
export MOCK_WORKERS=${MOCK_WORKERS:-6}

# MSYS_NO_PATHCONV: Git Bash on Windows would rewrite the path
cpu() { MSYS_NO_PATHCONV=1 $compose exec -T gateway cat /sys/fs/cgroup/cpu.stat | awk '/^usage_usec/ {print $2}'; }

for workers in ${WORKER_COUNTS:-1 2 4}; do
  WORKERS=$workers $compose up -d --wait gateway 2>/dev/null
  before=$(cpu) start=$(date +%s%N)
  $compose run --rm -T tools python -m loadgen.run --admin-token bench-only \
    --concurrency "$concurrency" --duration "$duration" --ramp 10 --warmup 15 --processes 6 \
    --label "workers=$workers" --out bench/results/load.csv 2>/dev/null
  used=$((($(cpu) - before) * 1000)) wall=$(($(date +%s%N) - start))
  echo "workers=$workers concurrency=$concurrency cpu_cores=$(awk "BEGIN {printf \"%.2f\", $used / $wall}")" |
    tee -a bench/results/workers-cpu.txt
done
