#!/bin/bash
: "${REPRO_ROOT:=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)}"; export REPRO_ROOT  # package root
# Reachability of the two API hosts from the Slurm node, without any credential (expects HTTP 401).
set -u
echo "host $(hostname) $(date -u +%FT%TZ) job ${SLURM_JOB_ID:-none}"
${PYTHON:-python3} - <<'PY'
import httpx, socket
for name, url in (("anthropic", "https://api.anthropic.com/v1/models"), ("openai", "https://api.openai.com/v1/models")):
    try:
        ip = socket.gethostbyname(url.split("/")[2])
        r = httpx.get(url, timeout=20, headers={"anthropic-version": "2023-06-01"} if name == "anthropic" else {})
        print(name, ip, "HTTP", r.status_code)
    except Exception as e:
        print(name, "ERROR", type(e).__name__, str(e)[:200])
PY
echo NETCHECK_DONE
