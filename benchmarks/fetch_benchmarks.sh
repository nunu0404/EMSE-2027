#!/usr/bin/env bash
# Download the three benchmark archives from their publishers' site, check their SHA-256, rebuild the snippets
# (benchmarks/snippets_raw_code.csv) and restore the benchmark-derived text in the package
# (benchmark_text/RESTORE_MANIFEST.csv) and the reader ratings (benchmarks/ratings.csv, benchmark_ratings/RESTORE_RATINGS.csv).
# The package itself contains neither benchmark code nor ratings. The large files, which are
# shipped compressed (LARGE_FILES.csv), are unpacked first.
#   bash benchmarks/fetch_benchmarks.sh            # from anywhere; needs curl and python3
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
PY=${PYTHON:-python3}
"$PY" "$ROOT/unpack_large_files.py"
DL="$ROOT/benchmarks/downloads"
mkdir -p "$DL"
BASE=https://dibt.unimol.it/report/readability/files
while read -r sum name; do
  f="$DL/$name"
  if [ ! -f "$f" ]; then
    curl -fsSL --retry 3 "$BASE/$name" -o "$f.part"
    mv "$f.part" "$f"
  fi
  echo "$sum  $f" | sha256sum -c -
done <<'EOF'
27eb445ba407b2ae5582d63e6072ad00072bfb96365562769b0724fa14485ece DatasetBW.zip
56df86ae823f2a8953b84e5dd143d0058a1239ce4cfac7764efd48ba8e439346 DatasetDorn.zip
8239ee0809cb9e95182bb019401b105ebd566b0dedfa707309753058d817d7ed Dataset.zip
EOF
"$PY" "$ROOT/benchmarks/rebuild_snippets.py" "$DL" "$ROOT/benchmarks/snippet_locator.csv" "$ROOT/benchmarks/snippets_raw_code.csv"
"$PY" "$ROOT/benchmark_ratings/ratings.py" build "$DL" "$ROOT/benchmarks/snippet_locator.csv" "$ROOT/benchmarks/ratings.csv"
"$PY" "$ROOT/benchmark_ratings/ratings.py" restore "$ROOT" "$ROOT/benchmarks/ratings.csv"
"$PY" "$ROOT/benchmark_text/bench_text.py" restore "$ROOT" "$ROOT/benchmarks/snippets_raw_code.csv"
