#!/usr/bin/env bash
# Re-download the four pinned revisions whose blobs were removed from /data/tmp on 2026-12-10.
# Runs in the container (network task); writes to the lab's shared HF cache.
set -uo pipefail
while read -r repo rev; do
  echo "DL_START $repo $rev $(date -u +%FT%TZ)"
  hf download "$repo" --revision "$rev" >/dev/null 2>>results/logs/download_models.err; echo "DL_END $repo rc=$? $(date -u +%FT%TZ)"
done <<'L'
Qwen/Qwen3-VL-8B-Instruct 0c351dd01ed87e9c1b53cbc748cba10e6187ff3b
OpenGVLab/InternVL3_5-8B-HF 741a7d03020411e666c6109218ab71e08151ef86
google/gemma-3-12b-it 96b6f1eccf38110c56df3a15bffe176da04bfd80
google/gemma-4-12B-it 707f0a3b8a3c7ad586ed01e27eafbad8a27dd0f7
L
echo DL_ALL_DONE
