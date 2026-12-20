#!/usr/bin/env python3
"""E12 throughput pilot: first 40 calls (20 pairs x 2 orders) per model.

Reads only the raw model outputs' timing fields and the runner manifests.  Writes
logs/throughput.json and prints the projected remaining inference time.
"""
import json
import statistics as st
from datetime import datetime, timezone
from pathlib import Path

RUN = Path(__file__).resolve().parents[1]
MODELS = ("gemma4", "gemma", "qwen3")  # run 20261219_three_models; the only change from run 20261218_main
TOTAL = 1600


def main():
    out, remaining = {}, 0.0
    for m in MODELS:
        rows = [json.loads(l) for l in open(RUN / f"raw/{m}__e12_calls.jsonl") if l.strip()]
        man = json.loads((RUN / f"raw/{m}__e12_calls.manifest.json").read_text())
        lat = [r["latency_s"] for r in rows[:40]]
        load = man["sessions"][0]["model_load_s"]
        mean = st.mean(lat)
        rem = (TOTAL - len(rows)) * mean + load
        remaining += rem
        out[m] = {"pilot_calls": len(lat), "latency_mean_s": round(mean, 3),
                  "latency_median_s": round(st.median(lat), 3),
                  "latency_min_s": round(min(lat), 3), "latency_max_s": round(max(lat), 3),
                  "model_load_s": load, "calls_left": TOTAL - len(rows),
                  "projected_remaining_min": round(rem / 60, 1),
                  "gpu": man["sessions"][0]["environment"].get("cuda_device_name"),
                  "strict_parse_ok_in_pilot": sum(r["strict_choice"] in ("A", "B") for r in rows[:40])}
    out["projected_remaining_inference_min_total"] = round(remaining / 60, 1)
    out["measured_at_utc"] = datetime.now(timezone.utc).isoformat()
    out["spec_reference"] = "spec: 0.5-1.3 s per call -> about 27-69 min of pure inference"
    (RUN / "logs/throughput.json").write_text(json.dumps(out, indent=2) + "\n")
    print("THROUGHPUT " + json.dumps(out))


if __name__ == "__main__":
    main()
