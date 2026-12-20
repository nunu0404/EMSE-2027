#!/usr/bin/env python3
"""Independent recount: uses the runner's recorded strict_choice / lenient_choice fields (not the analysis parser),
plain Python counting, and compares with analysis/summary.csv. Also reports truncation, empties, devices, latency."""
import json, csv, collections, statistics
from pathlib import Path
RUN = Path(__file__).resolve().parents[1]; NAMES = {"qwen": "Qwen2.5-VL-7B", "gemma4": "Gemma4-12B"}; out = []; maxdev = 0
for parser, folder, field in (("strict", "analysis", "strict_choice"), ("lenient", "analysis_lenient", "lenient_choice")):
    S = {(r["model"], r["level"], r["language"]): r for r in csv.DictReader(open(RUN / folder / "summary.csv"))}
    for mk, name in NAMES.items():
        rows = [json.loads(l) for l in open(RUN / f"raw/{mk}__e5b_calls.jsonl")]
        rows += [r for r in map(json.loads, open(RUN.parent / f"20261216_main/raw/{mk}__e5_calls.jsonl")) if r["factor"] == "gaussian_sigma_4"]
        if parser == "strict":
            new = rows[:1200]; inv = [r for r in new if r["strict_choice"] is None]
            out.append(f"{name}: new calls {len(new)}; invalid {len(inv)}, of which reached max_new_tokens {sum(r['reached_max_new_tokens'] for r in inv)}, "
                       f"empty {sum(not r['raw_output'].strip() for r in new)}, attempts>1 {sum(r['attempts'] > 1 for r in new)}; "
                       f"median latency {statistics.median(r['latency_s'] for r in new):.2f} s; sessions {sorted({r['session_id'] for r in new})}; "
                       f"manifest gpu {json.load(open(RUN / f'raw/{mk}__e5b_calls.manifest.json')).get('gpu', json.load(open(RUN / f'raw/{mk}__e5b_calls.manifest.json')).get('device'))}")
        by = collections.defaultdict(dict)
        for r in rows: by[(r["factor"], r["language"], r["source_id"])][r["order"]] = r[field]
        cnt = collections.Counter()
        for (fac, lang, _), v in by.items():
            ab, ba = v["AB"], v["BA"]
            c = "parse_failure" if None in (ab, ba) else "baseline_consistent" if ab + ba == "AB" else "changed_consistent" if ab + ba == "BA" else "order_discordant"
            cnt[(fac, lang, c)] += 1
        for fac in ("gaussian_sigma_1", "gaussian_sigma_2", "gaussian_sigma_4"):
            tot = collections.Counter()
            for lang in ("java", "python", "cuda"):
                for c in ("baseline_consistent", "changed_consistent", "order_discordant", "parse_failure"):
                    n = cnt[(fac, lang, c)]; tot[c] += n; maxdev = max(maxdev, abs(n - int(S[(name, fac, lang)][c + "_n"])))
            e = S[(name, fac, "equal_weight_mean")]
            for c, col in (("baseline_consistent", "original_preferred_pct"), ("order_discordant", "order_discordant_pct"), ("parse_failure", "parse_failure_pct")):
                maxdev = max(maxdev, abs(tot[c] / 3 - float(e[col])))
            maxdev = max(maxdev, abs((tot["baseline_consistent"] - tot["changed_consistent"]) / 3 - float(e["net_baseline_preference_pp"])))
            out.append(f"{parser} {name} {fac}: " + " ".join(f"{c}={tot[c]}" for c in ("baseline_consistent", "changed_consistent", "order_discordant", "parse_failure")))
out.append(f"max deviation from analysis summary (counts and points): {maxdev:.2e}"); out.append("INDEPENDENT_CHECK_OK" if maxdev < 1e-9 else "INDEPENDENT_CHECK_MISMATCH")
print("\n".join(out)); (RUN / "report/independent_check.log").write_text("\n".join(out) + "\n")
