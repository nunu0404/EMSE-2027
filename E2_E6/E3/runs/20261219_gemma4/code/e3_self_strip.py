#!/usr/bin/env python3
"""Sensitivity pass `self_strip` (protocol amendment 2): re-judge all pairs with the `self` transcripts of each
repeat after removing an outer Markdown fence by a fixed rule that does not look at the source.  Quality only.
Output: <raw>/self_strip_calls.jsonl (same row layout as pair_calls.jsonl, route = "self_strip")."""
from __future__ import annotations
import argparse, csv, json, sys
from pathlib import Path
sys.dont_write_bytecode = True
RUN = Path(__file__).resolve().parents[1]
E3 = RUN.parents[1]
sys.path.insert(0, str(E3.parent / "common"))
import core  # noqa: E402
MODEL = "gemma4"  # judge of this run (E3 run 20261219_gemma4); the only change from the Qwen2.5-VL-7B run 20261216_main


def strip_outer_fence(text: str) -> tuple[str, bool]:
    lines = text.split("\n")
    changed = False
    if lines and lines[0].startswith("```"):
        lines = lines[1:]; changed = True
    k = len(lines) - 1
    while k >= 0 and lines[k].strip() == "":
        k -= 1
    if k >= 0 and lines[k].strip() == "```":
        lines = lines[:k]; changed = True
    return "\n".join(lines), changed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=str(RUN / "raw"))
    args = ap.parse_args()
    raw = Path(args.raw)
    e1 = core.load_e1()
    import torch
    p0 = e1.p0_template()
    rows = core.read_jsonl(raw / "pair_calls.jsonl")
    pairs = {}
    for r in rows:
        if r["route"] == "self":
            pairs[(r["repeat"], r["pair"])] = r
    tr = {(t["repeat"], t["snippet"]): t for t in core.read_jsonl(raw / "transcripts.jsonl") if t["route"] == "self"}
    out = raw / "self_strip_calls.jsonl"
    done = e1.read_done(out, ("repeat", "route", "pair")) if out.exists() else set()
    session = e1.Session(MODEL)

    def prompt(language, a, b):
        try:
            return e1.build_text_prompt(p0, language, a, b), False
        except ValueError:
            head, tail = p0.split(e1.SPLIT_MARK)
            body = lambda c: c if c.endswith("\n") else c + "\n"  # noqa: E731
            return (head.format(language=language) + "Code A:\n```\n" + body(a) + "```\n\nCode B:\n```\n"
                    + body(b) + "```\n\n" + e1.SPLIT_MARK + tail), True

    n = 0
    with open(out, "a", encoding="utf-8") as f:
        for (rep, pid), r in sorted(pairs.items()):
            if (rep, "self_strip", pid) in done:
                continue
            texts, status, stripped = {}, {}, {}
            for sid in (r["X"], r["Y"]):
                t = tr[(rep, sid)]
                texts[sid], stripped[sid] = strip_outer_fence(t["text"] or "")
                status[sid] = t["status"] if texts[sid].strip() else "empty"
            judgeable = all(status[s] in ("ok", "truncated") for s in status)
            outs, flag = {}, False
            if judgeable:
                for order, (a, b) in (("AB", (r["X"], r["Y"])), ("BA", (r["Y"], r["X"]))):
                    pr, fl = prompt(r["language"], texts[a], texts[b]); flag |= fl
                    info = core.generate(session, [{"type": "text", "text": pr}])
                    info.update(e1.add_effective(MODEL, info))
                    outs[order] = {k: info.get(k) for k in (
                        "raw_output", "parsed_choice", "effective_margin", "logit_A", "logit_B", "input_tokens",
                        "gen_tokens", "reached_max_new_tokens", "input_ids_sha256", "pixel_values_sha256",
                        "verdict_token_id", "token_id_A", "token_id_B")}
                    outs[order]["strict_choice"] = core.strict_choice(info["raw_output"])
            row = {"repeat": rep, "route": "self_strip", "pair": pid, "language": r["language"], "X": r["X"], "Y": r["Y"],
                   "judgeable": judgeable, "transcript_status": status, "fence_collision": flag,
                   "outer_fence_removed": stripped, "cache_miss": 0, "cache_hit": 2,
                   "AB": outs.get("AB"), "BA": outs.get("BA"), "created_at_utc": e1.now(), "resumed_route": False}
            f.write(json.dumps(row, ensure_ascii=True) + "\n"); f.flush()
            n += 1
            if n % 300 == 0:
                print(f"PROGRESS self_strip {n}", flush=True)
    (raw / "self_strip_manifest.json").write_text(json.dumps({
        "environment": e1.environment(session), "rows_written": n,
        "code_sha256": core.sha256_file(Path(__file__)), "finished_at_utc": e1.now()}, indent=1, default=str) + "\n")
    print(f"SELF_STRIP_DONE written={n}", flush=True)


if __name__ == "__main__":
    main()
