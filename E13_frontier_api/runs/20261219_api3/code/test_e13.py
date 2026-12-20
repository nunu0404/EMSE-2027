#!/usr/bin/env python3
"""Offline tests for E13 (no network). Run: python code/test_e13.py  -> prints E13_TESTS_OK"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
RUN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RUN / "code"))
import e13_lib as L  # noqa: E402
import e13_analyze as A  # noqa: E402

PY = sys.executable
T = RUN / "tests"


def check(cond, msg):
    if not cond:
        raise AssertionError(msg)
    print("ok  ", msg)


def test_parsers():
    cases = {"FINAL_VERDICT: A": ("A", "A"), "  FINAL_VERDICT: B\n": ("B", "B"),
             "FINAL_VERDICT: A.": (None, "A"), "final_verdict: b": (None, "B"),
             "Reasoning...\nFINAL_VERDICT: B": (None, "B"), "FINAL_VERDICT: A\nFINAL_VERDICT: B": (None, "B"),
             "B": (None, "B"), "**A**": (None, None), "FINAL_VERDICT: TIE": (None, None), "": (None, None),
             "Code A is better.\nA": (None, "A"), "FINAL_VERDICT:A": (None, "A")}
    for text, (s, l) in cases.items():
        check(L.strict_choice(text) == s and L.lenient_choice(text) == l, f"parser {text!r} -> {s}/{l}")
    meta = {"first": "x", "second": "y", "first_label": "B"}
    check(L.chosen_snippet("B", meta) == "x" and L.chosen_snippet("A", meta) == "y", "letter maps through labels")


def test_calls():
    calls = [json.loads(x) for x in open(RUN / "calls/e13_calls.jsonl")]
    df = pd.DataFrame([c["meta"] for c in calls])
    check(len(calls) == 10596 and df.groupby("condition").size().eq(1766).all(), "10,596 calls, 1,766 per condition")
    check(df.groupby(["pair"]).size().eq(12).all() and df.pair.nunique() == 883, "883 pairs x 12 calls")
    by = {c["call_id"]: c for c in calls}
    same = all(by[f"{p}|base|{o}"]["content"] == by[f"{p}|repeat|{o}"]["content"] for p in df.pair.unique() for o in ("AB", "BA"))
    check(same, "repeat content identical to base")
    p0 = {c["content"][0]["text"] for c in calls if c["meta"]["route"] == "image"}
    check(len(p0) == 3, "image calls use one P0 text per language (3 languages)")
    txt = [c for c in calls if c["meta"]["condition"] == "base"][0]
    req_a = L.build_request("opus55", txt["content"]); req_o = L.build_request("sol62", txt["content"])
    check("temperature" not in req_a and "system" not in req_a and "fallbacks" not in req_a
          and req_a["thinking"] == {"type": "adaptive"} and req_a["output_config"] == {"effort": "low"},
          "anthropic request: adaptive thinking, effort low, no sampling params / system / fallbacks")
    check(req_o["store"] is False and req_o["reasoning"] == {"effort": "low"} and "temperature" not in req_o
          and "instructions" not in req_o, "openai request: effort low, store false, no sampling params")
    kinds_a = [p["type"] for p in req_a["messages"][0]["content"]]
    kinds_o = [p["type"] for p in req_o["input"][0]["content"]]
    check(kinds_a == ["text", "text", "image", "text", "image"] and
          kinds_o == ["input_text", "input_text", "input_image", "input_text", "input_image"],
          "block order preserved (P0, label, image, label, image)")
    check(L.request_fingerprint(L.build_request("opus55", txt["content"])) == L.request_fingerprint(req_a),
          "request fingerprint deterministic")


def synth_rows(scenario):
    calls = [json.loads(x) for x in open(RUN / "calls/e13_calls.jsonl")]
    gold = pd.read_csv(A.GOLD).set_index("protocol_pair_id").human_preference
    rows = []
    for c in calls:
        m = c["meta"]
        hp = gold[m["pair"]]
        cond, first, second, fl = m["condition"], m["first"], m["second"], m["first_label"]
        other = second if hp == first else first
        if cond in ("base", "wrap60", "repeat"):
            target = hp
        elif cond == "source":
            target = first
        elif cond == "blur4":
            target = other if m["order"] == "AB" else hp
        else:
            target = None
        if cond == "labelswap":
            letter = "A"
        else:
            letter = fl if target == first else ("B" if fl == "A" else "A")
        text = f"FINAL_VERDICT: {letter}"
        if scenario == "messy" and cond == "source" and m["language"] == "java":
            text = f"Some reasoning\nFINAL_VERDICT: {letter}"   # strict invalid, lenient valid
        if scenario == "messy" and cond == "base" and m["language"] == "python" and m["order"] == "BA" \
                and int(m["pair"].split("_")[1]) % 2 == 0:
            continue                                             # missing call
        sc, lc = L.strict_choice(text), L.lenient_choice(text)
        rows.append({"call_id": c["call_id"], "model_key": "opus55", "response_model": "claude-opus-5-5",
                     **{k: m[k] for k in ("condition", "pair", "language", "order", "first", "second",
                                          "first_label", "second_label", "route")},
                     "raw_output": text, "strict_choice": sc, "lenient_choice": lc,
                     "strict_snippet": L.chosen_snippet(sc, m), "lenient_snippet": L.chosen_snippet(lc, m),
                     "stop_reason": "end_turn", "refusal": False, "usage": {"input_tokens": 2000, "output_tokens": 90},
                     "cost_usd": 0.01, "attempts": 1, "latency_s": 3.0})
    return rows


def run_analysis(scenario, reps=400):
    d = T / f"synth_{scenario}"
    d.mkdir(parents=True, exist_ok=True)
    with open(d / "opus55.jsonl", "w") as f:
        for r in synth_rows(scenario):
            f.write(json.dumps(r) + "\n")
    out = T / f"synth_{scenario}_out"
    r = subprocess.run([PY, str(RUN / "code/e13_analyze.py"), "--raw", str(d), "--out", str(out),
                        "--models", "opus55", "--reps", str(reps)], capture_output=True, text=True)
    if r.returncode:
        print(r.stdout[-3000:], r.stderr[-3000:])
        raise SystemExit("analysis failed")
    return pd.read_csv(out / "estimates.csv")


def get(df, est, lang="equal_weight_mean", parser="strict"):
    x = df[(df.estimand == est) & (df.language == lang) & (df.parser == parser)]
    assert len(x) == 1, (est, lang, parser, len(x))
    return x.iloc[0]


def test_analysis_ideal():
    df = run_analysis("ideal")
    exp = {"base:S": 0, "base:E": 100, "base:K": 100, "source:S": 100, "source:E": 0, "dS_image_minus_source": -100,
           "position_effect": -50, "label_effect": 50, "flip_blur4": 50, "flip_wrap60": 0, "flip_repeat": 0,
           "excess_flip_blur4": 50, "excess_flip_wrap60": 0, "repeat:S": 0, "wrap60:E": 100}
    for k, v in exp.items():
        r = get(df, k)
        check(abs(r.estimate - v) < 1e-9, f"ideal synthetic: {k} = {v}")
    r = get(df, "excess_flip_blur4")
    check(abs(r.ci95_lo - 50) < 1e-9 and abs(r.ci95_hi - 50) < 1e-9, "constant effect -> degenerate CI")
    check(df.holm_p_primary.notna().sum() == 2 * 5, "Holm over 5 primary tests per parser")
    check(abs(get(df, "base:S", "java").estimate) < 1e-9 and get(df, "n_pairs").estimate == 883, "pair counts")


def test_analysis_messy():
    df = run_analysis("messy")
    rows = pd.DataFrame(synth_rows("messy"))
    # independent recomputation of base S for python (missing BA calls on even pair numbers)
    design = A.load_design()
    py = design[design.language == "python"]
    got = rows[(rows.condition == "base")].set_index(["pair", "order"]).strict_snippet
    acc = [(p, "AB") in got.index and (p, "BA") in got.index and got[(p, "AB")] == got[(p, "BA")] for p in py.pair]
    s_ind = 100 * (1 - np.mean(acc))
    check(abs(get(df, "base:S", "python").estimate - s_ind) < 1e-9 and s_ind > 0, f"missing calls count as not accepted (S={s_ind:.2f})")
    check(abs(get(df, "source:parse_failure", "java").estimate - 100) < 1e-9 and
          abs(get(df, "source:parse_failure", "java", "lenient").estimate) < 1e-9, "strict vs lenient on reasoning text")
    check(get(df, "position_label_complete_pairs", "python").estimate == len(py) - (py.pair.str[-1].astype(int) % 2 == 0).sum(),
          "position/label effect uses complete cases only")


def test_runner_stops():
    env = dict(os.environ, E13_MOCK_MODEL="claude-opus-5")
    out = T / "mock_substitution"
    r = subprocess.run([PY, str(RUN / "code/run_api.py"), "--model", "opus55", "--subset", "pilot", "--out", str(out),
                        "--max-usd", "5", "--mock", "--limit", "20", "--concurrency", "1"],
                       capture_output=True, text=True, env=env)
    check(r.returncode == 2 and "E13_RUN_STOPPED" in r.stdout and "differs from requested" in r.stdout,
          "runner stops when the answering model differs from the requested model")
    out = T / "mock_budget"
    r = subprocess.run([PY, str(RUN / "code/run_api.py"), "--model", "opus55", "--subset", "pilot", "--out", str(out),
                        "--max-usd", "0.02", "--mock", "--concurrency", "1"], capture_output=True, text=True)
    n = sum(1 for _ in open(out / "opus55.jsonl"))
    check(r.returncode == 2 and "budget" in r.stdout and n < 240, f"runner stops at the budget ({n} responses)")


if __name__ == "__main__":
    T.mkdir(exist_ok=True)
    test_parsers()
    test_calls()
    test_analysis_ideal()
    test_analysis_messy()
    test_runner_stops()
    print("E13_TESTS_OK")
