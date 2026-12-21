"""E14 follow-up R1-R6 (see ../protocol.md). Reads existing outputs only; writes ../analysis/R*/."""
_REPRO_ROOT = __import__("os").environ.get("REPRO_ROOT") or __import__("os").path.normpath(__import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "../../../.."))  # package root
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
ROOT = Path(_REPRO_ROOT + "")
RUN = Path(__file__).resolve().parents[1]
OUT = RUN / "analysis"
E7 = ROOT / "E7_rq2_fullgrid_gemma4/runs"
GRID = E7 / "20261217_other_models"
CALLS = E7 / "20261217_main/calls"
RAW = {"qwen": GRID / "raw_qwen", "gemma4": GRID / "raw_gemma4", "internvl3_5": GRID / "raw_internvl3_5",
       "gemma": GRID / "raw_gemma", "qwen3": E7 / "20261219_qwen3_24gb/raw"}
NAMES = {"qwen": "Qwen2.5-VL-7B", "qwen3": "Qwen3-VL-8B", "gemma": "Gemma-3-12B", "gemma4": "Gemma4-12B",
         "internvl3_5": "InternVL3.5-8B"}
LABELS = ROOT / "labels_dorn_corrected/rq2_pairs_3000_seed42.csv"
BASE = "monokai_dark__fs20__wrap80__lnon"
SETTINGS = {"Friendly": "friendly_light__fs20__wrap80__lnon", "Monochrome": "mono_light__fs20__wrap80__lnon",
            "Larger type": "monokai_dark__fs24__wrap80__lnon", "60 columns": "monokai_dark__fs20__wrap60__lnon",
            "No indentation": "no_indent", "No blank lines": "no_blank_lines", "Strong blur": "gaussian_sigma_4"}
LOG = []


def log(s):
    print(s, flush=True)
    LOG.append(str(s))


def load(key):
    keep = {BASE, *SETTINGS.values()}
    files = [x.strip() for x in open(CALLS / "queue.txt") if x.strip()]
    rows = []
    for f in files:
        for line in open(RAW[key] / f"{key}__{f}"):
            r = json.loads(line)
            if r["condition"] not in keep:
                continue
            rows.append((r["condition"], r["pair_id"], r["language"], r["order"], r["snippet_first"],
                         r["snippet_second"], r["strict_choice"], r["lenient_choice"]))
    d = pd.DataFrame(rows, columns=["condition", "pair_id", "language", "order", "first", "second", "strict", "lenient"])
    assert set(d.condition) == keep, key
    assert (d.groupby("condition").size() == 6000).all(), key
    return d


def pairs(d, parser, keep_ids):
    x = d.assign(sel=np.where(d[parser] == "A", d["first"], np.where(d[parser] == "B", d["second"], None)))
    ab, ba = x[x.order == "AB"], x[x.order == "BA"]
    m = ab.merge(ba, on=["condition", "pair_id", "language"], suffixes=("_ab", "_ba"), validate="one_to_one")
    assert (m.first_ab == m.second_ba).all()
    m = m[m.pair_id.isin(keep_ids)]
    acc = m.sel_ab.notna() & m.sel_ba.notna() & (m.sel_ab == m.sel_ba)
    return pd.DataFrame(dict(condition=m.condition, pair_id=m.pair_id, language=m.language,
                             choice=np.where(acc, m.sel_ab, None)))


def wide(p):
    return p.pivot(index="pair_id", columns="condition", values="choice")


def r1():
    o = OUT / "R1_blur"; o.mkdir(parents=True, exist_ok=True)
    cm = pd.read_csv(GRID / "analysis_dornfix/condition_metrics.csv")
    dv = pd.read_csv(GRID / "analysis_dornfix/delta_vs_baseline.csv")
    conds = [BASE, "gaussian_sigma_1", "gaussian_sigma_2", "gaussian_sigma_4"]
    rows = []
    for parser in ("strict", "lenient"):
        for name in NAMES.values():
            c = cm[(cm.model == name) & (cm.parser == parser) & (cm.language == "equal_weight_mean")].set_index("condition")
            dd = dv[(dv.model == name) & (dv.parser == parser) & (dv.language == "equal_weight_mean") &
                    (dv.metric == "E") & (dv.condition == "gaussian_sigma_4")]
            assert len(dd) == 1, (name, parser, len(dd))
            dd = dd.iloc[0]
            rows.append(dict(parser=parser, model=name, **{f"E_{k}": round(100 * c.loc[k, "E"], 1) for k in conds},
                             E_lo_base=round(100 * c.loc[BASE, "E_lo"], 1), E_hi_base=round(100 * c.loc[BASE, "E_hi"], 1),
                             sigma4_minus_base_pp=round(dd.delta_pp, 1), lo=round(dd.lo_pp, 1), hi=round(dd.hi_pp, 1),
                             holm_p=round(dd.holm_p, 4)))
    t = pd.DataFrame(rows).rename(columns={f"E_{BASE}": "E_default"})
    t.to_csv(o / "blur_table.csv", index=False)
    log("R1\n" + t.to_string(index=False))


def r2_r5(calls, gold, langs):
    keep = set(gold.index)
    out2, out3, out4 = [], [], []
    ex = OUT / "R5_example"; ex.mkdir(parents=True, exist_ok=True)
    for parser in ("lenient", "strict"):
        for key, name in NAMES.items():
            w = wide(pairs(calls[key], parser, keep))
            assert len(w) == 2938
            b = w[BASE]
            # R2
            for label, c in SETTINGS.items():
                both = b.notna() & w[c].notna()
                rev = both & (b != w[c])
                out2.append(dict(parser=parser, model=name, setting=label, decided_both=int(both.sum()),
                                 reversed=int(rev.sum()), pct=round(100 * rev.sum() / both.sum(), 1)))
            # R3
            four = [BASE, SETTINGS["Larger type"], SETTINGS["60 columns"], SETTINGS["Strong blur"]]
            sub = w[four].notna().all(axis=1)
            r3 = dict(parser=parser, model=name, matched_pairs=int(sub.sum()))
            for label in ("Larger type", "60 columns", "Strong blur"):
                r3[label] = int((sub & (b != w[SETTINGS[label]])).sum())
            out3.append(r3)
            # R4
            g = gold.loc[w.index]
            w60 = w[SETTINGS["60 columns"]]
            auto80 = b.notna()
            auto_both = b.notna() & w60.notna() & (b == w60)
            dis80 = auto80 & (b != g)
            dis_both = auto_both & (b != g)
            n = len(w)
            out4.append(dict(parser=parser, model=name, pairs=n, referred_80=int((~auto80).sum()),
                             referred_two_width=int((~auto_both).sum()), auto_disagree_80=int(dis80.sum()),
                             auto_disagree_two_width=int(dis_both.sum()),
                             per1000_referred_80=round(1000 * (~auto80).sum() / n),
                             per1000_referred_two_width=round(1000 * (~auto_both).sum() / n),
                             per1000_disagree_80=round(1000 * dis80.sum() / n),
                             per1000_disagree_two_width=round(1000 * dis_both.sum() / n)))
            # R5
            if key == "gemma4":
                pid = "u3_0775"
                if pid in w.index:
                    log(f"R5 {parser}: u3_0775 in analysed set; 80 col {w.loc[pid, BASE]}, 60 col {w.loc[pid, SETTINGS['60 columns']]}, "
                        f"gold {gold.loc[pid]}")
                else:
                    log(f"R5 {parser}: u3_0775 not in the analysed set")
                rv = w[b.notna() & w60.notna() & (b != w60)]
                rv = rv[[langs.loc[i] == "java" for i in rv.index]]
                pd.DataFrame(dict(pair_id=rv.index, choice_80=rv[BASE].values, choice_60=rv[SETTINGS["60 columns"]].values,
                                  gold=gold.loc[rv.index].values)).to_csv(ex / f"gemma4_java_reversals_{parser}.csv", index=False)
                log(f"R5 {parser}: Gemma4 Java reversals 80->60: {len(rv)}")
    for name, rows in (("R2_joint_reversals", out2), ("R3_four_display", out3), ("R4_referral_policy", out4)):
        o = OUT / name; o.mkdir(parents=True, exist_ok=True)
        t = pd.DataFrame(rows); t.to_csv(o / f"{name}.csv", index=False)
        log(name + "\n" + t.to_string(index=False))


IDENT = re.compile(r"identical|same", re.I)


def r6():
    o = OUT / "R6_unusable"; o.mkdir(parents=True, exist_ok=True)
    rows = []
    # amendment 1: the three added judges are in raw_ext48gb/ of the same run
    for run in ("raw", "raw_ext48gb"):
        for f in sorted((ROOT / "E2_E6/E5/runs/20261216_main" / run).glob("*__e5_calls.jsonl")):
            key = f.name.split("__")[0]
            per = defaultdict(Counter); progs = defaultdict(set)
            for line in open(f):
                r = json.loads(line)
                fac = r["factor"]; per[fac]["calls"] += 1
                if r["strict_choice"] is None:
                    per[fac]["no_strict_verdict"] += 1
                    if IDENT.search(r["raw_output"] or ""):
                        per[fac]["says_identical"] += 1; progs[fac].add(r["source_id"])
                if r["lenient_choice"] is None:
                    per[fac]["no_lenient_verdict"] += 1
            for fac, c in per.items():
                rows.append(dict(run=run, model=key, factor=fac, calls=c["calls"], no_strict_verdict=c["no_strict_verdict"],
                                 no_lenient_verdict=c["no_lenient_verdict"], says_identical=c["says_identical"],
                                 programs_with_identical=len(progs[fac])))
    t = pd.DataFrame(rows); t.to_csv(o / "e5_unusable_by_factor.csv", index=False)
    log("R6 E5\n" + t.to_string(index=False))
    api = ROOT / "E13_frontier_api/runs/20261219_api3/raw"
    rows = []
    for m in ("opus55", "haiku55", "sol62"):
        recs = [json.loads(x) for x in open(api / f"{m}.jsonl")]
        ref = [r for r in recs if r["refusal"] or r["stop_reason"] == "refusal"]
        cats = Counter((r.get("stop_details") or {}).get("category") for r in ref)
        sn = Counter(s for r in ref for s in (r["first"], r["second"]))
        kinds = Counter()
        for r in recs:
            if r["strict_choice"] is not None:
                continue
            t_ = (r["raw_output"] or "").strip()
            if r["refusal"] or r["stop_reason"] == "refusal":
                kinds["refusal"] += 1
            elif re.search(r"FINAL_VERDICT\W*[AB]\W*$", t_):
                kinds["text_then_final_verdict"] += 1
            elif "FINAL_VERDICT" in t_:
                kinds["verdict_elsewhere"] += 1
            else:
                kinds["no_verdict"] += 1
        rows.append(dict(model=m, calls=len(recs), refusals=len(ref), refusal_categories=dict(cats),
                         refusal_languages=dict(Counter(r["language"] for r in ref)),
                         refusal_routes=dict(Counter(r["route"] for r in ref)),
                         refusal_conditions=dict(Counter(r["condition"] for r in ref)),
                         refusal_pairs=len({r["pair"] for r in ref}), refusal_snippets=len(sn),
                         top_refusal_snippets=sn.most_common(5), no_strict_verdict=sum(r["strict_choice"] is None for r in recs),
                         no_lenient_verdict=sum(r["lenient_choice"] is None for r in recs), strict_failure_kinds=dict(kinds)))
    json.dump(rows, open(o / "e13_unusable.json", "w"), indent=1, default=str)
    for r in rows:
        log(f"R6 E13 {r}")


def main():
    lab = pd.read_csv(LABELS)
    gold = lab.set_index("protocol_pair_id").human_preference
    langs = lab.set_index("protocol_pair_id").language
    assert len(gold) == 2938
    r1()
    calls = {k: load(k) for k in NAMES}
    r2_r5(calls, gold, langs)
    r6()
    (RUN / "logs/reduce_output.log").write_text("\n".join(LOG) + "\n")
    print("E14R_REDUCE_OK")


if __name__ == "__main__":
    main()
