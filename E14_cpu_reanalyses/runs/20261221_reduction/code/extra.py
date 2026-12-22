"""Amendment 2 analyses R7-R12 (see ../protocol_amendment_2.md). Existing outputs only."""
import csv
import hashlib
import json
import re
import shutil
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import reduce as RD  # noqa: E402  (constants and grid loader of R1-R6)

ROOT, OUT, GRID, BASE = RD.ROOT, RD.OUT, RD.GRID, RD.BASE
LAB = ROOT / "labels_dorn_corrected"
PKG = ROOT / "original_archive"          # read only: rendered images of the archived package
W60 = RD.SETTINGS["60 columns"]
LOG = []


def log(s):
    print(s, flush=True)
    LOG.append(str(s))


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def r7():
    o = OUT / "R7_larger_type"; o.mkdir(parents=True, exist_ok=True)
    dv = pd.read_csv(GRID / "analysis_dornfix/delta_vs_baseline.csv")
    d = dv[(dv.condition == RD.SETTINGS["Larger type"]) & (dv.language == "equal_weight_mean")].copy()
    d = d[["model", "parser", "metric", "delta_pp", "lo_pp", "hi_pp", "holm_p"]]
    cov = d[d.metric == "S"].copy()
    cov[["delta_pp", "lo_pp", "hi_pp"]] = -cov[["delta_pp", "hi_pp", "lo_pp"]].to_numpy()
    cov["metric"] = "coverage (= -S)"
    t = pd.concat([cov, d[d.metric.isin(["E", "D"])]]).round(4).sort_values(["parser", "metric", "model"])
    t.to_csv(o / "larger_type_vs_default.csv", index=False)
    log("R7\n" + t.to_string(index=False))


def norm(s):
    return " ".join(str(s).split())


def r8():
    o = OUT / "R8_samples"; o.mkdir(parents=True, exist_ok=True)
    sn = pd.read_csv(LAB / "snippets_552_with_human_ratings.csv")
    code = dict(zip(sn.rq0_id, sn.raw_code)); lang = dict(zip(sn.rq0_id, sn.language))
    sets = {}
    for tag, base in (("original", LAB / "original"), ("corrected", LAB)):
        r1 = pd.read_csv(base / "rq1_pairs_9000_seed42.csv")
        r2 = pd.read_csv(base / "rq2_pairs_3000_seed42.csv")
        e3 = pd.read_csv(base / "E3_scoring_ONLY.csv").merge(
            pd.read_csv(LAB / "original/rq1_pairs_9000_seed42.csv")[["protocol_pair_id", "snippet_i", "snippet_j"]],
            on="protocol_pair_id", how="left", validate="one_to_one")
        e2 = pd.read_csv(base / "E2_scoring_ONLY.csv")
        assert e3.snippet_i.notna().all()
        assert set(e2.protocol_pair_id) == set(e3.protocol_pair_id), "E2 and E3 pair sets differ"
        sets[(tag, "main")] = r1; sets[(tag, "grid")] = r2; sets[(tag, "label_transcription")] = e3
    rows = []
    for (tag, name), d in sets.items():
        ids = pd.unique(pd.concat([d.snippet_i, d.snippet_j]))
        for lg in ("all", "java", "python", "cuda"):
            dd = d if lg == "all" else d[[lang[a] == lg for a in d.snippet_i]]
            s = pd.unique(pd.concat([dd.snippet_i, dd.snippet_j]))
            rows.append(dict(labels=tag, sample=name, language=lg, pairs=len(dd), unique_snippets=len(s),
                             unique_normalised_sources=len({norm(code[x]) for x in s})))
        assert all(lang[a] == lang[b] for a, b in zip(d.snippet_i, d.snippet_j))
    t = pd.DataFrame(rows); t.to_csv(o / "unique_snippets.csv", index=False)
    log("R8 unique snippets\n" + t.to_string(index=False))
    inc = []
    for tag in ("original", "corrected"):
        m, g, l = (set(sets[(tag, k)].pair_id) for k in ("main", "grid", "label_transcription"))
        inc.append(dict(labels=tag, grid_in_main=f"{len(g & m)}/{len(g)}", label_in_grid=f"{len(l & g)}/{len(l)}",
                        label_in_main=f"{len(l & m)}/{len(l)}"))
    # corrected sets are subsets of the original sets
    for k in ("main", "grid", "label_transcription"):
        a, b = set(sets[("corrected", k)].pair_id), set(sets[("original", k)].pair_id)
        inc.append(dict(labels=f"corrected {k} within original {k}", grid_in_main=f"{len(a & b)}/{len(a)}",
                        label_in_grid="", label_in_main=""))
    t2 = pd.DataFrame(inc); t2.to_csv(o / "inclusion.csv", index=False)
    log("R8 inclusion\n" + t2.to_string(index=False))
    # E3 images = unique snippets of the 900 pairs (jobs.csv)
    jobs = pd.read_csv(ROOT / "E2_E6/E3/jobs.csv")
    e3img = set(jobs["first"]) | set(jobs["second"])
    kept = set(sets[("corrected", "label_transcription")].snippet_i) | set(sets[("corrected", "label_transcription")].snippet_j)
    log(f"R8 E3 jobs.csv: {jobs.pair.nunique()} pairs, {len(e3img)} unique snippets (= images); "
        f"snippets of the 883 retained pairs: {len(kept)}, all among the E3 images: {kept <= e3img}")
    # E5 programs
    progs = {json.loads(x)["source_id"] for x in open(ROOT / "E2_E6/E5/runs/20261216_main/raw/qwen__e5_calls.jsonl")}
    log(f"R8 E5 programs {len(progs)}, in the 552 snippets: {len(progs & set(sn.rq0_id))}, "
        f"per language {dict(Counter(lang[p] for p in progs if p in lang))}")


def r9():
    o = OUT / "R9_fig5"; (o / "images").mkdir(parents=True, exist_ok=True)
    lab = pd.read_csv(LAB / "rq2_pairs_3000_seed42.csv").set_index("protocol_pair_id")
    sn = pd.read_csv(LAB / "snippets_552_with_human_ratings.csv").set_index("rq0_id")
    calls = {}
    for cond in (BASE, W60):
        f = [x.strip() for x in open(RD.CALLS / "queue.txt") if cond in x][0]
        for line in open(RD.CALLS / f):
            c = json.loads(line)
            calls[c["call_id"]] = [x for x in c["content"] if x["type"] == "image"]
        raw = {}
        for line in open(RD.RAW["gemma4"] / f"gemma4__{f}"):
            r = json.loads(line); raw[r["call_id"]] = r
        calls[("raw", cond)] = raw
    rows = []
    for pid in lab.index:
        if lab.loc[pid, "language"] != "java":
            continue
        rec = {}
        for cond in (BASE, W60):
            for order in ("AB", "BA"):
                cid = f"{cond}|{pid}|{order}"
                r = calls[("raw", cond)][cid]
                rec[(cond, order)] = r
        def dec(cond, p):
            a, b = rec[(cond, "AB")], rec[(cond, "BA")]
            sa = a["snippet_first"] if a[f"{p}_choice"] == "A" else a["snippet_second"] if a[f"{p}_choice"] == "B" else None
            sb = b["snippet_first"] if b[f"{p}_choice"] == "A" else b["snippet_second"] if b[f"{p}_choice"] == "B" else None
            return sa if sa is not None and sa == sb else None
        rev = all(dec(BASE, p) and dec(W60, p) and dec(BASE, p) != dec(W60, p) for p in ("strict", "lenient"))
        if not rev and pid != "u3_0775":
            continue
        i, j = lab.loc[pid, "snippet_i"], lab.loc[pid, "snippet_j"]
        row = dict(pair_id=pid, snippet_i=i, snippet_j=j, dataset_i=lab.loc[pid, "dataset_name_i"],
                   dataset_j=lab.loc[pid, "dataset_name_j"],
                   mean_rating_i=sn.loc[i, "human_mean_score"], mean_rating_j=sn.loc[j, "human_mean_score"],
                   z_i=lab.loc[pid, "human_score_i_z"], z_j=lab.loc[pid, "human_score_j_z"],
                   higher_rated=lab.loc[pid, "human_preference"], reverses_both_parsers=rev)
        for cond, tagc in ((BASE, "80"), (W60, "60")):
            row[f"decision_{tagc}_strict"] = dec(cond, "strict"); row[f"decision_{tagc}_lenient"] = dec(cond, "lenient")
            for order in ("AB", "BA"):
                r = rec[(cond, order)]
                row[f"{tagc}_{order}_first"] = r["snippet_first"]
                row[f"{tagc}_{order}_raw"] = r["raw_output"]
                row[f"{tagc}_{order}_strict"] = r["strict_choice"]
                row[f"{tagc}_{order}_lenient"] = r["lenient_choice"]
        rows.append(row)
    t = pd.DataFrame(rows); t.to_csv(o / "gemma4_java_reversal_cases.csv", index=False)
    log(f"R9 Gemma4 Java pairs reversing 80->60 under both parsers: {int(t.reverses_both_parsers.sum())}")
    u = t[t.pair_id == "u3_0775"].iloc[0]
    log("R9 u3_0775\n" + u.to_string())
    need = sorted({x["path"] for c in (BASE, W60) for order in ("AB", "BA") for x in calls[f"{c}|u3_0775|{order}"]})
    if not all((PKG / x).is_file() for x in need):  # package: the archive images are not shipped
        log(f"R9 images: skipped, {len(need)} archive images not present; u3_0775_images.csv is kept as shipped")
        return
    img = []
    for cond in (BASE, W60):
        for order in ("AB", "BA"):
            for k, im in enumerate(calls[f"{cond}|u3_0775|{order}"]):
                p = PKG / im["path"]
                assert sha(p) == im["sha256"], p
                img.append(dict(condition=cond, order=order, position=["first", "second"][k], path=im["path"], sha256=im["sha256"]))
    for im in {x["path"] for x in img}:
        dst = o / "images" / (Path(im).parent.name + "__" + Path(im).name)
        shutil.copy2(PKG / im, dst)
    pd.DataFrame(img).to_csv(o / "u3_0775_images.csv", index=False)
    log("R9 images\n" + pd.DataFrame(img).to_string(index=False))


def r10():
    o = OUT / "R10_examples"; o.mkdir(parents=True, exist_ok=True)
    out = {"rules": {
        "E5": "class 'says_identical' = no strict verdict (response is not exactly one line 'FINAL_VERDICT: A' or "
              "'FINAL_VERDICT: B' after stripping) and regex /identical|same/i matches the raw output; otherwise "
              "'other_no_verdict'. Denominator: 600 calls per judge and factor (300 programs x 2 orders).",
        "E13": "refusal = refusal flag or stop_reason 'refusal'; among other responses without a strict verdict: "
               "'text_then_final_verdict' = stripped output ends with FINAL_VERDICT followed by A or B (regex "
               "FINAL_VERDICT\\W*[AB]\\W*$); 'verdict_elsewhere' = contains FINAL_VERDICT elsewhere; 'no_verdict' = "
               "otherwise. Denominator: 10,596 calls per judge."}}
    ex = {}
    for f in [ROOT / "E2_E6/E5/runs/20261216_main/raw/gemma4__e5_calls.jsonl"]:
        recs = sorted((json.loads(x) for x in open(f)), key=lambda r: r["call_id"])
        for r in recs:
            if r["strict_choice"] is None:
                k = "says_identical" if RD.IDENT.search(r["raw_output"] or "") else "other_no_verdict"
                ex.setdefault(("gemma4_E5", k), []).append(r)
    for m in ("opus55", "haiku55"):
        recs = sorted((json.loads(x) for x in open(ROOT / f"E13_frontier_api/runs/20261219_api3/raw/{m}.jsonl")),
                      key=lambda r: r["call_id"])
        for r in recs:
            if r["refusal"] or r["stop_reason"] == "refusal":
                ex.setdefault((m, "refusal"), []).append(r)
            elif r["strict_choice"] is None:
                t = (r["raw_output"] or "").strip()
                k = ("text_then_final_verdict" if re.search(r"FINAL_VERDICT\W*[AB]\W*$", t) else
                     "verdict_elsewhere" if "FINAL_VERDICT" in t else "no_verdict")
                ex.setdefault((m, k), []).append(r)
    out["classes"] = []
    for (m, k), rs in sorted(ex.items()):
        out["classes"].append(dict(source=m, cls=k, n=len(rs), examples=[
            dict(call_id=r["call_id"], raw_output=r["raw_output"], stop_reason=r.get("stop_reason"),
                 stop_details=r.get("stop_details"), factor=r.get("factor"), condition=r.get("condition"),
                 language=r.get("language"), route=r.get("route")) for r in rs[:3]]))
        log(f"R10 {m} {k}: n = {len(rs)}")
    json.dump(out, open(o / "representative_responses.json", "w"), indent=1, ensure_ascii=False)


def r11():
    o = OUT / "R11_supplement"; o.mkdir(parents=True, exist_ok=True)
    src = {"E10": ROOT / "E10_glyph_vs_layout/runs/20261219_main/analysis_dornfix",
           "E9_gemma4": ROOT / "E9_self_legibility/runs/20261218_main/analysis_dornfix",
           "E9X_internvl3_5": ROOT / "E9_self_legibility/runs/20261219_internvl3_5/analysis_dornfix"}
    files = {"E10": ["screen_metrics.csv", "contrasts.csv", "against_chance.csv", "flips.csv", "validation.log"],
             "E9_gemma4": ["transcript_summary.csv", "transcript_contrasts.csv", "acceptance_groups.csv", "transitions.csv"],
             "E9X_internvl3_5": ["transcript_contrasts.csv", "acceptance_groups.csv", "failure_table.csv"]}
    rows = []
    for k, fs in files.items():
        (o / k).mkdir(exist_ok=True)
        for f in fs:
            p = src[k] / f
            if not p.exists():
                log(f"R11 missing {p}"); continue
            shutil.copy2(p, o / k / f)
            rows.append(dict(set=k, source=str(p.relative_to(ROOT)), sha256=sha(p)))
    pd.DataFrame(rows).to_csv(o / "files.csv", index=False)
    log(f"R11 copied {len(rows)} files")


def r12():
    o = OUT / "R12_within_dataset"; o.mkdir(parents=True, exist_ok=True)
    lab = pd.read_csv(LAB / "rq2_pairs_3000_seed42.csv")
    gold = lab.set_index("protocol_pair_id").human_preference
    cross = set(lab[(lab.language == "java") & (lab.dataset_name_i != lab.dataset_name_j)].protocol_pair_id)
    rows = []
    for key, name in RD.NAMES.items():
        d = RD.load(key)
        w = RD.wide(RD.pairs(d, "strict", set(gold.index)))
        g = gold.loc[w.index]
        def outcome(c):
            return np.where(w[c].isna(), "deferred", np.where(w[c] == g, "correct", "incorrect"))
        ch = pd.Series(outcome(BASE) != outcome(W60), index=w.index)
        sub = ~w.index.isin(cross)
        rows.append(dict(model=name, pairs_all=len(w), changed_all=int(ch.sum()), pairs_within=int(sub.sum()),
                         changed_within=int(ch[sub].sum()), cross_dataset_java_pairs=len(cross)))
    t = pd.DataFrame(rows); t.to_csv(o / "width_changes_within_dataset.csv", index=False)
    log("R12\n" + t.to_string(index=False))
    want = {"Qwen2.5-VL-7B": 659, "Qwen3-VL-8B": 988, "Gemma-3-12B": 1020, "Gemma4-12B": 914, "InternVL3.5-8B": 949}
    assert all(want[r["model"]] == r["changed_all"] for r in rows), "R12 does not reproduce Table 12"
    log("R12 reproduces Table 12 on all 2,938 pairs")


def main():
    r7(); r8(); r9(); r10(); r11(); r12()
    (RD.RUN / "logs/extra_output.log").write_text("\n".join(LOG) + "\n")
    print("E14R_EXTRA_OK")


if __name__ == "__main__":
    main()
