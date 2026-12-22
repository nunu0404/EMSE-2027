#!/usr/bin/env python3
"""Independent check of the A06, A08, A09 and A14 main numbers (separate code; no import of the analysis
scripts or of the source analysis code). Recomputes point estimates and counts from raw calls / raw rating
matrices / label files and compares them with analysis/A06, A08, A09, A14. Prints E14_CHECK_A06_A14_OK.

  A06  E2 raw JSONL (both conditions, 5 judges): conditional accuracy K/V and order-averaged accuracy (ties as
       errors and 0.5 credit) per label placement; image - source position effect (common-8 pairs); E13 label
       effects of the API judges against the E13 summary.txt text; E13 open-judge cells = E2 P0 image label effect.
  A08  split-half half-vs-all ceilings with an own implementation (sign of mean differences; Dorn-Java column from
       the corrected-label table's correct_column); Java reference-type counts; judge D within Buse/Dorn pairs.
  A09  prompt-variant raw JSONL + corrected RQ2 labels: pooled S, E, D and fixed-order flips (median of AB/BA).
  A14  kept/dropped from the snippet locator entries (not from hashes); kept/dropped mean rating and line counts
       read with the csv module.
"""
from __future__ import annotations

import csv
import io
import json
import re
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
RUN = Path(__file__).resolve().parents[1]
AN = RUN / "analysis"
LAB = ROOT / "labels_dorn_corrected"
FAIL = []
NCHK = [0]


def close(name, a, b, tol=1e-6):
    NCHK[0] += 1
    if not (abs(float(a) - float(b)) <= tol):
        FAIL.append(f"{name}: {a} vs {b}")


# ------------------------------------------------------------------ A06
def check_a06():
    acc = pd.read_csv(AN / "A06/accuracy_by_label_arrangement.csv")
    acc = acc[acc.parser == "strict"]
    fp = pd.read_csv(AN / "A06/format_x_position.csv")
    fp = fp[fp.parser == "strict"]
    key = pd.read_csv(LAB / "E2_scoring_ONLY.csv").set_index("protocol_pair_id").human_preference
    runs = {"P0": "20261217_p0_unchanged", "P0+": "20261216_main"}
    p0_image_label = {}
    for cond, rd in runs.items():
        for model in ["qwen", "gemma4", "qwen3", "gemma", "internvl3_5"]:
            rows = [json.loads(l) for l in open(ROOT / f"E2_E6/E2/runs/{rd}/raw/{model}__e2_calls.jsonl")]
            d = pd.DataFrame(rows)[["pair", "language", "code_order", "first", "second", "first_label", "route",
                                    "strict_choice", "effective_margin"]]
            d = d[d.pair.isin(key.index)]
            d["hp"] = d.pair.map(key)
            d["chosen"] = np.where(d.strict_choice.isna(), None,
                                   np.where(d.strict_choice == d.first_label, d["first"], d["second"]))
            # margin in favour of the preferred snippet: effective_margin = logit(A) - logit(B)
            hp_label = np.where(d.hp == d["first"], d.first_label, np.where(d.first_label == "A", "B", "A"))
            d["m_hp"] = np.where(hp_label == "A", 1.0, -1.0) * d.effective_margin.astype(float)
            # label placement held fixed: first=A cells and first=B cells, both code orders
            for route in ("image", "source"):
                for plc in ("A", "B"):
                    s = d[(d.route == route) & (d.first_label == plc)]
                    per = []
                    for lang, g in s.groupby("language"):
                        w = g.pivot(index="pair", columns="code_order", values=["chosen", "m_hp"])
                        hp = g.groupby("pair").hp.first().loc[w.index]
                        both = w["chosen"]["AB"].notna() & w["chosen"]["BA"].notna()
                        accd = both & (w["chosen"]["AB"] == w["chosen"]["BA"])
                        corr = accd & (w["chosen"]["AB"] == hp)
                        ms = (w["m_hp"]["AB"].astype(float) + w["m_hp"]["BA"].astype(float)) / 2
                        per.append((corr.sum() / accd.sum(), (ms > 0).mean(), (ms > 0).mean() + 0.5 * (ms == 0).mean()))
                    kv, avg, half = (100 * np.mean([p[i] for p in per]) for i in range(3))
                    r = acc[(acc.condition == cond) & (acc.model == model) & (acc.route == route)
                            & (acc.label_placement == f"first={plc}")].iloc[0]
                    close(f"A06 {cond} {model} {route} first={plc} K/V", kv, r.conditional_accuracy_K_over_V)
                    close(f"A06 {cond} {model} {route} first={plc} avg", avg, r.logit_average_accuracy_over_N)
                    close(f"A06 {cond} {model} {route} first={plc} avg tie0.5", half, r.averaged_accuracy_tie_half)
            # X = first snippet of code order AB; position / label effects
            X = d[d.code_order == "AB"].groupby("pair")["first"].first()
            d["X"] = d.pair.map(X)
            d["x"] = np.where(d.chosen.isna(), np.nan, (d.chosen == d.X) * 1.0)
            d["xpos"] = np.where(d["first"] == d.X, "XY", "YX")
            d["xlab"] = np.where(d["first"] == d.X, d.first_label, np.where(d.first_label == "A", "B", "A"))
            w = d.pivot_table(index=["pair", "language"], columns=["route", "xpos", "xlab"], values="x", aggfunc="first")
            w = w.reindex(columns=pd.MultiIndex.from_product([["image", "source"], ["XY", "YX"], ["A", "B"]]))
            comp8 = w.notna().all(axis=1)
            pos = {r: 0.5 * ((w[(r, "XY", "A")] - w[(r, "YX", "A")]) + (w[(r, "XY", "B")] - w[(r, "YX", "B")])) for r in ("image", "source")}
            lab = {r: 0.5 * ((w[(r, "XY", "A")] - w[(r, "XY", "B")]) + (w[(r, "YX", "A")] - w[(r, "YX", "B")])) for r in ("image", "source")}
            diff = (pos["image"] - pos["source"])[comp8]
            v = 100 * diff.groupby(level="language").mean().mean()
            r = fp[(fp.condition == cond) & (fp.model == model) & (fp.effect == "position_effect")].iloc[0]
            close(f"A06 {cond} {model} image-source position", v, r.image_minus_source)
            c4 = w["image"].notna().all(axis=1)
            li = 100 * lab["image"][c4].groupby(level="language").mean().mean()
            r = fp[(fp.condition == cond) & (fp.model == model) & (fp.effect == "label_effect")].iloc[0]
            close(f"A06 {cond} {model} image label effect", li, r.image)
            if cond == "P0":
                p0_image_label[model] = li
    e13 = pd.read_csv(AN / "A06/e13_label_effects.csv")
    for model, v in p0_image_label.items():
        close(f"A06 E13 open cell {model} (strict) = E2 P0 image label effect (strict)", v,
              e13[(e13.model == model) & (e13.parser == "strict")].label_effect.iloc[0], tol=1e-9)
    txt = (ROOT / "E13_frontier_api/runs/20261219_api3/analysis/summary.txt").read_text()
    block = txt.split("####")[1]   # first block = lenient primary
    for key13 in ("opus55", "haiku55", "sol62"):
        seg = block.split(f"== {key13}")[1].split("==")[0]
        val = float(re.search(r"label_effect\s+(-?[\d.]+)", seg).group(1))
        close(f"A06 E13 {key13} lenient label effect", val,
              e13[(e13.model == key13) & (e13.parser == "lenient")].label_effect.iloc[0], tol=0.006)


# ------------------------------------------------------------------ A08
def check_a08():
    raw = ROOT / "benchmarks/extracted"  # extracted from the benchmark archives by code/estimate_noise_ceiling.py (A08)
    ce = pd.read_csv(AN / "A08/ceiling_by_language_pool_bin.csv")
    ce = ce[ce.run == "corrected"]
    pairs = pd.read_csv(LAB / "rq1_pairs_9000_seed42.csv")
    tab = pd.read_csv(LAB / "tables/snippet_ratings_old_vs_corrected.csv")
    p313 = pd.read_csv(ROOT / "original_archive/data/features_and_baseline_predictions/java/pooled_313_processed.csv")
    ext = pd.read_csv(ROOT / "benchmarks/snippet_locator.csv")

    def active(m):
        return m[~np.isnan(m).all(axis=1)]
    mats = {}
    for lang in ("python", "cuda"):
        m = active(pd.read_csv(raw / f"DatasetDorn/dataset/scores/{lang}.csv", header=None).iloc[:, 1:].apply(pd.to_numeric, errors="coerce").to_numpy())
        s = ext[ext.language == lang]
        mats[(lang, "Dorn")] = (m, dict(zip(s.rq0_id, s.original_snippet_id.astype(int))))
    b = pd.read_csv(raw / "DatasetBW/oracle.csv", header=None).iloc[:, 2:].apply(pd.to_numeric, errors="coerce").to_numpy()
    s = p313[p313.dataset_name == "Buse"]
    mats[("java", "Buse")] = (b, dict(zip(s.rq0_id, s.snippet_id - 1)))
    sc = pd.read_csv(raw / "Dataset/Dataset/scores.csv").iloc[:, 1:].apply(pd.to_numeric, errors="coerce").to_numpy()
    s = p313[p313.dataset_name == "Scalabrino"]
    mats[("java", "Scalabrino")] = (sc, dict(zip(s.rq0_id, s.snippet_id - 1)))
    dj = active(pd.read_csv(raw / "DatasetDorn/dataset/scores/java.csv", header=None).iloc[:, 1:].apply(pd.to_numeric, errors="coerce").to_numpy())
    t = tab[(tab.dataset_name == "Dorn") & (tab.language == "java")]
    mats[("java", "Dorn")] = (dj, dict(zip(t.rq0_id, t.correct_column.astype(int) - 1)))
    rng = np.random.default_rng(42)
    for (lang, pool) in [("python", "Dorn"), ("cuda", "Dorn"), ("java", "Buse"), ("java", "Scalabrino"), ("java", "Dorn")]:
        m, mp = mats[(lang, pool)]
        p = pairs[pairs.language == lang]
        if lang == "java":
            p = p[(p.dataset_name_i == pool) & (p.dataset_name_j == pool)]
        i = p.snippet_i.map(mp).to_numpy().astype(int)
        j = p.snippet_j.map(mp).to_numpy().astype(int)
        full = np.nanmean(m, axis=0)
        ref = np.sign(full[i] - full[j])
        n = m.shape[0]
        e = n - (n % 2)
        h = e // 2
        res = np.zeros((1000, len(p)))
        for k in range(1000):
            perm = rng.permutation(n)
            a1 = np.nanmean(m[perm[:h]], axis=0)
            a2 = np.nanmean(m[perm[h:e]], axis=0)
            s1, s2 = np.sign(a1[i] - a1[j]), np.sign(a2[i] - a2[j])
            res[k] = 0.5 * (np.where(s1 == ref, np.where(s1 != 0, 1, .5), 0) + np.where(s2 == ref, np.where(s2 != 0, 1, .5), 0))
        for b_ in ("easy", "medium", "hard", "pooled"):
            msk = (p.difficulty == b_).to_numpy() if b_ != "pooled" else np.ones(len(p), bool)
            v = 100 * res[:, msk].mean(1).mean()
            r = ce[(ce.language == lang) & (ce.benchmark_pool == pool) & (ce.difficulty == b_)].iloc[0]
            close(f"A08 ceiling {lang}/{pool}/{b_}", v, r.half_vs_all_pct, tol=1e-6)
            NCHK[0] += 1
            if int(msk.sum()) != int(r.n_pairs):
                FAIL.append(f"A08 n pairs {lang}/{pool}/{b_}")
    # reference types
    rt = pd.read_csv(AN / "A08/java_reference_types.csv")
    j = pairs[pairs.language == "java"]
    cross = int((j.dataset_name_i != j.dataset_name_j).sum())
    ssg = int(((j.dataset_name_i == "Scalabrino") & (j.dataset_name_j == "Scalabrino") & (j.abs_z_diff < 0.5)).sum())
    close("A08 RQ1 cross-benchmark count", cross, rt[(rt.pair_set == "RQ1_8809") & (rt.ref_type == "cross_benchmark") & (rt.stratum == "all")].n_pairs.iloc[0], 0)
    close("A08 RQ1 Scalabrino small-gap count", ssg, rt[(rt.pair_set == "RQ1_8809") & (rt.ref_type == "within_Scalabrino_small_gap") & (rt.stratum == "all")].n_pairs.iloc[0], 0)
    # judge D within Buse/Dorn
    jr = pd.read_csv(AN / "A08/judge_java_by_reference_type.csv")
    pp = pd.read_csv(ROOT / "E1_text_vs_image/results_dornfix/paired.csv", low_memory=False)
    pp = pp[(pp.scope == "full") & (pp.language == "java")].merge(
        j[["protocol_pair_id", "dataset_name_i", "dataset_name_j"]], on="protocol_pair_id")
    bd = pp[(pp.dataset_name_i == pp.dataset_name_j) & pp.dataset_name_i.isin(["Buse", "Dorn"])]
    for (model), g in bd.groupby("model_key"):
        for arm, lab_ in (("text", "text"), ("image_rerun", "image"), ("image_archive", "archive")):
            r = jr[(jr.model == model) & (jr.input == lab_) & (jr.subset == "within_Buse_or_Dorn")].iloc[0]
            close(f"A08 D within Buse/Dorn {model} {lab_}", 100 * g[f"{arm}_avg_correct"].astype(bool).mean(), r.average_accuracy_pct)


# ------------------------------------------------------------------ A09
def check_a09():
    cm = pd.read_csv(AN / "A09/cell_metrics_corrected.csv")
    fl = pd.read_csv(AN / "A09/flip_rates_corrected.csv")
    lab = pd.read_csv(LAB / "rq2_pairs_3000_seed42.csv").set_index("protocol_pair_id")
    keep = set(lab.index)
    src = {"qwen25vl7b": ROOT / "original_archive/results/rq2_reliability/raw_inference/grid/raw/Qwen__Qwen2.5-VL-7B-Instruct__image_only__promptB__seed42__full_20260721.jsonl",
           "gemma4": ROOT / "original_archive/results/rq2_reliability/reduced_grid_3models/gemma4/raw_calls/gemma4_12b_reduced_raw.jsonl"}
    cols = ["pair_id", "order", "parsed_choice", "snippet_first", "snippet_second", "margin", "language"]
    for mk, p0 in src.items():
        frames = []
        recs = []
        with open(p0) as f:
            for line in f:
                o = json.loads(line)
                if o.get("condition") == "monokai_dark__fs20__wrap80__lnon":
                    recs.append({c: o.get(c) for c in cols})
        frames.append(pd.DataFrame(recs).assign(prompt="P0"))
        for pid in ("P1", "P2", "P3"):
            for lang in ("java", "python", "cuda"):
                rr = [json.loads(l) for l in open(ROOT / f"results/prompt_variants/raw_calls/{mk}/{pid}_{lang}.jsonl") if l.strip()]
                frames.append(pd.DataFrame([{c: o.get(c) for c in cols} for o in rr]).assign(prompt=pid))
        c = pd.concat(frames)
        c = c[c.pair_id.isin(keep)].copy()
        c["sel"] = np.where(c.parsed_choice == "A", c.snippet_first, np.where(c.parsed_choice == "B", c.snippet_second, None))
        sel = {}
        for pid, g in c.groupby("prompt"):
            ab = g[g.order == "AB"].set_index("pair_id")
            ba = g[g.order == "BA"].set_index("pair_id").loc[ab.index]
            hp = lab.human_preference.loc[ab.index]
            si = lab.snippet_i.loc[ab.index]
            valid = ab.sel.notna() & ba.sel.notna() & (ab.sel == ba.sel)
            corr = valid & (ab.sel == hp)
            cc = (ab.margin.astype(float) - ba.margin.astype(float)) / 2
            dcorr = ((cc > 0) & (si == hp)) | ((cc < 0) & (si != hp))
            lang = ab.language
            S = 100 * (~valid).groupby(lang).mean().mean()
            E = 100 * corr.groupby(lang).mean().mean()
            D = 100 * dcorr.groupby(lang).mean().mean()
            r = cm[(cm.model_key == mk) & (cm.prompt_id == pid) & (cm.language == "pooled")].iloc[0]
            close(f"A09 {mk} {pid} S", S, r.swap_error)
            close(f"A09 {mk} {pid} E", E, r.effective_accuracy)
            close(f"A09 {mk} {pid} D", D, r.order_avg_accuracy)
            sel[pid] = (ab.sel, ba.sel, lang)
        for pid in ("P1", "P2", "P3"):
            meds = []
            for lang_ in ("java", "python", "cuda"):
                fr = []
                for k in (0, 1):
                    a0, a1 = sel["P0"][k], sel[pid][k].loc[sel["P0"][k].index]
                    m = (sel["P0"][2] == lang_) & a0.notna() & a1.notna()
                    fr.append(100 * (a0[m] != a1[m]).mean())
                meds.append(np.median(fr))
            r = fl[(fl.model_key == mk) & (fl.prompt_id == pid) & (fl.language == "pooled")].iloc[0]
            close(f"A09 {mk} {pid} flip median pooled", np.mean(meds), r.flip_median)


# ------------------------------------------------------------------ A14
def check_a14():
    s = pd.read_csv(AN / "A14/kept_vs_dropped_summary.csv")
    comp = pd.read_csv(AN / "A14/pool_composition.csv")
    loc = pd.read_csv(ROOT / "benchmarks/snippet_locator.csv")
    dl = ROOT / "benchmarks/downloads"
    kept_entries = set(loc.entry[~loc.rq0_id.str.startswith("jnew_")])  # without the 108 further Java snippets of E15
    zb, zd, zs = (zipfile.ZipFile(dl / n) for n in ("DatasetBW.zip", "DatasetDorn.zip", "Dataset.zip"))

    def rows_of(z, name, skip_header):
        rdr = list(csv.reader(io.StringIO(z.read(name).decode("utf-8", "replace"))))
        return rdr[1:] if skip_header else rdr

    def colmean(rows, col):
        v = []
        for r in rows:
            try:
                v.append(float(r[col]))
            except (ValueError, IndexError):
                pass
        return np.mean(v)
    bw = rows_of(zb, "oracle.csv", False)
    dj = rows_of(zd, "dataset/scores/java.csv", False)
    sc = rows_of(zs, "Dataset/scores.csv", True)
    spec = {"Buse": [(f"snippets/{k}.jsnp", zb, colmean(bw, k + 1)) for k in range(1, 101)],
            "Dorn": [(f"dataset/snippets/java/{k}.jsnp", zd, colmean(dj, k - 100)) for k in range(101, 222)],
            "Scalabrino": [(f"Dataset/Snippets/{k}.jsnp", zs, colmean(sc, k)) for k in range(1, 201)]}
    for bench, items in spec.items():
        kept = [e in kept_entries for e, _, _ in items]
        n_kept = sum(kept)
        close(f"A14 {bench} kept", n_kept, comp[comp.benchmark == bench].kept.iloc[0] if bench != "Dorn"
              else comp[(comp.benchmark == "Dorn") & (comp.language == "java")].kept.iloc[0], 0)
        rk = [m for (e, _, m), k in zip(items, kept) if k]
        rd = [m for (e, _, m), k in zip(items, kept) if not k]
        r = s[(s.benchmark == bench) & (s.feature == "mean_rating")].iloc[0]
        close(f"A14 {bench} kept mean rating", np.mean(rk), r.kept_mean, 1e-9)
        close(f"A14 {bench} dropped mean rating", np.mean(rd), r.dropped_mean, 1e-9)
        nl = []
        for (e, z, _), k in zip(items, kept):
            t = z.read(e).decode("utf-8").replace("\r\n", "\n").replace("\r", "\n")
            nl.append((k, sum(1 for l in t.split("\n") if l.strip())))
        r = s[(s.benchmark == bench) & (s.feature == "nonempty_lines")].iloc[0]
        close(f"A14 {bench} kept nonempty lines", np.mean([n for k, n in nl if k]), r.kept_mean, 1e-9)
        close(f"A14 {bench} dropped nonempty lines", np.mean([n for k, n in nl if not k]), r.dropped_mean, 1e-9)


def main():
    for f in (check_a06, check_a08, check_a09, check_a14):
        n0 = NCHK[0]
        f()
        print(f"{f.__name__}: {NCHK[0] - n0} comparisons, failures so far {len(FAIL)}", flush=True)
    if FAIL:
        print("\n".join(FAIL))
        print(f"E14_CHECK_A06_A14_FAIL {len(FAIL)} of {NCHK[0]}")
        sys.exit(1)
    print(f"{NCHK[0]} comparisons, all within tolerance")
    print("E14_CHECK_A06_A14_OK")


if __name__ == "__main__":
    main()
