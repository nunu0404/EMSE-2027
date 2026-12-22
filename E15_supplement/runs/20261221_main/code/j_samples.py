#!/usr/bin/env python3
"""J1: full-eligible Java pair sample and control sample (CPU; no model output is read).

Original algorithm (experiments/rq0_viability/scripts/prepare_stage3_full_selected.py::build_full_pair_set, which wrote
the Java 3,000 of rq1_pairs_9000_seed42.csv; the same
sample_rows logic is in original_archive/code/00_data_preparation/build_pair_sets.py):
  ids sorted; all itertools.combinations; z within study (population SD); |dz| >= 1 easy, >= 0.5 medium, >= 0.2 hard,
  below 0.2 or dz == 0 dropped; rng = random.Random(42); for level in easy, medium, hard:
  rng.sample(level_rows, 1000).
Check 0: that literal algorithm on the 313 used snippets with the ORIGINAL (uncorrected) z reproduces the 3,000 pairs.

Here (protocol section 4 and amendment J): same enumeration, strata, seed and stratum order, on the eligible pool with
z recomputed within study over all eligible snippets; pairs of identical whitespace-normalised source are dropped;
per stratum the draw is perm = rng.sample(level_rows, len(level_rows)) (one uniformly random order of ALL candidate
pairs of the stratum, same Random(42) stream, strata in the original order).  The position of a pair in perm is its
priority.  Full-eligible sample = the first 1,000 of perm.  Control sample = the first 1,000 of perm whose two snippets
are both among the 313 used snippets.  So both samples use the same strata (same z) and the same priorities.

Outputs: pairs_union.csv (no rating, stratum or preference; read by the call builder), scoring_ONLY/java_pairs_scoring.csv,
composition tables, samples_log.json.  Prints J_SAMPLES_OK.
"""
_REPRO_ROOT = __import__("os").environ.get("REPRO_ROOT") or __import__("os").path.normpath(__import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "../../../.."))  # package root
import csv, hashlib, itertools, json, random, sys
from pathlib import Path
import pandas as pd
sys.dont_write_bytecode = True
RUN = Path(__file__).resolve().parents[1]
EXP = Path(_REPRO_ROOT + "")
J0 = RUN / "analysis/J0_candidates"
OUT = RUN / "analysis/J1_samples"
LEVELS = ["easy", "medium", "hard"]
SEED, TARGET = 42, 1000

def difficulty(d):
    return "easy" if d >= 1.0 else "medium" if d >= 0.5 else "hard" if d >= 0.2 else "exclude"

def candidates(ids, z, ws=None):
    rows, dropped_same_source = [], 0
    for a, b in itertools.combinations(sorted(ids), 2):
        diff = z[a] - z[b]; lev = difficulty(abs(diff))
        if lev == "exclude" or diff == 0:
            continue
        if ws is not None and ws[a] == ws[b]:
            dropped_same_source += 1; continue
        rows.append({"snippet_i": a, "snippet_j": b, "z_i": z[a], "z_j": z[b], "abs_z_diff": abs(diff), "stratum": lev,
                     "human_preference": a if diff > 0 else b})
    return rows, dropped_same_source

def main():
    log = {}
    # check 0: literal original algorithm reproduces the archived 3,000 Java pairs
    old = pd.read_csv(EXP / "original_archive/data/features_and_baseline_predictions/java/pooled_313_processed.csv", usecols=["rq0_id", "human_score_z_within_dataset"])
    zold = dict(zip(old.rq0_id, old.human_score_z_within_dataset.astype(float)))
    rows, _ = candidates(list(zold), zold)
    rng = random.Random(SEED); sel = []
    for lev in LEVELS:
        lr = [r for r in rows if r["stratum"] == lev]
        sel += rng.sample(lr, TARGET) if len(lr) > TARGET else lr
    arch = pd.read_csv(EXP / "original_archive/data/pairs/rq1_pairs_9000_seed42.csv"); arch = arch[arch.language == "java"]
    mine = {(r["snippet_i"], r["snippet_j"], r["stratum"]) for r in sel}
    theirs = set(zip(arch.snippet_i, arch.snippet_j, arch.difficulty))
    log["check0_original_algorithm_reproduces_archived_3000"] = {"mine": len(mine), "archive": len(theirs), "identical": len(mine & theirs)}
    assert mine == theirs and len(mine) == 3000

    el = pd.read_csv(J0 / "java_eligible_snippets.csv")
    sc = pd.read_csv(J0 / "scoring_ONLY/java_ratings_eligible.csv")
    assert set(el.snippet) == set(sc.snippet) and el.snippet.is_unique
    z = dict(zip(sc.snippet, sc.z_within_study_eligible.astype(float)))
    ws = dict(zip(el.snippet, el.ws_hash)); new = dict(zip(el.snippet, el.is_new)); bench = dict(zip(el.snippet, el.benchmark))
    rows, dropped = candidates(list(z), z, ws)
    log["pool"] = {"eligible_snippets": len(z), "new": int(sum(new.values())), "candidate_pairs": len(rows),
                   "pairs_dropped_identical_normalised_source": dropped}
    rng = random.Random(SEED)
    out = []
    cand_counts = []
    for lev in LEVELS:
        lr = [r for r in rows if r["stratum"] == lev]
        perm = rng.sample(lr, len(lr))
        nfull = nctl = 0
        n_old_pool = sum(1 for r in lr if not new[r["snippet_i"]] and not new[r["snippet_j"]])
        cand_counts.append({"stratum": lev, "candidates_full_eligible": len(lr), "candidates_within_313": n_old_pool})
        for pr, r in enumerate(perm):
            both_old = not new[r["snippet_i"]] and not new[r["snippet_j"]]
            in_full = pr < TARGET
            in_ctl = both_old and nctl < TARGET
            nfull += in_full; nctl += in_ctl
            if in_full or in_ctl:
                out.append(dict(r, priority=pr, in_full=in_full, in_control=in_ctl))
        assert nfull == TARGET and nctl == TARGET, (lev, nfull, nctl)
    df = pd.DataFrame(out)
    df["pair_id"] = "jp__" + df.snippet_i + "__" + df.snippet_j
    df["benchmark_i"] = df.snippet_i.map(bench); df["benchmark_j"] = df.snippet_j.map(bench)
    df["n_new_snippets"] = df.snippet_i.map(new).astype(int) + df.snippet_j.map(new).astype(int)
    df["source_relation"] = (df.benchmark_i == df.benchmark_j).map({True: "same_source", False: "cross_source"})
    assert df.pair_id.is_unique and (df[df.in_control].n_new_snippets == 0).all()

    # overlap with existing pair files (unordered ids)
    key = lambda a, b: frozenset((a, b))  # noqa: E731
    kept = pd.read_csv(EXP / "labels_dorn_corrected/rq1_pairs_9000_seed42.csv"); kept = kept[kept.language == "java"]
    orig = pd.read_csv(EXP / "original_archive/data/pairs/rq1_pairs_9000_seed42.csv"); orig = orig[orig.language == "java"]
    kset = {key(a, b) for a, b in zip(kept.snippet_i, kept.snippet_j)}
    oset = {key(a, b) for a, b in zip(orig.snippet_i, orig.snippet_j)}
    assert len(kset) == 2809 and len(oset) == 3000
    k883 = pd.read_csv(RUN / "calls/g1_pairs.csv"); k883 = k883[k883.language == "java"]
    gset = {key(a, b) for a, b in zip(k883.snippet_i, k883.snippet_j)}
    df["in_existing_2809"] = [key(a, b) in kset for a, b in zip(df.snippet_i, df.snippet_j)]
    df["in_excluded_191"] = [key(a, b) in (oset - kset) for a, b in zip(df.snippet_i, df.snippet_j)]
    df["in_g1_883_java"] = [key(a, b) in gset for a, b in zip(df.snippet_i, df.snippet_j)]

    OUT.mkdir(parents=True, exist_ok=True); (OUT / "scoring_ONLY").mkdir(exist_ok=True)
    df = df.sort_values(["pair_id"]).reset_index(drop=True)
    df[["pair_id", "snippet_i", "snippet_j", "in_full", "in_control"]].to_csv(OUT / "pairs_union.csv", index=False)
    df.to_csv(OUT / "scoring_ONLY/java_pairs_scoring.csv", index=False)
    pd.DataFrame(cand_counts).to_csv(OUT / "candidate_counts.csv", index=False)

    comp = []
    for name, col in (("full_eligible", "in_full"), ("control_313", "in_control")):
        s = df[df[col]]
        for lev in LEVELS + ["ALL"]:
            t = s if lev == "ALL" else s[s.stratum == lev]
            comp.append({"sample": name, "stratum": lev, "pairs": len(t),
                         "new_snippets_0": int((t.n_new_snippets == 0).sum()), "new_snippets_1": int((t.n_new_snippets == 1).sum()),
                         "new_snippets_2": int((t.n_new_snippets == 2).sum()),
                         "same_source": int((t.source_relation == "same_source").sum()), "cross_source": int((t.source_relation == "cross_source").sum()),
                         "in_existing_2809": int(t.in_existing_2809.sum()), "in_excluded_191": int(t.in_excluded_191.sum()),
                         "in_g1_883_java": int(t.in_g1_883_java.sum()), "also_in_other_sample": int((t.in_full & t.in_control).sum()),
                         "unique_snippets": len(set(t.snippet_i) | set(t.snippet_j)),
                         "unique_new_snippets": len({x for x in set(t.snippet_i) | set(t.snippet_j) if new[x]})})
    comp = pd.DataFrame(comp); comp.to_csv(OUT / "composition.csv", index=False)
    bp = []
    for name, col in (("full_eligible", "in_full"), ("control_313", "in_control")):
        s = df[df[col]].copy()
        s["benchmarks"] = ["-".join(sorted((a, b))) for a, b in zip(s.benchmark_i, s.benchmark_j)]
        g = s.groupby(["stratum", "benchmarks"]).size().rename("pairs").reset_index(); g.insert(0, "sample", name); bp.append(g)
    pd.concat(bp).to_csv(OUT / "composition_by_benchmark_pair.csv", index=False)
    log["union_pairs"] = len(df); log["in_both_samples"] = int((df.in_full & df.in_control).sum())
    log["composition"] = comp.to_dict("records"); log["candidate_counts"] = cand_counts
    log["sha256"] = {f: hashlib.sha256((OUT / f).read_bytes()).hexdigest() for f in ("pairs_union.csv", "scoring_ONLY/java_pairs_scoring.csv")}
    (OUT / "samples_log.json").write_text(json.dumps(log, indent=2) + "\n")
    print(json.dumps(log, indent=2)); print(comp.to_string()); print("J_SAMPLES_OK")

if __name__ == "__main__":
    main()
