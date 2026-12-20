#!/usr/bin/env python3
"""E9 evaluation (CPU). Source text and human preference are opened here only, after inference.
DORNFIX copy of ../e9_analyze.py (changes marked DORNFIX): the snippet file and the RQ2 pair file are read from the
directory in the environment variable LABEL_DIR (no default); pair-set sizes are taken from that pair file; the
archived-totals check uses the archive only for languages whose pair set is complete and adds a label-free check.
usage: LABEL_DIR=<dir> e9_analyze.py --out <analysis_dornfix|analysis_dornfix_original> [--raw raw] [--tag main] [--allow-partial]
Token rule: the `score` function of inputs/legibility.py is loaded from that file (not re-typed).
Bootstrap as in inputs/legibility.py: same-source groups (whitespace-normalised code) per language, multinomial group
weights, 2,000 replicates, seed 20261217; pairs get the product of their two end-point weights."""
import argparse, ast, json, os, re, sys
from collections import Counter
from pathlib import Path
import numpy as np, pandas as pd
from rapidfuzz.distance import Levenshtein
RUN = Path(__file__).resolve().parents[2]; EXP = RUN.parents[2]; PKG = EXP / "original_archive"; RQ = PKG / "results/rq2_reliability"  # DORNFIX: copy lives in code/dornfix/
LABEL_DIR = Path(os.environ["LABEL_DIR"])  # DORNFIX: label files (snippets_552_with_human_ratings.csv, rq2_pairs_3000_seed42.csv)
ap = argparse.ArgumentParser(); ap.add_argument("--raw", default="raw"); ap.add_argument("--tag", default="main"); ap.add_argument("--out", required=True)  # DORNFIX: no default
ap.add_argument("--allow-partial", action="store_true"); A = ap.parse_args()
OUT = RUN / A.out; assert OUT.resolve() != (RUN / "analysis").resolve(), "DORNFIX: never write into analysis/"; OUT.mkdir(exist_ok=True); log = []
def say(*x): log.append(" ".join(str(i) for i in x)); print(log[-1], flush=True)
say(f"DORNFIX: LABEL_DIR={LABEL_DIR}")  # DORNFIX
# ---- shared token rule from inputs/legibility.py
src_py = (RUN.parents[1] / "inputs/legibility.py").read_text()
fn = next(n for n in ast.walk(ast.parse(src_py)) if isinstance(n, ast.FunctionDef) and n.name == "score")
ns = {"Counter": Counter, "re": re}; exec(compile(ast.Module([fn], []), "legibility.py:score", "exec"), ns); score = ns["score"]
TOK = re.compile(r'[A-Za-z_][A-Za-z_0-9]*|\d+(?:\.\d+)?|[^\sA-Za-z_0-9]'); assert TOK.pattern in src_py
IDENT = re.compile(r'[A-Za-z_][A-Za-z_0-9]*\Z')
def recall(src, hyp, pred):
    a = Counter(t for t in TOK.findall(src) if pred(t)); b = Counter(t for t in TOK.findall(hyp) if pred(t))
    return sum((a & b).values()) / sum(a.values()) if a else np.nan
is_ident = lambda t: bool(IDENT.match(t)); is_op = lambda t: not IDENT.match(t) and not t[0].isdigit()
def unfence(t):
    s = t.strip(); m = re.match(r"```[^\n]*\n(.*?)\n?```\s*\Z", s, re.S); return m.group(1) if m else t
MODELS = {"internvl3": "InternVL3-8B", "gemma4": "Gemma4-12B"}; SIG = [0, 1, 2, 4]; LANGS = ["java", "python", "cuda"]
snip = pd.read_csv(LABEL_DIR / "snippets_552_with_human_ratings.csv", keep_default_na=False).set_index("rq0_id")  # DORNFIX: LABEL_DIR (only raw_code, language are used)
code = snip.raw_code; group = code.str.split().str.join(" "); lang = snip.language
jobs = pd.read_csv(RUN.parents[1] / "inputs/jobs.csv"); assert len(jobs) == 4416
# ---------------------------------------------------------------- transcript level
rows = []
for mk, name in MODELS.items():
    f = RUN / A.raw / f"{mk}__{A.tag}_{mk}.jsonl"
    got = {}
    if f.exists():
        for l in open(f):
            r = json.loads(l); k = (r["rq0_id"], int(r["sigma_px"])); assert k not in got, ("duplicate", mk, k); got[k] = r
    want = [(i, int(s)) for i, s in zip(jobs[jobs.model == name].rq0_id, jobs[jobs.model == name].sigma_px)]
    if A.tag != "main": want = [k for k in want if k in got]
    say(f"{name}: expected {len(want)} transcripts, present {sum(k in got for k in want)}, unexpected {len(set(got) - set(want))}")
    for sid, s in want:
        base = {"model": name, "rq0_id": sid, "language": lang[sid], "sigma_px": s, "source_tokens": len(TOK.findall(code[sid])), "source_chars": len(code[sid])}
        r = got.get((sid, s))
        if r is None: rows.append({**base, "status": "missing"}); continue
        text = r["raw_output"]; empty = text.strip() == ""; trunc = bool(r["reached_max_new_tokens"] and not r["ended_with_eos"]); nf = unfence(text)
        rows.append({**base, "status": "empty" if empty else ("truncated" if trunc else "ok"), "gen_tokens": r["gen_tokens"], "ended_with_eos": r["ended_with_eos"],
                     "reached_max_new_tokens": r["reached_max_new_tokens"], "latency_s": r["latency_s"], "image_sha256": r["image_sha256"][0],
                     "pixel_values_sha256": r.get("pixel_values_sha256"), "pixel_values_shape": json.dumps(r.get("pixel_values_shape")),
                     "image_width": r.get("image_width"), "image_height": r.get("image_height"), "outer_fence": nf != text,
                     "token_f1": score(code[sid], text), "token_f1_nofence": score(code[sid], nf),
                     "cer": Levenshtein.distance(code[sid], text) / len(code[sid]), "cer_capped_at_1": min(1.0, Levenshtein.distance(code[sid], text) / len(code[sid])), "cer_nofence_stripped": Levenshtein.distance(code[sid].strip(), nf.strip()) / len(code[sid].strip()),
                     "cer_no_whitespace": Levenshtein.distance("".join(code[sid].split()), "".join(nf.split())) / len("".join(code[sid].split())),
                     "identifier_recovery": recall(code[sid], text, is_ident), "operator_recovery": recall(code[sid], text, is_op), "transcript": text})
T = pd.DataFrame(rows); T.to_csv(OUT / "transcript_level.csv", index=False)
assert A.allow_partial or (len(T) == 4416 and not T.duplicated(["model", "rq0_id", "sigma_px"]).any())
say("status counts:\n" + T.groupby(["model", "sigma_px"]).status.value_counts().unstack(fill_value=0).to_string())
rng = np.random.default_rng(20261217); REPS = 2000
gkeys = {l: np.unique(group[lang == l]) for l in LANGS}
GW = {l: rng.multinomial(len(gkeys[l]), np.ones(len(gkeys[l])) / len(gkeys[l]), size=REPS) for l in LANGS}
def snippet_boot(series):   # series indexed by rq0_id (NaN = missing) -> point and replicates of the equal-weight language mean
    pts, bs = [], []
    for l in LANGS:
        ids = lang.index[lang == l]; v = series.reindex(ids).to_numpy(float); w = GW[l][:, np.searchsorted(gkeys[l], group[ids])].astype(float)
        ok = ~np.isnan(v); pts.append(np.nanmean(v) if ok.any() else np.nan)
        with np.errstate(invalid="ignore"): bs.append((w[:, ok] * v[ok]).sum(1) / w[:, ok].sum(1))
    return pts, float(np.mean(pts)), np.mean(bs, axis=0)
METR = ["token_f1", "token_f1_nofence", "cer", "cer_capped_at_1", "cer_nofence_stripped", "cer_no_whitespace", "identifier_recovery", "operator_recovery"]
S, D = [], []
for name in MODELS.values():
    W = {m: T[T.model == name].pivot(index="rq0_id", columns="sigma_px", values=m) for m in METR if m in T}
    for m, w in W.items():
        for s in SIG:
            if s not in w: continue
            pts, pt, b = snippet_boot(w[s]); lo, hi = np.nanquantile(b, [.025, .975])
            S.append({"model": name, "metric": m, "sigma_px": s, "mean": pt, "lo": lo, "hi": hi, **dict(zip(LANGS, pts)), "n_scored": int(w[s].notna().sum())})
        for s in (1, 2, 4):
            if s not in w or 0 not in w: continue
            pts, pt, b = snippet_boot(w[s] - w[0]); lo, hi = np.nanquantile(b, [.025, .975])
            D.append({"model": name, "metric": m, "contrast": f"sigma{s}-baseline", "diff": pt, "lo": lo, "hi": hi, **dict(zip(LANGS, pts)),
                      "primary": m == "token_f1" and s == 4, "n_paired": int((w[s] - w[0]).notna().sum())})
S = pd.DataFrame(S); D = pd.DataFrame(D); S.to_csv(OUT / "transcript_summary.csv", index=False); D.to_csv(OUT / "transcript_contrasts.csv", index=False)
fail = T.groupby(["model", "sigma_px", "language"]).agg(n=("status", "size"), ok=("status", lambda v: (v == "ok").sum()), empty=("status", lambda v: (v == "empty").sum()),
     truncated=("status", lambda v: (v == "truncated").sum()), missing=("status", lambda v: (v == "missing").sum()),
     outer_fence=("outer_fence", "sum") if "outer_fence" in T else ("status", "size"), median_latency_s=("latency_s", "median") if "latency_s" in T else ("status", "size"),
     median_gen_tokens=("gen_tokens", "median") if "gen_tokens" in T else ("status", "size")).reset_index()
fail.to_csv(OUT / "failure_table.csv", index=False)
pd.set_option("display.width", 250)
say("== transcript metrics, equal-weight language mean [95% interval] ==\n" + S[S.metric.isin(["token_f1", "token_f1_nofence", "cer", "cer_capped_at_1", "identifier_recovery", "operator_recovery"])].round(3).to_string(index=False))
say("== contrasts vs baseline ==\n" + D[D.metric.isin(["token_f1", "token_f1_nofence", "cer_capped_at_1", "identifier_recovery", "operator_recovery"])].round(3).to_string(index=False))
if A.tag != "main":
    (OUT / "validation.log").write_text("\n".join(log) + "\n"); sys.exit(0)
# ---------------------------------------------------------------- archived verdicts (same sources and rules as inputs/legibility.py)
P = pd.read_csv(LABEL_DIR / "rq2_pairs_3000_seed42.csv", keep_default_na=False).set_index("protocol_pair_id")  # DORNFIX: LABEL_DIR
sp = pd.read_csv(RUN.parents[1] / "inputs/pairs.csv").set_index("protocol_pair_id"); assert len(sp) == 3000 and not P.index.duplicated().any() and P.index.isin(sp.index).all()  # DORNFIX: label pairs = subset of the 3,000 spec pairs
assert (sp.loc[P.index, ["snippet_i", "snippet_j", "language"]] == P[["snippet_i", "snippet_j", "language"]]).all().all(); NP = len(P); say(f"DORNFIX: {NP} pairs in the label file", P.language.value_counts().to_dict())  # DORNFIX
BASE = "monokai_dark__fs20__wrap80__lnon"; CMAP = {BASE: 0, "gaussian_sigma_1": 1, "gaussian_sigma_2": 2, "gaussian_sigma_4": 4}
ext = RQ / "reduced_grid_extensions/blur12_extension"
def calls_of(name):
    rows = []
    def add(c, i, o, a, b, v):
        if c in CMAP: rows.append((CMAP[c], i, o, a, b, v if v in ("A", "B") else ""))
    if name == "InternVL3-8B": paths = list(RQ.glob("raw_inference/*/raw/OpenGV*full_20260721.jsonl"))
    else:
        ab = pd.read_csv(next((RQ / "reduced_grid_3models").rglob(name + "_pair_level.csv")), keep_default_na=False)
        for x in ab.itertuples():
            add(x.condition, x.pair_id, "AB", x.snippet_first_ab, x.snippet_second_ab, x.parsed_choice_ab); add(x.condition, x.pair_id, "BA", x.snippet_first_ba, x.snippet_second_ba, x.parsed_choice_ba)
        paths = [ext / "raw_calls/gemma4_blur12_raw.jsonl"]
    for f in paths:
        for line in f.open():
            j = json.loads(line); add(j["condition"], j["pair_id"], j["order"], j["snippet_first"], j["snippet_second"], j["parsed_choice"])
    c = pd.DataFrame(rows, columns=["sigma_px", "pair", "order", "a", "b", "vote"]); assert len(c) == 24000 and not c.duplicated(["sigma_px", "pair", "order"]).any(), (name, len(c)); return c
F1 = {name: T[T.model == name].pivot(index="rq0_id", columns="sigma_px", values="token_f1") for name in MODELS.values()}
ntok = pd.Series({i: len(TOK.findall(code[i])) for i in code.index})
plen = np.maximum(ntok[P.snippet_i].to_numpy(), ntok[P.snippet_j].to_numpy())
P["length_tercile"] = ""
for l in LANGS:
    m = (P.language == l).to_numpy(); q = np.quantile(plen[m], [1 / 3, 2 / 3]); P.loc[m, "length_tercile"] = np.select([plen[m] <= q[0], plen[m] <= q[1]], ["short", "medium"], "long")
PW = {}
for l in LANGS:
    g = P[P.language == l]; i = np.searchsorted(gkeys[l], group[g.snippet_i]); j = np.searchsorted(gkeys[l], group[g.snippet_j])
    w = (GW[l][:, i] * GW[l][:, j]).astype(float); w[:, i == j] = GW[l][:, i[i == j]]; PW[l] = (g.index, w)
def pair_boot(values, mask):   # values, mask: Series indexed by pair; mean of values over masked pairs, equal-weight language mean
    pts, bs, n = [], [], 0
    for l in LANGS:
        idx, w = PW[l]; v = values.reindex(idx).to_numpy(float); ok = mask.reindex(idx).to_numpy(bool) & ~np.isnan(v); n += int(ok.sum())
        if not ok.any(): pts.append(np.nan); bs.append(np.full(REPS, np.nan)); continue
        pts.append(v[ok].mean())
        with np.errstate(invalid="ignore", divide="ignore"): bs.append((w[:, ok] * v[ok]).sum(1) / w[:, ok].sum(1))
    with np.errstate(all="ignore"):
        import warnings; warnings.simplefilter("ignore")
        b = np.nanmean(bs, axis=0); lo, hi = (np.nanquantile(b, [.025, .975]) if (~np.isnan(b)).any() else (np.nan, np.nan))
        return n, float(np.nanmean(pts)) if n else np.nan, lo, hi
PL, totals, TR, ASSOC = [], [], [], []
totals_all = []  # DORNFIX
for name in MODELS.values():
    c = calls_of(name); st, chosen, acc = {}, {}, {}
    for s in SIG:
        picks = []
        for order in ("AB", "BA"):
            d = c[(c.sigma_px == s) & (c.order == order)].set_index("pair").loc[P.index]
            assert (d.a == (P.snippet_i if order == "AB" else P.snippet_j)).all() and (d.b == (P.snippet_j if order == "AB" else P.snippet_i)).all()
            picks.append(np.select([d.vote == "A", d.vote == "B"], [d.a, d.b], default=""))
        a, b = picks; valid = (a != "") & (b != "") & (a == b); correct = valid & (a == P.human_preference.to_numpy())
        st[s] = pd.Series(np.where(valid, np.where(correct, "correct", "wrong"), "deferred"), index=P.index); chosen[s] = pd.Series(a, index=P.index); acc[s] = pd.Series(valid, index=P.index)
        fi = F1[name][s].reindex(P.snippet_i).to_numpy() if s in F1[name] else np.full(NP, np.nan); fj = F1[name][s].reindex(P.snippet_j).to_numpy() if s in F1[name] else np.full(NP, np.nan)  # DORNFIX: was 3000
        PL.append(pd.DataFrame({"model": name, "pair": P.index, "language": P.language.to_numpy(), "length_tercile": P.length_tercile.to_numpy(), "sigma_px": s,
                                "snippet_i": P.snippet_i.to_numpy(), "snippet_j": P.snippet_j.to_numpy(), "f1_i": fi, "f1_j": fj, "min_f1": np.minimum(fi, fj), "mean_f1": (fi + fj) / 2,
                                "state": st[s].to_numpy(), "accepted": valid, "chosen": a}))
        for l in LANGS:
            m = (P.language == l).to_numpy(); totals.append({"model": name, "sigma_px": s, "language": l, "n": int(m.sum()), "accepted": int((valid & m).sum()), "correct": int((correct & m).sum())})
        va = []   # DORNFIX: label-free accepted count over all 3,000 spec pairs (does not read the label file)
        for order in ("AB", "BA"):
            da = c[(c.sigma_px == s) & (c.order == order)].set_index("pair").loc[sp.index]
            assert (da.a == (sp.snippet_i if order == "AB" else sp.snippet_j)).all() and (da.b == (sp.snippet_j if order == "AB" else sp.snippet_i)).all()
            va.append(np.select([da.vote == "A", da.vote == "B"], [da.a, da.b], default=""))
        valid_all = (va[0] != "") & (va[1] != "") & (va[0] == va[1])
        for l in LANGS:
            m = (sp.language == l).to_numpy(); totals_all.append({"model": name, "sigma_px": s, "language": l, "n_all_pairs": int(m.sum()), "accepted_all_pairs": int((valid_all & m).sum())})
PL = pd.concat(PL); PL.to_csv(OUT / "pair_level.csv", index=False); assert len(PL) == len(MODELS) * len(SIG) * NP and not PL.duplicated(["model", "pair", "sigma_px"]).any()  # DORNFIX: was 24000
tot = pd.DataFrame(totals)
# ---- restore the archived accepted / correct totals
ref = []
g = pd.read_csv(RQ / "full_grid_2models/A_GRID_RESULTS.csv"); g = g[(g.model == "OpenGVLab/InternVL3-8B") & (g.condition == BASE)]
ref += [("InternVL3-8B", 0, r.language, r.n_valid, r.n_correct) for r in g.itertuples()]
g = pd.read_csv(RQ / "full_grid_2models/B_PERTURBATION_RESULTS.csv"); g = g[(g.model == "OpenGVLab/InternVL3-8B") & (g.condition == "gaussian_sigma_4")]
ref += [("InternVL3-8B", 4, r.language, r.n_valid, r.n_correct) for r in g.itertuples()]
g = pd.read_csv(RQ / "reduced_grid_3models/gemma4/summary/Gemma4-12B_summary_metrics.csv")
ref += [("Gemma4-12B", CMAP[r.condition], r.language, r.n_valid, r.n_correct) for r in g.itertuples() if r.condition in (BASE, "gaussian_sigma_4") and r.language in LANGS]
g = pd.read_csv(ext / "summary/cell_summary.csv"); g = g[g.model.isin(MODELS.values()) & g.condition.isin(["gaussian_sigma_1", "gaussian_sigma_2"]) & g.language.isin(LANGS)]
ref += [(r.model, CMAP[r.condition], r.language, r.n_valid, r.n_correct_valid) for r in g.itertuples()]
ref = pd.DataFrame(ref, columns=["model", "sigma_px", "language", "archived_accepted", "archived_correct"])
chk = tot.merge(ref, how="left", on=["model", "sigma_px", "language"])
# DORNFIX: the archive summaries count all pairs of a language under the original labels. They are a reference only for a
# cell whose language has its complete pair set in LABEL_DIR (identity run: all 24 cells; corrected run: Python and CUDA).
# Cells of a language with dropped pairs (corrected run: Java) get no archive reference (written as empty).
noref = chk.n != chk.language.map(sp.language.value_counts())
if noref.any(): chk.loc[noref, ["archived_accepted", "archived_correct"]] = np.nan
chk.to_csv(OUT / "archived_totals_check.csv", index=False)
bad = chk[~noref & ((chk.accepted != chk.archived_accepted) | (chk.correct != chk.archived_correct))]  # DORNFIX: ~noref
say(f"archived accepted/correct totals restored: {len(chk) - len(bad) - int(noref.sum())}/{len(chk) - int(noref.sum())} cells match (cells without archive reference: {int(chk.archived_accepted.isna().sum())})")
# DORNFIX: label-free check, all 24 cells: accepted over all 3,000 spec pairs = archived accepted (verdict linkage unchanged)
ta = pd.DataFrame(totals_all).merge(ref[["model", "sigma_px", "language", "archived_accepted"]], how="left", on=["model", "sigma_px", "language"])
ta.to_csv(OUT / "archived_totals_check_all_pairs.csv", index=False); bad_all = ta[ta.accepted_all_pairs != ta.archived_accepted]
say(f"DORNFIX label-free: accepted over all {len(sp)} spec pairs equal the archived accepted counts in {len(ta) - len(bad_all)}/{len(ta)} cells")
say(chk.groupby(["model", "sigma_px"])[["n", "accepted", "correct"]].sum().to_string())
# ---- transitions baseline -> sigma, change of pair F1
for name in MODELS.values():
    pl = PL[PL.model == name].set_index(["sigma_px", "pair"])
    for s in (1, 2, 4):
        b, t = pl.loc[0], pl.loc[s]; dmin = t.min_f1 - b.min_f1; dmean = t.mean_f1 - b.mean_f1
        subsets = [("all", "all", pd.Series(True, index=b.index))] + [("language", l, b.language == l) for l in LANGS] + [("length", k, b.length_tercile == k) for k in ("short", "medium", "long")]
        for kind, lab, sub in subsets:
            for x in ("correct", "wrong", "deferred"):
                for y in ("correct", "wrong", "deferred"):
                    m = sub & (b.state == x) & (t.state == y); n, pmin, lo, hi = pair_boot(dmin, m); _, pmean, lo2, hi2 = pair_boot(dmean, m); _, bmin, _, _ = pair_boot(b.min_f1, m); _, tmin, _, _ = pair_boot(t.min_f1, m)
                    TR.append({"model": name, "to_sigma_px": s, "subset_kind": kind, "subset": lab, "state_baseline": x, "state_blurred": y, "n_pairs": int(m.sum()), "n_with_f1": n,
                               "min_f1_baseline": bmin, "min_f1_blurred": tmin, "delta_min_f1": pmin, "delta_min_lo": lo, "delta_min_hi": hi, "delta_mean_f1": pmean, "delta_mean_lo": lo2, "delta_mean_hi": hi2})
        both = b.accepted & t.accepted; rev = both & (b.chosen != t.chosen)
        for lab, m in (("both_accepted_same_choice", both & ~rev), ("both_accepted_reversed", rev), ("newly_accepted", ~b.accepted & t.accepted), ("newly_deferred", b.accepted & ~t.accepted), ("never_accepted", ~b.accepted & ~t.accepted)):
            n, pmin, lo, hi = pair_boot(dmin, m); _, pmean, lo2, hi2 = pair_boot(dmean, m); _, bmin, _, _ = pair_boot(b.min_f1, m); _, tmin, _, _ = pair_boot(t.min_f1, m)
            ASSOC.append({"model": name, "to_sigma_px": s, "group": lab, "n_pairs": int(m.sum()), "min_f1_baseline": bmin, "min_f1_blurred": tmin, "delta_min_f1": pmin, "lo": lo, "hi": hi, "delta_mean_f1": pmean, "lo_mean": lo2, "hi_mean": hi2})
    for s in SIG:   # level view: min F1 by verdict state within a condition
        d = pl.loc[s]
        for x in ("correct", "wrong", "deferred"):
            n, p, lo, hi = pair_boot(d.min_f1, d.state == x); _, p2, lo2, hi2 = pair_boot(d.mean_f1, d.state == x)
            ASSOC.append({"model": name, "to_sigma_px": s, "group": f"state_{x}_at_this_sigma", "n_pairs": int((d.state == x).sum()), "min_f1_blurred": p, "lo": lo, "hi": hi, "delta_mean_f1": np.nan, "mean_f1_level": p2, "lo_mean": lo2, "hi_mean": hi2})
TR = pd.DataFrame(TR); TR.to_csv(OUT / "transitions.csv", index=False); AS = pd.DataFrame(ASSOC); AS.to_csv(OUT / "acceptance_groups.csv", index=False)
say("== baseline -> sigma 4, nine cells, all pairs ==\n" + TR[(TR.to_sigma_px == 4) & (TR.subset == "all")].drop(columns=["subset_kind", "subset", "to_sigma_px"]).round(3).to_string(index=False))
say("== acceptance groups, baseline -> sigma 4 ==\n" + AS[(AS.to_sigma_px == 4) & ~AS.group.str.startswith("state_")].round(3).to_string(index=False))
say("== min F1 by verdict state within condition ==\n" + AS[AS.group.str.startswith("state_")][["model", "to_sigma_px", "group", "n_pairs", "min_f1_blurred", "lo", "hi"]].round(3).to_string(index=False))
ok = len(T) == 4416 and len(PL) == len(MODELS) * len(SIG) * NP and bad.empty and bad_all.empty and len(ta) == 24  # DORNFIX
say("E9_ANALYZE_OK" if ok else "E9_ANALYZE_CHECK_FAILED"); (OUT / "validation.log").write_text("\n".join(log) + "\n")
