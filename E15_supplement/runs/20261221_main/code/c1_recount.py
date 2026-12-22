#!/usr/bin/env python3
"""C1 (protocol section 2): separate recomputation of the reference agreement and coverage tables, per language and pooled,
and the parser x image-source sensitivity. Shares no code with the reference check.py. CPU only, reads existing outputs.

Outputs (analysis/C1_agreement_coverage/):
  agreement_recount.csv       2x2 accept/defer counts, expected discordance, kappa, 95% interval (per language, pooled)
  coverage_recount.csv        selective accuracy by |c| rank at 25/50/75/100% per run and image - text differences
  sensitivity_cells.csv       strict/last x stored(archive)/matched(rerun): acceptance, E, kappa, image - text contrasts
  sensitivity_changes.csv     cells whose conclusion differs from the primary cell (last-verdict, matched)
  compare_with_ref.csv        recount vs ref agreement.csv / coverage.csv
  cluster_check.txt           what cluster_i / cluster_j are
"""
_REPRO_ROOT = __import__("os").environ.get("REPRO_ROOT") or __import__("os").path.normpath(__import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "../../../.."))  # package root
import csv
import os
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
ROOT = Path(_REPRO_ROOT + "")
RUN = Path(__file__).resolve().parents[1]
INPUTS = RUN / "inputs"
OUT = Path(os.environ.get("C12_TEST_OUT", RUN / "analysis/C1_agreement_coverage"))  # test override only
OUT.mkdir(parents=True, exist_ok=True)
LANGS = ["java", "python", "cuda"]
JUDGES = ["qwen", "qwen3", "gemma", "gemma4", "internvl3_5"]
B, SEED = int(os.environ.get('C12_TEST_B', 10000)), 20261221
QS = (25, 50, 75, 100)
STRICT = {"FINAL_VERDICT: A": "A", "FINAL_VERDICT: B": "B"}


def fnum(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return float("nan")
    return v


# ------------------------------------------------------------------ design and stored (last-verdict) columns
rows = defaultdict(dict)  # judge -> pair id -> row
for r in csv.DictReader(open(ROOT / "E1_text_vs_image/results_dornfix/paired.csv")):
    if r["scope"] == "full":
        rows[r["model_key"]][r["protocol_pair_id"]] = r
assert sorted(rows) == sorted(JUDGES) and all(len(v) == 8809 for v in rows.values())
design = {k: (r["language"], r["snippet_i"], r["snippet_j"], int(r["cluster_i"]), int(r["cluster_j"]), r["human_preference"])
          for k, r in rows["qwen"].items()}
for j in JUDGES:  # same pairs, joined by language and the two snippet ids
    assert {(r["language"], r["snippet_i"], r["snippet_j"]) for r in rows[j].values()} == \
           {(v[0], v[1], v[2]) for v in design.values()}
    assert all(design[k][:3] == (r["language"], r["snippet_i"], r["snippet_j"]) for k, r in rows[j].items())
ids = {l: sorted(k for k, v in design.items() if v[0] == l) for l in LANGS}
key2id = {(v[0], frozenset((v[1], v[2]))): k for k, v in design.items()}
assert len(key2id) == 8809

# cluster_i / cluster_j: whitespace-normalised source groups within language?
snip = list(csv.DictReader(open(ROOT / "original_archive/data/snippets/snippets_552_with_human_ratings.csv")))
norm = {s["rq0_id"]: (s["language"], re.sub(r"\s+", " ", s["raw_code"]).strip()) for s in snip}
cl = {}
for v in design.values():
    for sid, c in ((v[1], v[3]), (v[2], v[4])):
        assert cl.setdefault(sid, c) == c
a = defaultdict(set)
b = defaultdict(set)
for sid, c in cl.items():
    a[c].add(sid)
    b[norm[sid]].add(sid)
same_partition = sorted(map(sorted, a.values())) == sorted(map(sorted, b.values()))
n_same_cluster_pairs = sum(v[3] == v[4] for v in design.values())
(OUT / "cluster_check.txt").write_text(
    f"snippets in the 8,809 pairs: {len(cl)}; cluster ids: {len(a)}; whitespace-normalised (language, source) groups "
    f"among them: {len(b)}; partitions identical: {same_partition}; pairs with both snippets in one cluster: "
    f"{n_same_cluster_pairs}\nper language clusters: "
    f"{ {l: len({cl[s] for s in cl if norm[s][0] == l}) for l in LANGS} }\n")
assert same_partition, "cluster ids are not the whitespace-normalised source groups"
print(open(OUT / "cluster_check.txt").read())

# ------------------------------------------------------------------ raw strings -> accept / choice per parser
LAST = re.compile(r"FINAL_VERDICT\W*([AB])\b")


def pair_state(calls):
    """calls: {order: (label or None, first, second)} -> (accepted, chosen snippet or None, parse failure)"""
    if set(calls) != {"AB", "BA"}:
        return False, None, True
    ch = []
    for o in ("AB", "BA"):
        lab, first, second = calls[o]
        ch.append(None if lab is None else (first if lab == "A" else second))
    if None in ch:
        return False, None, True
    return (ch[0] == ch[1]), (ch[0] if ch[0] == ch[1] else None), False


def load_raw(judge, source):
    """-> {parser: {pair id: (accepted, choice, parse_failure)}}, n calls, n calls whose stored parse differs from my last-verdict regex"""
    calls = {"strict": defaultdict(dict), "last": defaultdict(dict)}
    files = ([ROOT / f"original_archive/results/rq1_viability/raw_inference/{judge}/raw.jsonl"] if source == "image_archive" else
             [ROOT / f"E1_text_vs_image/results/raw/{judge}/{source.split('_')[0]}_{o}.jsonl" for o in ("AB", "BA")])
    n = regex_diff = 0
    for f in files:
        for line in open(f):
            r = json.loads(line)
            if source == "image_archive" and r.get("phase") != "full":
                continue
            lang = r["language"]
            k = key2id.get((lang, frozenset((r["snippet_first"], r["snippet_second"]))))
            if k is None:
                continue  # one of the 191 Java pairs outside the corrected sample
            n += 1
            raw = (r.get("raw_output") or "")
            strict = STRICT.get(raw.strip())
            last = r.get("parsed_choice")  # stored last-verdict parse of the run
            m = LAST.findall(raw)
            regex_diff += (m[-1] if m else None) != last
            i_first = r["snippet_first"] == design[k][1]
            o = "AB" if i_first else "BA"
            assert r["order"] == o, (judge, source, k)
            calls["strict"][k][o] = (strict, r["snippet_first"], r["snippet_second"])
            calls["last"][k][o] = (last, r["snippet_first"], r["snippet_second"])
    out = {p: {k: pair_state(calls[p].get(k, {})) for k in design} for p in calls}
    return out, n, regex_diff


RAW = {}
note = []
for j in JUDGES:
    for s in ("text", "image_rerun", "image_archive"):
        RAW[(j, s)], n, d = load_raw(j, s)
        # the last-verdict states recomputed from the raw files must equal the reference stored columns
        mism = sum((RAW[(j, s)]["last"][k][0]) != (rows[j][k][f"{s}_accepted"] == "True") for k in design)
        mism_choice = sum((RAW[(j, s)]["last"][k][1] or "") != (rows[j][k][f"{s}_strict_choice"] if rows[j][k][f"{s}_accepted"] == "True" else "")
                          for k in design)
        note.append(f"{j} {s}: calls {n}; stored parse != regex last-verdict on {d} calls; accepted flag differs from paired.csv "
                    f"on {mism} pairs; accepted choice differs on {mism_choice} pairs")
        assert n == 17618 and mism == 0 and mism_choice == 0, note[-1]
(OUT / "raw_vs_paired_check.txt").write_text("\n".join(note) + "\n")
print("\n".join(note))

# ------------------------------------------------------------------ bootstrap weights (my own draws; seed 20261221)
rng = np.random.default_rng(SEED)
W = {}
for l in LANGS:
    ci = np.array([design[k][3] for k in ids[l]])
    cj = np.array([design[k][4] for k in ids[l]])
    u, inv = np.unique(np.concatenate([ci, cj]), return_inverse=True)
    gi, gj = inv[:len(ci)], inv[len(ci):]
    cnt = rng.multinomial(len(u), np.full(len(u), 1 / len(u)), size=B).astype(np.float32)
    w = cnt[:, gi] * cnt[:, gj]
    same = gi == gj
    if same.any():
        w[:, same] = cnt[:, gi[same]]
    W[l] = w


def ci95(x):
    lo, hi = np.quantile(x, [0.025, 0.975])
    return float(lo), float(hi)


def kappa_from(counts):
    """counts[..., 4] = both accept, text only, image only, both defer"""
    a_, b_, e_, f_ = np.moveaxis(np.asarray(counts, dtype=np.float64), -1, 0)
    n = a_ + b_ + e_ + f_
    po = (a_ + f_) / n
    pe = ((a_ + b_) * (a_ + e_) + (e_ + f_) * (b_ + f_)) / n ** 2
    exp_disc = n * (1 - pe)
    with np.errstate(divide="ignore", invalid="ignore"):
        k = (po - pe) / (1 - pe)
    return k, exp_disc


def agreement(acc_t, acc_i):
    """acc_*: {lang: bool array}. -> list of dict rows (per language and pooled)"""
    out = []
    tot0 = np.zeros(4)
    totb = np.zeros((B, 4))
    for l in LANGS:
        t, i = acc_t[l], acc_i[l]
        cells = [t & i, t & ~i, ~t & i, ~t & ~i]
        c0 = np.array([c.sum() for c in cells], dtype=np.float64)
        cb = np.stack([W[l][:, c].sum(axis=1, dtype=np.float64) for c in cells], axis=1)
        tot0 += c0
        totb += cb
        k0, e0 = kappa_from(c0)
        kb, _ = kappa_from(cb)
        lo, hi = ci95(kb[np.isfinite(kb)])
        out.append(dict(scope=l, n=int(c0.sum()), both_accept=int(c0[0]), text_only_accept=int(c0[1]),
                        image_only_accept=int(c0[2]), both_defer=int(c0[3]), observed_discordance=int(c0[1] + c0[2]),
                        expected_discordance=float(e0), kappa=float(k0), lo=lo, hi=hi))
    k0, e0 = kappa_from(tot0)
    kb, _ = kappa_from(totb)
    lo, hi = ci95(kb)
    out.append(dict(scope="pooled", n=int(tot0.sum()), both_accept=int(tot0[0]), text_only_accept=int(tot0[1]),
                    image_only_accept=int(tot0[2]), both_defer=int(tot0[3]), observed_discordance=int(tot0[1] + tot0[2]),
                    expected_discordance=float(e0), kappa=float(k0), lo=lo, hi=hi))
    return out


def arr(judge, source, parser, what):
    st = RAW[(judge, source)][parser]
    hp = {k: design[k][5] for k in design}
    if what == "accepted":
        return {l: np.array([st[k][0] for k in ids[l]]) for l in LANGS}
    if what == "correct":
        return {l: np.array([st[k][0] and st[k][1] == hp[k] for k in ids[l]]) for l in LANGS}
    raise ValueError(what)


# ---- agreement, primary definition (last-verdict, text vs image_rerun)
agr = []
for j in JUDGES:
    for r in agreement(arr(j, "text", "last", "accepted"), arr(j, "image_rerun", "last", "accepted")):
        agr.append(dict(judge=j, **r))
with open(OUT / "agreement_recount.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(agr[0]))
    w.writeheader()
    w.writerows(agr)

# ------------------------------------------------------------------ selective accuracy by |c|
def ranked(judge, run, l):
    """order of the pairs of language l by |c| descending, missing last, ties by pair id; correct flags (c = 0 or missing wrong)"""
    c = np.array([fnum(rows[judge][k][f"{run}_content_margin_c"]) for k in ids[l]])
    hp = np.array([design[k][5] == design[k][1] for k in ids[l]])  # True if snippet_i is preferred
    corr = np.where(np.isfinite(c) & (c != 0), (c > 0) == hp, False)
    stored = np.array([rows[judge][k][f"{run}_avg_correct"] == "True" for k in ids[l]])
    key = np.where(np.isfinite(c), -np.abs(c), np.inf)
    order = np.lexsort((np.array(ids[l]), key))
    return order, corr, stored, int((~np.isfinite(c)).sum()), int((c == 0).sum())


def top_acc(v, w, q):
    """v: correct flags in rank order; w: (R, n) weights in rank order; top q share of the weighted sample, fractional cut"""
    cum = np.cumsum(w, axis=1, dtype=np.float64)
    target = q * cum[:, -1]
    prev = cum - w
    take = np.clip(target[:, None] - prev, 0, w)
    return (take * v).sum(axis=1) / target


cov, cov_boot = [], {}
for j in JUDGES:
    for run in ("text", "image_rerun", "image_archive"):
        pt = np.zeros((3, 4))
        bs = np.zeros((3, 4, B))
        miss = ties = 0
        for a_, l in enumerate(LANGS):
            order, corr, stored, m_, t_ = ranked(j, run, l)
            assert (corr == stored).sum() >= len(corr) - t_ - m_  # own sign rule equals the stored flag off ties
            miss += m_
            ties += t_
            v = corr[order].astype(np.float64)
            for b_, q in enumerate(QS):
                pt[a_, b_] = top_acc(v, np.ones((1, len(v))), q / 100)[0]
                for s in range(0, B, 1000):
                    bs[a_, b_, s:s + 1000] = top_acc(v, W[l][s:s + 1000][:, order], q / 100)
        cov_boot[(j, run)] = (pt, bs)
        for b_, q in enumerate(QS):
            lo, hi = ci95(bs[:, b_].mean(axis=0))
            row = dict(judge=j, run=run, coverage_pct=q, accuracy_macro_pct=round(100 * pt[:, b_].mean(), 6),
                       lo=round(100 * lo, 4), hi=round(100 * hi, 4), missing=miss, ties=ties)
            for a_, l in enumerate(LANGS):
                row[f"accuracy_{l}_pct"] = round(100 * pt[a_, b_], 4)
            cov.append(row)
for j in JUDGES:
    for img in ("image_rerun", "image_archive"):
        pt_t, bs_t = cov_boot[(j, "text")]
        pt_i, bs_i = cov_boot[(j, img)]
        for b_, q in enumerate(QS):
            d = (bs_i[:, b_] - bs_t[:, b_]).mean(axis=0)
            lo, hi = ci95(d)
            row = dict(judge=j, run=f"{img}_minus_text", coverage_pct=q,
                       accuracy_macro_pct=round(100 * (pt_i[:, b_] - pt_t[:, b_]).mean(), 6),
                       lo=round(100 * lo, 4), hi=round(100 * hi, 4), missing="", ties="")
            for a_, l in enumerate(LANGS):
                row[f"accuracy_{l}_pct"] = round(100 * (pt_i[a_, b_] - pt_t[a_, b_]), 4)
            cov.append(row)
with open(OUT / "coverage_recount.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(cov[0]))
    w.writeheader()
    w.writerows(cov)

# ------------------------------------------------------------------ comparison with the reference tables
cmp_rows = []
ref_a = {r["judge"]: r for r in csv.DictReader(open(INPUTS / "agreement.csv"))}
for r in agr:
    if r["scope"] == "pooled":
        k = ref_a[r["judge"]]
        for col in ("n", "both_accept", "text_only_accept", "image_only_accept", "both_defer", "expected_discordance", "kappa", "lo", "hi"):
            cmp_rows.append(dict(table="agreement", judge=r["judge"], key=col, ref=k[col], recount=r[col],
                                 abs_diff=abs(float(k[col]) - float(r[col]))))
ref_c = {(r["judge"], r["run"], r["coverage_pct"]): r for r in csv.DictReader(open(INPUTS / "coverage.csv"))}
for r in cov:
    k = ref_c.get((r["judge"], r["run"], str(r["coverage_pct"])))
    if k:
        for col in ("accuracy_macro_pct", "missing", "ties"):
            cmp_rows.append(dict(table="coverage", judge=r["judge"], key=f"{r['run']}|{r['coverage_pct']}|{col}", ref=k[col],
                                 recount=r[col], abs_diff=abs(float(k[col]) - float(r[col]))))
with open(OUT / "compare_with_ref.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(cmp_rows[0]))
    w.writeheader()
    w.writerows(cmp_rows)
exact = [r for r in cmp_rows if not r["key"] in ("lo", "hi")]
print("ref comparison: max |diff| on counts and point values", max(r["abs_diff"] for r in exact),
      "; on kappa interval bounds", max(r["abs_diff"] for r in cmp_rows if r["key"] in ("lo", "hi")))
assert max(r["abs_diff"] for r in exact) < 1e-5, "recount differs from the reference"

# ------------------------------------------------------------------ sensitivity: parser x image source
def macro(x):  # {lang: bool array} -> point, bootstrap of the language mean (as fractions)
    pt = np.mean([x[l].mean() for l in LANGS])
    bs = np.mean([(W[l] @ x[l].astype(np.float32)) / W[l].sum(axis=1) for l in LANGS], axis=0)
    return pt, bs


sens = []
for j in JUDGES:
    for parser in ("last", "strict"):
        t_acc, t_cor = arr(j, "text", parser, "accepted"), arr(j, "text", parser, "correct")
        for src, label in (("image_rerun", "matched"), ("image_archive", "stored")):
            i_acc, i_cor = arr(j, src, parser, "accepted"), arr(j, src, parser, "correct")
            ag = agreement(t_acc, i_acc)[-1]
            pa_t, ba_t = macro(t_acc)
            pa_i, ba_i = macro(i_acc)
            pe_t, be_t = macro(t_cor)
            pe_i, be_i = macro(i_cor)
            row = dict(judge=j, parser=parser, image_source=label,
                       text_parse_failure_pairs=sum(RAW[(j, "text")][parser][k][2] for k in design),
                       image_parse_failure_pairs=sum(RAW[(j, src)][parser][k][2] for k in design),
                       text_accept_pct=round(100 * pa_t, 4), image_accept_pct=round(100 * pa_i, 4))
            for name, pt, bs in (("accept_image_minus_text_pp", pa_i - pa_t, ba_i - ba_t),
                                 ("E_image_minus_text_pp", pe_i - pe_t, be_i - be_t)):
                lo, hi = ci95(bs)
                row[name] = round(100 * pt, 4)
                row[name + "_lo"] = round(100 * lo, 4)
                row[name + "_hi"] = round(100 * hi, 4)
            row.update(text_E_pct=round(100 * pe_t, 4), image_E_pct=round(100 * pe_i, 4), kappa=round(ag["kappa"], 6),
                       kappa_lo=round(ag["lo"], 6), kappa_hi=round(ag["hi"], 6), both_accept=ag["both_accept"],
                       text_only_accept=ag["text_only_accept"], image_only_accept=ag["image_only_accept"],
                       both_defer=ag["both_defer"], raw_strings="available")
            sens.append(row)
with open(OUT / "sensitivity_cells.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(sens[0]))
    w.writeheader()
    w.writerows(sens)


def verdict(pt, lo, hi):
    return "positive" if lo > 0 else "negative" if hi < 0 else "interval includes 0"


chg = []
for j in JUDGES:
    base = next(r for r in sens if r["judge"] == j and r["parser"] == "last" and r["image_source"] == "matched")
    for r in sens:
        if r["judge"] != j or r is base:
            continue
        for m, lo_, hi_ in (("accept_image_minus_text_pp", "accept_image_minus_text_pp_lo", "accept_image_minus_text_pp_hi"),
                            ("E_image_minus_text_pp", "E_image_minus_text_pp_lo", "E_image_minus_text_pp_hi"),
                            ("kappa", "kappa_lo", "kappa_hi")):
            v0, v1 = verdict(base[m], base[lo_], base[hi_]), verdict(r[m], r[lo_], r[hi_])
            chg.append(dict(judge=j, parser=r["parser"], image_source=r["image_source"], measure=m,
                            primary_value=base[m], primary_lo=base[lo_], primary_hi=base[hi_], primary_reading=v0,
                            value=r[m], lo=r[lo_], hi=r[hi_], reading=v1, conclusion_changed=v0 != v1))
with open(OUT / "sensitivity_changes.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(chg[0]))
    w.writeheader()
    w.writerows(chg)
print("sensitivity cells whose reading differs from the primary cell:", sum(c["conclusion_changed"] for c in chg), "of", len(chg))
for c in chg:
    if c["conclusion_changed"]:
        print("  ", c)
print("C1_RECOUNT_OK")
