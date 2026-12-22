#!/usr/bin/env python3
"""Independent recount of every row of analysis/all_rows.csv. Shares no code with analyze.py: standard library + numpy, own reader of the raw jsonl
files, own verdict parser, own bootstrap (group draws with np.random.default_rng(777), 10,000 draws). Counts and estimates must be equal; interval
end points are compared and the largest difference is printed. Prints E17_CHECK_OK or E17_CHECK_DIFF."""
import csv, json, math, re, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
RUN = Path(__file__).resolve().parents[1]; R = RUN.parents[2]; E7 = R/"E7_rq2_fullgrid_gemma4/runs"; LAB = R/"labels_dorn_corrected"; NB = 10_000
SRC = {"Qwen2.5-VL-7B": (E7/"20261217_other_models/raw_qwen", "qwen"), "Qwen3-VL-8B": (E7/"20261219_qwen3_24gb/raw", "qwen3"), "Gemma-3-12B": (E7/"20261217_other_models/raw_gemma", "gemma"),
       "Gemma4-12B": (E7/"20261217_other_models/raw_gemma4", "gemma4"), "InternVL3.5-8B": (E7/"20261217_other_models/raw_internvl3_5", "internvl3_5")}
CC = {"base": "c07", "60 columns": "c08", "24 px": "c09", "Friendly theme": "c10", "monochrome theme": "c11", "indentation hidden": "c12", "blank lines hidden": "c13", "blur sigma 1": "c14", "blur sigma 2": "c15", "blur sigma 4": "c16"}
ONE, LAST = re.compile(r"FINAL_VERDICT:\s*([AB])"), re.compile(r"FINAL_VERDICT:\s*([AB])\b"); TH = ["Friendly theme", "monochrome theme"]


def read(p): return list(csv.DictReader(open(p, encoding="utf-8")))
def groups():
    ids, out = {}, {}
    for r in read(LAB/"snippets_552_with_human_ratings.csv"):
        out[r["rq0_id"]] = ids.setdefault((r["language"], " ".join(r["raw_code"].split())), len(ids))
    return out
def verdict(raw, how):
    t = raw.strip()
    if how == "single_line": m = ONE.fullmatch(t); return m and m.group(1)
    m = LAST.findall(t); return m[-1] if m else None
def pair_outcomes(calls, pid):  # calls: {(pair, order): row} -> per pair (c, accepted snippet per parser)
    a, b = calls[pid, "AB"], calls[pid, "BA"]; assert a["snippet_first"] == b["snippet_second"] and a["snippet_second"] == b["snippet_first"]
    ma, mb = a["effective_margin"], b["effective_margin"]; bad = any(x is None or not math.isfinite(x) for x in (ma, mb)); c = 0.0 if bad else (ma - mb)/2
    acc = {}
    for how in ("single_line", "last_verdict"):
        s = [None if (v := verdict(r["raw_output"], how)) is None else r["snippet_first" if v == "A" else "snippet_second"] for r in (a, b)]
        acc[how] = s[0] if s[0] is not None and s[0] == s[1] else None
    return c, bad, acc
class Boot:
    def __init__(self, langs, gi, gj, seed=777):
        rng = np.random.default_rng(seed); self.p = []; langs = np.array(langs)
        for l in sorted(set(langs)):
            ix = np.flatnonzero(langs == l); u, inv = np.unique(np.r_[gi[ix], gj[ix]], return_inverse=True); G = len(u); inv = inv.reshape(-1); a, b = inv[:len(ix)], inv[len(ix):]
            draws = rng.integers(0, G, size=(NB, G)); cnt = np.zeros((NB, G), np.float32); np.add.at(cnt, (np.arange(NB)[:, None], draws), 1); self.p.append((ix, cnt, a, b))
    def sums(self, M):  # M: pairs x k -> draws x k
        out = np.zeros((NB, M.shape[1]))
        for ix, cnt, a, b in self.p:
            for s in range(0, NB, 1000): w = cnt[s:s+1000][:, a]*np.where(a == b, 1, cnt[s:s+1000][:, b]); out[s:s+1000] += w @ M[ix].astype(np.float32)
        return out
def finish(ent, boot):
    """ent: key -> (n_pairs, n_changed, n_tie or None, numerator, denominator) ; also differences of two keys."""
    ks = [k for k in ent if ent[k][3] is not None]; N = boot.sums(np.column_stack([ent[k][3] for k in ks]).astype(float)); D = boot.sums(np.column_stack([ent[k][4] for k in ks]).astype(float)); res = {}
    q = {k: 100*N[:, i]/D[:, i] for i, k in enumerate(ks)}
    for k in ent:
        n, ch, tie, u, d = ent[k]; e, x = (100*u.sum()/d.sum(), q[k]) if u is not None else (ent[d[0]][3].sum()/ent[d[0]][4].sum()*100 - ent[d[1]][3].sum()/ent[d[1]][4].sum()*100, q[d[0]] - q[d[1]])
        res[k] = (n, ch, tie, e, *np.nanpercentile(x, [2.5, 97.5]))
    return res


def judge(name):
    d, _ = SRC[name]; lab = [r for r in read(LAB/"rq2_pairs_3000_seed42.csv") if r["human_preference"] in (r["snippet_i"], r["snippet_j"])]; P = [r["protocol_pair_id"] for r in lab]; n = len(P); assert n == 2938
    c, bad, acc = {}, {}, {}
    for lbl, code in CC.items():
        f = [p for p in d.glob(f"*__{code}__*.jsonl") if not p.name.startswith("done")]; assert len(f) == 1; calls = {}
        for line in open(f[0]):
            j = json.loads(line); k = (j["pair_id"], j["order"]); assert k not in calls; calls[k] = j
        assert len(calls) == 6000; o = [pair_outcomes(calls, p) for p in P]
        for r, p in zip(lab, P): assert calls[p, "AB"]["snippet_first"] == r["snippet_i"]
        c[lbl], bad[lbl] = np.array([x[0] for x in o]), np.array([x[1] for x in o])
        for how in ("single_line", "last_verdict"): acc[lbl, how] = np.array([x[2][how] or "" for x in o])
    g = groups(); B = Boot([r["language"] for r in lab], np.array([g[r["snippet_i"]] for r in lab]), np.array([g[r["snippet_j"]] for r in lab])); one = np.ones(n); E = {}; A = np.abs(c["base"]); z0 = c["base"] == 0
    s = np.sort(A); qv = lambda v, p: (lambda h: v[int(h)] + (h - int(h))*(v[min(int(h) + 1, n - 1)] - v[int(h)]))((n - 1)*p); t1, t2, md = qv(s, 1/3), qv(s, 2/3), qv(s, .5)
    any_ = "any (score only)"; ch = {l: (c["base"]*c[l] < 0) for l in CC if l != "base"}
    for l, v in ch.items(): E["R2_choice_changed", any_, l, ""] = (n, v.sum(), int((z0 | (c[l] == 0)).sum()), v, one)
    for t in TH: x = ch["60 columns"]*1. - ch[t]; E["R2_difference", any_, f"60 columns - {t}", ""] = (n, x.sum(), None, x, one)
    hp = np.array([r["human_preference"] for r in lab]); z = np.array([float(r["abs_z_diff"]) for r in lab]); zs = np.sort(z); y1, y2 = qv(zs, 1/3), qv(zs, 2/3); dif = np.array([r["difficulty"] for r in lab])
    for how in ("single_line", "last_verdict"):
        b, w = acc["base", how], acc["60 columns", how]; J = (b != "") & (w != ""); V = J & (b != w)
        for x, m in (("low", A <= t1), ("mid", (A > t1) & (A <= t2)), ("high", A > t2)): E["R1_tercile", how, "60 columns", x] = ((J & m).sum(), (V & m).sum(), (z0 & J & m).sum(), V & m, J & m)
        E["R1_top_half_reversals_removed", how, "60 columns", "|c| >= median"] = (V.sum(), (V & (A < md)).sum(), (z0 & V).sum(), V & (A < md), V); E["R1_top_half_verdicts_dropped", how, "60 columns", "|c| >= median"] = (J.sum(), (J & (A < md)).sum(), (z0 & J).sum(), J & (A < md), J)
        fam = {}
        for l in ["60 columns", *TH]:
            o = acc[l, how]; en, ex = (b != "") & (o == ""), (b == "") & (o != ""); fam[l] = {"R5_reversal": (b != "") & (o != "") & (b != o), "R5_review_change": en | ex, "R5_review_entry": en, "R5_review_exit": ex}
            for it, v in fam[l].items(): E[it, how, l, ""] = (n, v.sum(), z0.sum(), v, one)
        for t in TH:
            for it in fam[t]: x = fam["60 columns"][it]*1. - fam[t][it]; E[it + "_difference", how, f"60 columns - {t}", ""] = (n, x.sum(), None, x, one)
        same = (b != "") & (b == w); K = int(same.sum()); order = sorted(np.flatnonzero(b != ""), key=lambda i: -A[i]); cut = A[order[K-1]]; u = np.array([1. if (b[i] != "" and A[i] > cut) else 0. for i in range(n)]); tied = (b != "") & (A == cut); u[tied] = (K - u.sum())/tied.sum()
        wr = (b != "") & (b != hp); rules = {"order check at 80 columns": (b != "")*1., "same verdict at 80 and 60 columns": same*1., "order check + |c| cut, same volume": u}
        for r, v in rules.items():
            E["R3_automatic", how, "60 columns", r] = (n, v.sum(), (z0 & (v > 0)).sum(), v, one); E["R3_disagree_with_human", how, "60 columns", r] = (v.sum(), (v*wr).sum(), None, v*wr, v); E["R3_reversals_left_at_60", how, "60 columns", r] = (v.sum(), (v*V).sum(), None, v*V, v)
        x = (u - same)*wr; E["R3_disagree_difference", how, "60 columns", "|c| cut - same verdict"] = (n, x.sum(), None, x, one)
        for x, m in (("low", z <= y1), ("mid", (z > y1) & (z <= y2)), ("high", z > y2)): E["R4_deferral", how, "", x] = (m.sum(), (m & (b == "")).sum(), (z0 & m).sum(), m & (b == ""), m)
        E["R4_deferral_difference", how, "", "low - high"] = (None, None, None, None, (("R4_deferral", how, "", "low"), ("R4_deferral", how, "", "high")))
        for x in ("near", "middle", "far"): m = dif == x; E["R4_deferral_label_groups", how, "", x] = (m.sum(), (m & (b == "")).sum(), (z0 & m).sum(), m & (b == ""), m)
    return {(k[0], name, *k[1:]): v for k, v in finish(E, B).items()}


def rq1(_):
    lab = [r for r in read(LAB/"rq1_pairs_9000_seed42.csv") if r["human_preference"] in (r["snippet_i"], r["snippet_j"])]; n = len(lab); assert n == 8809, n
    g = groups(); B = Boot([r["language"] for r in lab], np.array([g[r["snippet_i"]] for r in lab]), np.array([g[r["snippet_j"]] for r in lab])); out = {}; E = {}; ch_ = "source text -> image (matched environment)"
    for name, (_, key) in SRC.items():
        o = {}
        for arm in ("text", "image"):
            calls = {}
            for od in ("AB", "BA"):
                for line in open(R/f"E1_text_vs_image/results/raw/{key}/{arm}_{od}.jsonl"): j = json.loads(line); k = (j["protocol_pair_id"], j["order"]); assert k not in calls and j["order"] == od; calls[k] = j
            o[arm] = [pair_outcomes(calls, r["protocol_pair_id"]) for r in lab]
        ct, ci = (np.array([x[0] for x in o[a]]) for a in ("text", "image")); v = ct*ci < 0; E["R2_rq1_choice_changed", name, "last_verdict", ch_, ""] = (n, v.sum(), ((ct == 0) | (ci == 0)).sum(), v, np.ones(n))
        s, t = (np.array([x[2]["last_verdict"] or "" for x in o[a]]) for a in ("text", "image")); v = (s != "") & (t != "") & (s != t); E["R2_rq1_reversal_order_check", name, "last_verdict", ch_, ""] = (n, v.sum(), None, v, np.ones(n))
    return finish(E, B)


if __name__ == "__main__":
    with ProcessPoolExecutor(6) as ex: f = [ex.submit(rq1, 0)] + [ex.submit(judge, m) for m in SRC]; mine = {k: v for x in f for k, v in x.result().items()}
    rows = {(r["item"], r["model"], r["parser"], r["change"], r["bin"]): r for r in read(RUN/"analysis/all_rows.csv")}; bad = []; worst = {}
    assert len(rows) == sum(1 for _ in open(RUN/"analysis/all_rows.csv")) - 1
    if set(rows) != set(mine): bad.append(("keys", list(set(rows) ^ set(mine))[:5]))
    for k in sorted(set(rows) & set(mine)):
        r, m = rows[k], mine[k]
        for col, v in zip(("n_pairs", "n_changed", "n_tie", "estimate"), m[:4]):
            if (r[col] == "") != (v is None) or (v is not None and abs(float(r[col]) - float(v)) > (0.00501 if col != "estimate" else 1e-8)): bad.append((k, col, r[col], v))
        dl = max(abs(float(r["ci_low"]) - m[4]), abs(float(r["ci_high"]) - m[5])); it = k[0]
        if dl > worst.get(it, (0,))[0]: worst[it] = (dl, k, (r["ci_low"], r["ci_high"]), m[4:])
        if k[0].endswith("difference") and (float(r["ci_low"]) > 0) != (m[4] > 0): bad.append((k, "interval sign", r["ci_low"], m[4])) if abs(float(r["ci_low"])) > .15 else print("near-zero limit flips with the seed:", k, r["ci_low"], round(m[4], 3))
    print("rows compared", len(set(rows) & set(mine)), "| counts and estimates that differ:", len(bad)); [print("  ", x) for x in bad[:20]]
    for it in sorted(worst): print(f"  largest interval difference {it:32s} {worst[it][0]:.3f} pp  {worst[it][1][1:]}")
    print("E17_CHECK_OK" if not bad else "E17_CHECK_DIFF")
