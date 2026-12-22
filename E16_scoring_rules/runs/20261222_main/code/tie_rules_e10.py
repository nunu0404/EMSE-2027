#!/usr/bin/env python3
"""E10 accuracy of the score average under four tie / missing rules (see ../protocol_tie_rules.md). Bootstrap helpers: E2_E6/common/stats.py as in E10.
Prints E16_E10_RULES_OK."""
import json, os, sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.dont_write_bytecode = True
RUN = Path(__file__).resolve().parents[1]; ROOT = RUN.parents[2]; E10 = ROOT/"E10_glyph_vs_layout/runs/20261219_main"; OUT = RUN/"analysis"
sys.path.insert(0, str(ROOT/"E2_E6/common")); import stats as S  # noqa: E402
LAB = ROOT/"labels_dorn_corrected/rq2_pairs_3000_seed42.csv"
MODELS = {"qwen": "Qwen2.5-VL-7B", "gemma4": "Gemma4-12B"}; SCR = {"original": "c0_original", "mask": "c1_mask", "shuffle": "c2_shuffle"}; LANGS = ["java", "python", "cuda"]; MEAN = "equal_weight_mean"
CON = [("mask", "original"), ("shuffle", "original"), ("mask", "shuffle")]; ORDER = {"A": (.5, .5), "B": (0., 0.), "C": (.5, 0.), "D": (0., 0.)}
NAME = {"A": "A: tie 0.5, missing 0.5 (E10 protocol)", "B": "B: tie 0, missing 0 (common rule)", "C": "C: tie 0.5, missing 0", "D": "D: valid pairs only"}


def load(key):
    lab = pd.read_csv(LAB).set_index("protocol_pair_id"); out, cnt = {}, []
    for scr, stem in SCR.items():
        d = pd.DataFrame([json.loads(x) for x in open(E10/f"raw/{key}__{stem}.jsonl")]); assert len(d) == 6000 and not d.call_id.duplicated().any()
        d = d[d.pair_id.isin(lab.index)]; a, b = (d[d.order == o].set_index("pair_id").loc[lab.index] for o in ("AB", "BA")); assert (a.snippet_first == b.snippet_second).all()
        ma, mb = a.effective_margin.astype(float).to_numpy(), b.effective_margin.astype(float).to_numpy(); fa, fb = np.isfinite(ma), np.isfinite(mb); both = fa & fb
        c = np.where(both, (np.where(fa, ma, 0) - np.where(fb, mb, 0))/2, np.nan); gs = np.where(lab.human_preference == a.snippet_first, 1, -1); assert ((lab.human_preference == a.snippet_first) | (lab.human_preference == a.snippet_second)).all()
        tie = both & (c == 0); valid = both & ~tie; cor = valid & (np.sign(np.nan_to_num(c)) == gs); acc = {}
        for p in ("strict", "lenient"):
            x, y = a[f"{p}_choice"], b[f"{p}_choice"]; sx = np.where(x == "A", a.snippet_first, np.where(x == "B", a.snippet_second, "")); sy = np.where(y == "A", b.snippet_first, np.where(y == "B", b.snippet_second, "")); ok = (sx != "") & (sx == sy); acc[p] = (ok, ok & (sx == lab.human_preference.to_numpy()))
        q = pd.DataFrame(dict(language=lab.language.to_numpy(), i=lab.snippet_i.to_numpy(), j=lab.snippet_j.to_numpy(), first=a.snippet_first.to_numpy(), both=both, one_missing=fa ^ fb, two_missing=~fa & ~fb, tie=tie, valid=valid, correct=cor, wrong=valid & ~cor,
                              acc=acc["strict"][0], acc_ok=acc["strict"][1], acc_l=acc["lenient"][0], acc_ok_l=acc["lenient"][1], **{f"pf_{p}": (a[f"{p}_choice"].isna().to_numpy().astype(int) + b[f"{p}_choice"].isna().to_numpy()) for p in ("strict", "lenient")},
                              maxtok=a.reached_max_new_tokens.astype(int).to_numpy() + b.reached_max_new_tokens.astype(int).to_numpy()), index=lab.index)
        # unreadable verdict vs missing margin, per call
        for o, z, m in (("AB", a, ma), ("BA", b, mb)): q[f"x_{o}"] = (z.lenient_choice.isna().to_numpy() & np.isfinite(m)); q[f"y_{o}"] = (z.lenient_choice.notna().to_numpy() & ~np.isfinite(m))
        assert (q["first"] == q.i).all(); out[scr] = q
    return out


def counts(name, T):
    rows = []
    for scr, q in T.items():
        for l in LANGS + ["all"]:
            z = q if l == "all" else q[q.language == l]
            rows.append(dict(model=name, screen=scr, language=l, n_pairs=len(z), both_margins_present=int(z.both.sum()), exact_tie_c0=int(z.tie.sum()), missing_margin_pairs=int((~z.both).sum()), missing_in_one_order=int(z.one_missing.sum()), missing_in_both_orders=int(z.two_missing.sum()),
                             valid_nonzero=int(z.valid.sum()), correct=int(z.correct.sum()), wrong=int(z.wrong.sum()), parse_failure_calls_single_line=int(z.pf_strict.sum()), parse_failure_calls_last_verdict=int(z.pf_lenient.sum()), parse_failure_pairs_single_line=int((z.pf_strict > 0).sum()), parse_failure_pairs_last_verdict=int((z.pf_lenient > 0).sum()),
                             max_new_tokens_calls=int(z.maxtok.sum()), calls_no_verdict_but_margin=int(z.x_AB.sum() + z.x_BA.sum()), calls_verdict_but_no_margin=int(z.y_AB.sum() + z.y_BA.sum())))
            r = rows[-1]; assert r["both_margins_present"] == r["exact_tie_c0"] + r["valid_nonzero"] and r["valid_nonzero"] == r["correct"] + r["wrong"] and r["n_pairs"] == r["both_margins_present"] + r["missing_margin_pairs"]
    return rows


def run(name, T, clus):
    f = T["original"]; ix = {l: np.flatnonzero(f.language == l) for l in LANGS}
    ids = {l: np.argsort(f.index[ix[l]].to_numpy()) for l in LANGS}; ix = {l: ix[l][ids[l]] for l in LANGS}  # pair order of e10_analyze.tables
    W = {l: S.pair_weights(clus[f.i.iloc[ix[l]]].to_numpy(), clus[f.j.iloc[ix[l]]].to_numpy(), np.random.default_rng(S.SEED)) for l in LANGS}
    def rat(num, den):  # language -> (point, replicates) and the equal-weight mean
        o = {}
        for l in LANGS: u, v = num[ix[l]].astype(float), den[ix[l]].astype(float); o[l] = (u.sum()/v.sum(), (W[l] @ u)/(W[l] @ v))
        o[MEAN] = (np.mean([o[l][0] for l in LANGS]), np.mean([o[l][1] for l in LANGS], axis=0)); return o
    acc_rows, tests = [], []; V, REF, DEN = {}, {}, {}; one = np.ones(len(f)); CA = {s: rat(q.acc_ok.to_numpy(), q.acc.to_numpy()) for s, q in T.items()}
    for r, (t, m) in ORDER.items():
        for s, q in T.items():
            den = q.valid.to_numpy().astype(float) if r == "D" else one; score = q.correct + t*q.tie + m*(~q.both); ref = .5*q.valid + t*q.tie + m*(~q.both)
            V[r, s], REF[r, s] = rat(score.to_numpy(), den), rat(ref.to_numpy(), den); DEN[r, s] = den
    for r in ORDER:
        for l in LANGS + [MEAN]:
            for s, q in T.items():
                z = q if l == MEAN else q[q.language == l]; p, b = V[r, s][l]; e, eb = REF[r, s][l]; lo, hi = S.ci(b); gl, gh = S.ci(b - eb)
                acc_rows.append(dict(model=name, rule=r, rule_text=NAME[r], screen=s, language=l, n_pairs=len(z), denominator=int(z.valid.sum()) if r == "D" else len(z), n_correct=int(z.correct.sum()), n_wrong=int(z.wrong.sum()), n_tie=int(z.tie.sum()), n_missing=int((~z.both).sum()),
                                     accuracy_pct=100*p, lo_pct=100*lo, hi_pct=100*hi, random_direction_pct=100*e, above_random_pp=100*(p - e), above_random_lo_pp=100*gl, above_random_hi_pp=100*gh, status="protocol" if r == "A" else "post hoc sensitivity"))
            def fam(kind, items, m, note):
                h = S.holm({k: S.boot_p(b) for k, _, _, _, b in items})
                for k, a_, b_, d_, b in items:
                    if k[0] == "cond": continue
                    lo, hi = S.ci(b); tests.append(dict(model=name, rule=r, status="protocol" if r == "A" else "post hoc sensitivity", language=l, family=kind, holm_tests=m, comparison=k[1], value_a_pct=100*a_, value_b_pct=100*b_, difference_pp=100*d_, lo_pp=100*lo, hi_pp=100*hi, bootstrap_p=S.boot_p(b), holm_p=h[k], denominator=note(k)))
            dn = lambda s: int((T[s].valid if l == MEAN else T[s][T[s].language == l].valid).sum()) if r == "D" else (len(f) if l == MEAN else len(ix[l]))
            fam("screen contrast", [((("c",) + (f"{a} - {b}",)), V[r, a][l][0], V[r, b][l][0], V[r, a][l][0] - V[r, b][l][0], V[r, a][l][1] - V[r, b][l][1]) for a, b in CON], 3, lambda k: "/".join(str(dn(x)) for x in dict.fromkeys(k[1].split(" - "))))
            cond = [(("cond", s), CA[s][l][0], .5, CA[s][l][0] - .5, CA[s][l][1] - .5) for s in SCR]
            fam("against 50%", [(("v", f"{s} vs 50%"), V[r, s][l][0], .5, V[r, s][l][0] - .5, V[r, s][l][1] - .5) for s in SCR] + cond, 6, lambda k: str(dn(k[1].split()[0])))
            fam("against random direction", [(("v", f"{s} vs random direction"), V[r, s][l][0], REF[r, s][l][0], V[r, s][l][0] - REF[r, s][l][0], V[r, s][l][1] - REF[r, s][l][1]) for s in SCR] + cond, 6, lambda k: str(dn(k[1].split()[0])))
    # D restricted to pairs valid in both compared screens
    CC = {}
    for a, b in CON: m = (T[a].valid & T[b].valid).to_numpy(); u, v = rat(T[a].correct.to_numpy() & m, m), rat(T[b].correct.to_numpy() & m, m); CC[a, b] = (u, v, m)
    for l in LANGS + [MEAN]:
        bt = {k: v[0][l][1] - v[1][l][1] for k, v in CC.items()}; h = S.holm({k: S.boot_p(x) for k, x in bt.items()})
        for (a, b), (u, v, m) in CC.items(): lo, hi = S.ci(bt[a, b]); tests.append(dict(model=name, rule="D-common", status="post hoc sensitivity", language=l, family="screen contrast", holm_tests=3, comparison=f"{a} - {b}", value_a_pct=100*u[l][0], value_b_pct=100*v[l][0], difference_pp=100*(u[l][0] - v[l][0]), lo_pp=100*lo, hi_pp=100*hi, bootstrap_p=S.boot_p(bt[a, b]), holm_p=h[a, b], denominator=str(int(m.sum() if l == MEAN else m[ix[l]].sum()))))
    # contribution of ties and missing pairs to the protocol value (equal-weight mean, pp)
    con = []
    for s, q in T.items():
        tt, mm, bb = (rat(x, one) for x in ((.5*q.tie).to_numpy(), (.5*~q.both).to_numpy(), q.correct.to_numpy()))
        for l in LANGS + [MEAN]: con.append(dict(model=name, screen=s, language=l, rule_A_pct=100*V["A", s][l][0], from_correct_pp=100*bb[l][0], from_ties_pp=100*tt[l][0], from_missing_pp=100*mm[l][0]))
    return acc_rows, tests, con


def reproduce(A, T, C):
    ref = E10/"analysis_dornfix"; m = 0.0; n = 0; al = C[C.language != "all"]
    s = pd.read_csv(ref/"screen_metrics.csv"); s = s[s.parser == "strict"].merge(A[A.rule == "A"], on=["model", "screen", "language"]); assert len(s) == 24
    for a, b in (("D", "accuracy_pct"), ("D_lo", "lo_pct"), ("D_hi", "hi_pct")): m = max(m, (100*s[a] - s[b]).abs().max()); n += 24
    t = s[s.language != MEAN]; assert (t.n_D_ties == t.n_tie + t.n_missing).all()
    c = pd.read_csv(ref/"contrasts.csv"); c = c[(c.parser == "strict") & (c.metric == "D")].merge(T[(T.rule == "A") & (T.family == "screen contrast")], left_on=["model", "language", "contrast"], right_on=["model", "language", "comparison"]); assert len(c) == 24
    h = pd.read_csv(ref/"against_chance.csv"); h = h[(h.parser == "strict") & (h.metric == "D")]; h["comparison"] = h.screen + " vs 50%"; h = h.merge(T[(T.rule == "A") & (T.family == "against 50%")], on=["model", "language", "comparison"]); assert len(h) == 24
    for x, p in ((c, [("delta_pp", "difference_pp"), ("lo_pp_x", "lo_pp_y"), ("hi_pp_x", "hi_pp_y"), ("bootstrap_p_x", "bootstrap_p_y"), ("holm_p_x", "holm_p_y")]), (h, [("minus_half_pp", "difference_pp"), ("bootstrap_p_x", "bootstrap_p_y"), ("holm_p_x", "holm_p_y")])):
        for a, b in p: m = max(m, (x[a] - x[b]).abs().max()); n += 24
    assert m < 1e-9, m; print(f"rule A equals analysis_dornfix: {n} numbers, max |difference| {m:.1e}")


if __name__ == "__main__":
    os.environ.setdefault("LABEL_DIR", str(LAB.parent)); clus = S.snippet_clusters(); A, T, K, C = [], [], [], []
    for key, name in MODELS.items(): q = load(key); C += counts(name, q); a, t, k = run(name, q, clus); A += a; T += t; K += k
    A, T, K, C = map(pd.DataFrame, (A, T, K, C)); reproduce(A, T, C)
    A.to_csv(OUT/"e10_scoring_sensitivity.csv", index=False); T.to_csv(OUT/"e10_statistical_tests.csv", index=False); C.to_csv(OUT/"e10_tie_missing_counts.csv", index=False); K.to_csv(OUT/"e10_tie_missing_contribution.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 400)
    print(C.drop(columns=["missing_in_one_order", "missing_in_both_orders"]).to_string(index=False)); q = A[A.language == MEAN]; print(q[["model", "rule", "screen", "denominator", "accuracy_pct", "lo_pct", "hi_pct", "random_direction_pct", "above_random_pp", "above_random_lo_pp", "above_random_hi_pp"]].round(2).to_string(index=False))
    q = T[T.language == MEAN]; print(q.drop(columns=["status", "language"]).round(4).to_string(index=False)); print(K[K.language == MEAN].round(2).to_string(index=False)); print("E16_E10_RULES_OK", len(A), len(T))
