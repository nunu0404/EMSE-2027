#!/usr/bin/env python3
"""Second count of four main results from the raw outputs (see ../protocol_recount.md). Usage: python3 -B code/recount.py"""
import csv, json, re, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
RUN = Path(__file__).resolve().parents[1]; EXP = RUN.parents[2]; LAB = EXP / "labels_dorn_corrected"
E7 = EXP / "E7_rq2_fullgrid_gemma4/runs"; B, SEED = 10_000, 20261222
MODELS = {"Qwen2.5-VL-7B": ("qwen", E7 / "20261217_other_models/raw_qwen"), "Qwen3-VL-8B": ("qwen3", E7 / "20261219_qwen3_24gb/raw"),
          "Gemma-3-12B": ("gemma", E7 / "20261217_other_models/raw_gemma"), "Gemma4-12B": ("gemma4", E7 / "20261217_other_models/raw_gemma4"),
          "InternVL3.5-8B": ("internvl3_5", E7 / "20261217_other_models/raw_internvl3_5")}
DISP = {"default": "c07__monokai_dark__fs20__wrap80__lnon", "60 columns": "c08__monokai_dark__fs20__wrap60__lnon",
        "Friendly theme": "c10__friendly_light__fs20__wrap80__lnon", "monochrome theme": "c11__mono_light__fs20__wrap80__lnon"}
LANGS = ("java", "python", "cuda"); BINS = ("Fewer", "Equal", "1-2 more", "3+ more")
FULL = re.compile(r"FINAL_VERDICT: ([AB])"); LAST = re.compile(r"FINAL_VERDICT\s*:\s*([AB])\b", re.I)


def table(p):
    with open(p, newline="", encoding="utf-8") as f: return list(csv.DictReader(f))


def single(raw):
    m = FULL.fullmatch(raw.strip()); return m.group(1) if m else None


def last(raw):
    m = LAST.findall(raw); return m[-1].upper() if m else None


SN = {r["rq0_id"]: r for r in table(LAB / "snippets_552_with_human_ratings.csv")}
GROUP = {k: (r["language"], " ".join(r["raw_code"].split())) for k, r in SN.items()}


def rows_at(code, width):
    n = 0
    for line in code.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        L = len(line.expandtabs(4)); n += max(1, -(-L // width))
    return n


def pairs(name):
    out = [r for r in table(LAB / name) if r["human_preference"] in (r["snippet_i"], r["snippet_j"])]
    return sorted(out, key=lambda r: (LANGS.index(r["language"]), r["protocol_pair_id"]))


class Boot:
    """group draws within language; one matrix of draws per language"""
    def __init__(self, P):
        rng = np.random.default_rng(SEED); self.b = []; lang = np.array([p["language"] for p in P]); self.ix = [np.flatnonzero(lang == l) for l in LANGS]
        for l, ix in zip(LANGS, self.ix):
            g = sorted({GROUP[P[k][s]] for k in ix for s in ("snippet_i", "snippet_j")}); at = {x: n for n, x in enumerate(g)}
            cnt = rng.multinomial(len(g), np.full(len(g), 1 / len(g)), size=B).astype(np.float32)
            a = np.array([at[GROUP[P[k]["snippet_i"]]] for k in ix]); b = np.array([at[GROUP[P[k]["snippet_j"]]] for k in ix]); assert (a != b).all()
            self.b.append((cnt, a, b))

    def sums(self, V):
        """V: K x pairs -> list per language of (draws x K)"""
        out = []
        for ix, (cnt, a, b) in zip(self.ix, self.b):
            M = V[:, ix].T.astype(np.float32); r = np.empty((B, V.shape[0]))
            for s in range(0, B, 1000): r[s:s + 1000] = (cnt[s:s + 1000][:, a] * cnt[s:s + 1000][:, b]) @ M
            out.append(r)
        return out


def ratio(num, den, bt, kn, kd, ix):
    """pooled and equal-weight language-mean ratio in %, with draws"""
    p = 100 * num.sum() / den.sum(); s = sum(bt)
    with np.errstate(all="ignore"):
        d = 100 * s[:, kn] / s[:, kd]
        lp = np.mean([100 * num[i].sum() / den[i].sum() for i in ix]); ld = np.mean([100 * t[:, kn] / t[:, kd] for t in bt], axis=0)
    return p, d, lp, ld


def ci(d):
    d = d[np.isfinite(d)]; return tuple(np.percentile(d, [2.5, 97.5]))


def pv(d):
    d = d[np.isfinite(d)]; return min(1.0, 2 * (min((d <= 0).sum(), (d >= 0).sum()) + 1) / (len(d) + 1))


def outcome(P, calls, how):
    """+1 snippet_i, -1 snippet_j, 0 deferred"""
    o = np.zeros(len(P), int); why = np.zeros(len(P), int)
    for k, p in enumerate(P):
        w = []
        for od in ("AB", "BA"):
            first, second, v = calls[p["protocol_pair_id"], od][how]; exp = (p["snippet_i"], p["snippet_j"]) if od == "AB" else (p["snippet_j"], p["snippet_i"])
            assert (first, second) == exp; w.append(None if v is None else first if v == "A" else second)
        if None in w: why[k] = 1
        elif w[0] != w[1]: why[k] = 2
        else: o[k] = 1 if w[0] == p["snippet_i"] else -1
    return o, why


def load(path, want, stored):
    c, bad, n = {}, 0, 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line); pid = r.get("protocol_pair_id") or r["pair_id"]
            if pid not in want: continue
            raw = r["raw_output"]; a, b = r["snippet_first"], r["snippet_second"]; st = r[stored]; key = (pid, r["order"]); assert key not in c
            c[key] = {"single": (a, b, single(raw)), "stored": (a, b, st), "last": (a, b, last(raw))}; n += 1; bad += last(raw) != st
    return c, n, bad


def model(name):
    key, folder = MODELS[name]; R = []; log = []

    def add(item, parser, group, qty, num="", den="", val="", d=None, agg="pooled pairs", p="", note=""):
        lo, hi = ci(d) if d is not None else ("", "")
        R.append(dict(item=item, model=name, parser=parser, group=group, quantity=qty, numerator=num, denominator=den, value=val, ci_low=lo, ci_high=hi, bootstrap_p=p,
                      language_aggregation=agg, note=note))
    # 1. RQ1
    P = pairs("rq1_pairs_9000_seed42.csv"); n = len(P); assert n == 8809; want = {p["protocol_pair_id"] for p in P}; bt = Boot(P); raw = {}
    for arm in ("text", "image"):
        c = {}
        for od in ("AB", "BA"):
            x, m, bad = load(EXP / f"E1_text_vs_image/results/raw/{key}/{arm}_{od}.jsonl", want, "parsed_choice"); assert m == n and all(k[1] == od for k in x); c.update(x); log.append((arm + od, m, bad))
        raw[arm] = c
    for how, lab in (("stored", "archive verdict"), ("single", "single-line")):
        t, _ = outcome(P, raw["text"], how); i, _ = outcome(P, raw["image"], how); a, b = t != 0, i != 0
        q = {"selection reversed": a & b & (t != i), "entered deferral (text accepted, image deferred)": a & ~b, "left deferral (text deferred, image accepted)": ~a & b, "any change": t != i}
        V = np.array([*q.values(), a, b, a & b, np.ones(n)]).astype(float); S = bt.sums(V)
        for k, (nm, z) in enumerate(q.items()):
            v, d, lv, ld = ratio(z, np.ones(n), S, k, 7, bt.ix); add("1 RQ1 text to image", lab, "", nm, int(z.sum()), n, v, d); add("1 RQ1 text to image", lab, "", nm, "", "", lv, ld, "equal-weight language mean")
        T, D = (~a).mean(), (~b).mean(); o = (a != b).mean(); e = T * (1 - D) + D * (1 - T); s = sum(S); w = s[:, 7]; T_, D_ = 1 - s[:, 4] / w, 1 - s[:, 5] / w; o_ = (s[:, 1] + s[:, 2]) / w; e_ = T_ * (1 - D_) + D_ * (1 - T_)
        add("1 RQ1 text to image", lab, "", "Cohen kappa of the two deferral sets", int((~a & ~b).sum()), n, 1 - o / e, 1 - o_ / e_, note="numerator column = pairs deferred in both formats")
        add("1 RQ1 text to image", lab, "", "pairs deferred: text", int((~a).sum()), n, 100 * T); add("1 RQ1 text to image", lab, "", "pairs deferred: image", int((~b).sum()), n, 100 * D)
        add("1 RQ1 text to image", lab, "", "expected pairs deferred in one format only under independence", "", n, n * e)
    # grid
    P = pairs("rq2_pairs_3000_seed42.csv"); n = len(P); assert n == 2938; want = {p["protocol_pair_id"] for p in P}; bt = Boot(P); one = np.ones(n); C = {}
    gold = np.array([1 if p["human_preference"] == p["snippet_i"] else -1 for p in P])
    for dn, code in DISP.items():
        f = folder / f"{key}__{code}.jsonl"; C[dn], m, bad = load(f, want, "lenient_choice"); assert m == 2 * n; log.append((dn, m, bad))
    gain60 = {s: rows_at(SN[s]["raw_code"], 60) - rows_at(SN[s]["raw_code"], 80) for p in P for s in (p["snippet_i"], p["snippet_j"])}
    di = np.array([gain60[p["snippet_i"]] - gain60[p["snippet_j"]] for p in P])
    for how, lab in (("single", "single-line"), ("last", "last-verdict")):
        O = {dn: outcome(P, C[dn], how) for dn in DISP}; x, wx = O["default"]; y, wy = O["60 columns"]
        st = lambda o: np.where(o == 0, 2, np.where(o == gold, 0, 1)); sx, sy = st(x), st(y); nm = ("matches rating", "does not match", "deferred")
        M = np.array([[int(((sx == r) & (sy == c)).sum()) for c in range(3)] for r in range(3)]); it = "2 RQ4 80 to 60 columns"
        for r in range(3):
            for c in range(3): add(it, lab, f"{nm[r]} -> {nm[c]}", "3x3 cell", int(M[r, c]), n, 100 * M[r, c] / n)
        rev, ent, ext = M[0, 1] + M[1, 0], M[0, 2] + M[1, 2], M[2, 0] + M[2, 1]; gc, lc = M[1, 0] + M[2, 0], M[0, 1] + M[0, 2]
        assert rev == ((x * y) == -1).sum() and rev + ent + ext == (x != y).sum()
        for q, v in (("any change", rev + ent + ext), ("choice reversed", rev), ("entered deferral", ent), ("left deferral", ext), ("rating matches gained", gc), ("rating matches lost", lc),
                     ("net change in rating matches", gc - lc), ("net change in deferred count", ent - ext), ("accepted at both widths", M[:2, :2].sum()),
                     ("deferred at 80: unusable answer", (wx == 1).sum()), ("deferred at 80: conflicting choices", (wx == 2).sum()), ("deferred at 60: unusable answer", (wy == 1).sum()), ("deferred at 60: conflicting choices", (wy == 2).sum())):
            add(it, lab, "", q, int(v), n, 100 * v / n)
        # 3. row gain
        g = di * x; acc = (x != 0) & (y != 0); rv = acc & (x != y); masks = [g < 0, g == 0, (g >= 1) & (g <= 2), g >= 3]; it = "3 Row gain of the snippet chosen at 80 columns"
        S = bt.sums(np.array([z for m in masks for z in (rv & m, acc & m)]).astype(float)); keep = {}
        for k, (bn, m) in enumerate(zip(BINS, masks)):
            v, d, lv, ld = ratio(rv & m, acc & m, S, 2 * k, 2 * k + 1, bt.ix); keep[bn] = (v, d, lv, ld)
            add(it, lab, bn, "reversed among pairs accepted at both widths (%)", int((rv & m).sum()), int((acc & m).sum()), v, d, note="exploratory"); add(it, lab, bn, "reversed among pairs accepted at both widths (%)", "", "", lv, ld, "equal-weight language mean", note="exploratory")
        for bn in BINS[1:]:
            f, h = keep["Fewer"], keep[bn]
            add(it, lab, f"{bn} minus Fewer", "difference in reversal rate (pp)", "", "", h[0] - f[0], h[1] - f[1], p=pv(h[1] - f[1]), note="exploratory"); add(it, lab, f"{bn} minus Fewer", "difference in reversal rate (pp)", "", "", h[2] - f[2], h[3] - f[3], "equal-weight language mean", pv(h[3] - f[3]), "exploratory")
        # 4. theme and width
        it = "4 Theme and width"; th = ("60 columns", "Friendly theme", "monochrome theme"); allacc = np.all([O[d][0] != 0 for d in DISP], axis=0); V, idx = [], {}
        for dn in th:
            z = O[dn][0]
            for q, u, w in (("any change", z != x, one), ("choice reversed", (z * x) == -1, (z != 0) & (x != 0)), ("choice reversed, pairs accepted in all four displays", ((z * x) == -1) & allacc, allacc),
                            ("choice reversed, share of all pairs", (z * x) == -1, one), ("entered or left deferral", (z == 0) != (x == 0), one)):
                idx[dn, q] = (len(V), u, w); V += [u, w]
        S = bt.sums(np.array(V).astype(float)); val = {}
        for (dn, q), (k, u, w) in idx.items():
            val[dn, q] = ratio(u, w, S, k, k + 1, bt.ix); add(it, lab, dn, q, int(u.sum()), int(w.sum()), val[dn, q][0], val[dn, q][1])
        for t in th[1:]:
            for q in dict.fromkeys(q for _, q in idx):
                a, b = val[th[0], q], val[t, q]; add(it, lab, f"60 columns minus {t}", q, "", "", a[0] - b[0], a[1] - b[1], p=pv(a[1] - b[1]))
    return R, (name, log, gain60)


if __name__ == "__main__":
    with ProcessPoolExecutor(5) as ex: res = list(ex.map(model, MODELS))
    rows = [r for x, _ in res for r in x]
    meta = {}
    for r in table(EXP / "original_archive/data/render_metadata/grid_render_metadata.csv"):
        if r["condition"] in ("monokai_dark__fs20__wrap80__lnon", "monokai_dark__fs20__wrap60__lnon"): meta[r["rq0_id"], r["condition"][-12:-6]] = int(r["visual_rows"])
    g = res[0][1][2]; diff = [s for s in g if meta[s, "wrap60"] - meta[s, "wrap80"] != g[s]]; print(f"added rows: {len(g)} snippets, {len(diff)} differ from the render metadata", diff[:5])
    for _, (nm, log, _) in res: print(nm, "last-verdict re-parse differs from the stored archive verdict:", {k: b for k, _, b in log if b} or 0)
    fam = {}
    for r in rows:   # Holm: item 3 (five models), item 4 (ten contrasts), per parser / quantity / aggregation
        r["holm_p"] = ""; r["holm_family"] = ""
        if r["bootstrap_p"] != "": fam.setdefault((r["item"], r["parser"], r["quantity"], r["language_aggregation"], r["group"] if r["item"][0] == "3" else ""), []).append(r)
    for k, f in fam.items():
        f.sort(key=lambda r: r["bootstrap_p"]); m = 0
        for j, r in enumerate(f): m = max(m, min(1, r["bootstrap_p"] * (len(f) - j))); r["holm_p"] = m; r["holm_family"] = f"{len(f)} contrasts (chosen for this check)"
    with open(RUN / "analysis/recount.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0])); w.writeheader(); w.writerows(rows)
    print("E16_RECOUNT_OK", len(rows))
