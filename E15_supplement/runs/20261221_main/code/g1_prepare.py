#!/usr/bin/env python3
"""G1: build the judge calls of GPU priority 1 (CPU only; no rating, label or stratum is read).

883 pairs of inputs/pilot883.csv, joined to the grid pair file by language and the two snippet ids; direction
(snippet_i first in order AB) is the stored direction of the grid pair file rq2_pairs_3000_seed42.csv, so that a P0
call here is the same request as the grid call of that pair, order and width.
  g1_main.jsonl               P0/P1 x 80/60 columns x AB/BA, 7,064 calls; pairs in a random permutation
                              (seed 20261221); the 8 calls of a pair consecutive, the four (prompt, width) conditions
                              rotated by pair position and the order alternated (balanced order)
  g1_rep_p0w80_s<seed>.jsonl  P0, 80 columns, both orders, 1,766 calls, calls shuffled with that seed (independent runs)
  g1_rep_p1w80_s20261224.jsonl  optional P1 80-column repeat
  g1_pilot.jsonl              first 13 pairs of the permutation of g1_main (104 calls; time and pipeline check only)
"""
_REPRO_ROOT = __import__("os").environ.get("REPRO_ROOT") or __import__("os").path.normpath(__import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "../../../.."))  # package root
import csv, hashlib, json, random, sys
from pathlib import Path
sys.dont_write_bytecode = True
RUN = Path(__file__).resolve().parents[1]
sys.path.insert(0, _REPRO_ROOT + "/E2_E6/common")
import prep_lib as L  # noqa: E402
PKG = L.PKG
INPUTS = RUN / "inputs"
COND = {80: "monokai_dark__fs20__wrap80__lnon", 60: "monokai_dark__fs20__wrap60__lnon"}
P1_PATH = PKG / "config/prompts/prompt_P1_minimal.txt"
P1_SHA = "b545f3859052d11cb9d2809a4b2b2f4648bc2293741218ea9344019328eb4734"

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    p0 = L.p0_template()
    assert L.P0_SHA == sha(L.P0_PATH) and sha(P1_PATH) == P1_SHA
    p1 = P1_PATH.read_text()
    assert p0.count("{language}") == 1 and p1.count("{language}") == 1
    prompts = {"P0": p0, "P1": p1}
    grid = {}
    for r in csv.DictReader(open(PKG / "data/pairs/rq2_pairs_3000_seed42.csv")):
        grid[(r["language"], frozenset((r["snippet_i"], r["snippet_j"])))] = r
    pairs, same_dir = [], 0
    for r in csv.DictReader(open(INPUTS / "pilot883.csv")):
        g = grid[(r["language"], frozenset((r["snippet_i"], r["snippet_j"])))]
        same_dir += (g["snippet_i"], g["snippet_j"]) == (r["snippet_i"], r["snippet_j"])
        pairs.append({"pair": g["protocol_pair_id"], "rq1_pair": r["protocol_pair_id"], "language": r["language"],
                      "snippet_i": g["snippet_i"], "snippet_j": g["snippet_j"]})
    assert len(pairs) == 883 and len({p["pair"] for p in pairs}) == 883
    want = {}
    for r in csv.DictReader(open(PKG / "data/render_metadata/grid_render_metadata.csv")):
        for w, c in COND.items():
            if r["condition"] == c:
                want[(w, r["rq0_id"])] = (f"images/rq2_rendering_grid/{c}/{r['rq0_id']}.png", r["image_sha256"])
    checked = {}
    def img(w, sid):
        path, d = want[(w, sid)]
        if path not in checked:
            assert sha(PKG / path) == d, path
            checked[path] = d
        return {"type": "image", "path": path, "sha256": d}
    def call(p, pk, w, order, prefix=""):
        f, s = (p["snippet_i"], p["snippet_j"]) if order == "AB" else (p["snippet_j"], p["snippet_i"])
        return {"call_id": f"{prefix}{pk}|w{w}|{p['pair']}|{order}",
                "meta": {"experiment": "E15_G1", "prompt": pk, "width": w, "pair_id": p["pair"], "rq1_pair_id": p["rq1_pair"],
                         "language": p["language"], "order": order, "snippet_first": f, "snippet_second": s},
                "content": [{"type": "text", "text": prompts[pk].format(language=p["language"])},
                            {"type": "text", "text": "Code A image:"}, img(w, f),
                            {"type": "text", "text": "Code B image:"}, img(w, s)]}
    conds = [("P0", 80), ("P0", 60), ("P1", 80), ("P1", 60)]
    perm = pairs[:]
    random.Random(20261221).shuffle(perm)
    main_rows = []
    for k, p in enumerate(perm):
        rot = conds[k % 4:] + conds[:k % 4]
        orders = ("AB", "BA") if (k // 4) % 2 == 0 else ("BA", "AB")
        for pk, w in rot:
            for o in orders:
                main_rows.append(call(p, pk, w, o))
    assert len(main_rows) == 7064
    frozen = {"p0_sha256": L.P0_SHA, "p1_sha256": P1_SHA, "pairs": 883, "same_direction_as_pair_file": same_dir,
              "pairs_file_sha256": sha(PKG / "data/pairs/rq2_pairs_3000_seed42.csv"),
              "pilot883_sha256": sha(INPUTS / "pilot883.csv"), "files": {}}
    def put(name, rows):
        frozen["files"][name] = {"n_calls": len(rows), "sha256": L.write_jsonl(RUN / "calls" / name, rows)}
    put("g1_pilot.jsonl", [dict(c, call_id="pilot|" + c["call_id"]) for c in main_rows[:104]])
    put("g1_main.jsonl", main_rows)
    for pk, seed in (("P0", 20261222), ("P0", 20261223), ("P1", 20261224)):
        rows = [call(p, pk, 80, o, prefix=f"rep{seed}|") for p in pairs for o in ("AB", "BA")]
        random.Random(seed).shuffle(rows)
        put(f"g1_rep_{pk.lower()}w80_s{seed}.jsonl", rows)
    frozen["images_verified"] = len(checked)
    (RUN / "calls/g1_frozen.json").write_text(json.dumps(frozen, indent=2) + "\n")
    with open(RUN / "calls/g1_pairs.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(pairs[0])); w.writeheader(); w.writerows(pairs)
    print(json.dumps(frozen, indent=2)); print("G1_PREPARE_OK")
if __name__ == "__main__":
    main()
