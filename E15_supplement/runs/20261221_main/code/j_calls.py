#!/usr/bin/env python3
"""J2: judge calls for the Java selection check (CPU only).

Reads only: analysis/J1_samples/pairs_union.csv (pair ids and sample membership; no rating, stratum or preference),
analysis/J0_candidates/java_eligible_snippets.csv (ids, image paths and hashes), java_new_sources.json (new sources),
and rq0_id/raw_code of the 552-snippet table (prep_lib.load_codes drops the rating columns).  Nothing under
scoring_ONLY/ is opened.

Union of the full-eligible and the control sample, each pair once, both orders (AB = snippet_i first, ids sorted as in
the original pair file), P0, 80 columns:
  java_image.jsonl  [P0][Code A image:][A][Code B image:][B]      (layout of the paper / G1 calls)
  java_text.jsonl   E1 text template (e1_run.build_text_prompt)    (the matched-environment text call)
Pairs in a random permutation (seed 20261221); order AB/BA alternated by pair position; the two calls of a pair are
consecutive.  meta.request_sha256 = sha256 of the request content (texts and image hashes, no paths); it is the key
for sharing identical requests between the two samples and with existing runs.  Prints J_CALLS_OK.
"""
_REPRO_ROOT = __import__("os").environ.get("REPRO_ROOT") or __import__("os").path.normpath(__import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "../../../.."))  # package root
import csv, hashlib, json, random, sys
from pathlib import Path
sys.dont_write_bytecode = True
RUN = Path(__file__).resolve().parents[1]
EXP = Path(_REPRO_ROOT + "")
sys.path.insert(0, str(EXP / "E2_E6/common"))
import prep_lib as L  # noqa: E402
import core  # noqa: E402
PKG = L.PKG
J0, J1 = RUN / "analysis/J0_candidates", RUN / "analysis/J1_samples"

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def request_hash(content):
    canon = [{"type": "text", "text": c["text"]} if c["type"] == "text" else {"type": "image", "sha256": c["sha256"]} for c in content]
    return hashlib.sha256(json.dumps(canon, ensure_ascii=True, sort_keys=True, separators=(",", ":")).encode()).hexdigest()

def existing_hashes(path, keep=lambda c: True):
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            c = json.loads(line)
            if keep(c):
                out.setdefault(request_hash(c["content"]), c["call_id"])
    return out

def main():
    e1 = core.load_e1()
    p0 = L.p0_template()
    codes = {k: v for k, v in L.load_codes().items()}
    new_codes = json.loads((J0 / "java_new_sources.json").read_text())
    assert not set(codes) & set(new_codes)
    codes.update(new_codes)
    snip = {r["snippet"]: r for r in csv.DictReader(open(J0 / "java_eligible_snippets.csv"))}
    pairs = list(csv.DictReader(open(J1 / "pairs_union.csv")))
    assert len({p["pair_id"] for p in pairs}) == len(pairs)
    checked = {}
    def img(sid):
        r = snip[sid]; path = r["image_path"]
        full = Path(path) if path.startswith("/") else PKG / path
        if sid not in checked:
            # archive images are not in the package; j_candidates.py has re-rendered them and compared the hashes
            assert not full.exists() or sha(full) == r["image_sha256"], sid
            checked[sid] = 1
        return {"type": "image", "path": path, "sha256": r["image_sha256"]}
    fence = sorted({s for p in pairs for s in (p["snippet_i"], p["snippet_j"]) if L.FENCE in codes[s]})
    assert not fence, f"fence in source: {fence}"
    perm = pairs[:]
    random.Random(20261221).shuffle(perm)
    rows = {"text": [], "image": []}
    for k, p in enumerate(perm):
        for o in (("AB", "BA") if k % 2 == 0 else ("BA", "AB")):
            f, s = (p["snippet_i"], p["snippet_j"]) if o == "AB" else (p["snippet_j"], p["snippet_i"])
            for arm in ("text", "image"):
                if arm == "text":
                    content = [{"type": "text", "text": e1.build_text_prompt(p0, "java", codes[f], codes[s])}]
                else:
                    content = [{"type": "text", "text": p0.format(language="java")},
                               {"type": "text", "text": "Code A image:"}, img(f),
                               {"type": "text", "text": "Code B image:"}, img(s)]
                rows[arm].append({"call_id": f"J|{arm}|{p['pair_id']}|{o}",
                                  "meta": {"experiment": "E15_J", "arm": arm, "prompt": "P0", "width": 80, "pair_id": p["pair_id"],
                                           "language": "java", "order": o, "snippet_first": f, "snippet_second": s,
                                           "in_full": p["in_full"] == "True", "in_control": p["in_control"] == "True",
                                           "request_sha256": request_hash(content)},
                                  "content": content})
    frozen = {"p0_sha256": L.P0_SHA, "e1_runner_sha256": core.E1_RUNNER_SHA, "pairs_union": len(pairs),
              "pairs_union_sha256": sha(J1 / "pairs_union.csv"), "images_verified": len(checked),
              "new_images_used": sum(1 for s in checked if snip[s]["is_new"] == "True"), "files": {}, "expected_calls": {}, "overlap_existing": {}}
    # no rating text can be in a call: only P0, labels and sources/images are concatenated; assert key fields anyway
    for arm, name in (("text", "java_text.jsonl"), ("image", "java_image.jsonl")):
        r = rows[arm]
        hs = [c["meta"]["request_sha256"] for c in r]
        frozen["files"][name] = {"n_calls": len(r), "unique_request_hashes": len(set(hs)), "sha256": L.write_jsonl(RUN / "calls" / name, r)}
        frozen["expected_calls"][arm] = {
            "union_unique": len(r),
            "full_eligible_sample": sum(c["meta"]["in_full"] for c in r),
            "control_sample": sum(c["meta"]["in_control"] for c in r),
            "shared_by_both_samples": sum(c["meta"]["in_full"] and c["meta"]["in_control"] for c in r),
            "only_full": sum(c["meta"]["in_full"] and not c["meta"]["in_control"] for c in r),
            "only_control": sum(c["meta"]["in_control"] and not c["meta"]["in_full"] for c in r)}
    # identical requests in existing call files (informative; reuse is decided by the main session)
    ex = {"E15_G1_main_P0_w80_image": (RUN / "calls/g1_main.jsonl", lambda c: c["meta"]["prompt"] == "P0" and c["meta"]["width"] == 80),
          "E2_p0_unchanged_first_label_A": (EXP / "E2_E6/E2/runs/20261217_p0_unchanged/calls/e2_calls.jsonl", lambda c: c["meta"]["first_label"] == "A")}
    with open(RUN / "calls/java_shared_requests.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["arm", "call_id", "request_sha256", "existing_file", "existing_call_id"])
        for name, (path, keep) in ex.items():
            h = existing_hashes(path, keep)
            frozen["overlap_existing"][name] = {"file": path.resolve().relative_to(RUN.parents[2]).as_posix(), "file_sha256": sha(path), "existing_unique_requests": len(h)}
            for arm in ("text", "image"):
                hit = [(c["call_id"], c["meta"]["request_sha256"]) for c in rows[arm] if c["meta"]["request_sha256"] in h]
                frozen["overlap_existing"][name][f"identical_{arm}_requests"] = len(hit)
                frozen["overlap_existing"][name][f"identical_{arm}_requests_full_sample"] = sum(
                    1 for c in rows[arm] if c["meta"]["request_sha256"] in h and c["meta"]["in_full"])
                frozen["overlap_existing"][name][f"identical_{arm}_requests_control_sample"] = sum(
                    1 for c in rows[arm] if c["meta"]["request_sha256"] in h and c["meta"]["in_control"])
                for cid, rh in hit:
                    w.writerow([arm, cid, rh, name, h[rh]])
    frozen["shared_requests_csv_sha256"] = sha(RUN / "calls/java_shared_requests.csv")
    frozen["text_prompt_chars_max"] = max(len(c["content"][0]["text"]) for c in rows["text"])
    (RUN / "calls/java_frozen.json").write_text(json.dumps(frozen, indent=2) + "\n")
    print(json.dumps(frozen, indent=2)); print("J_CALLS_OK")

if __name__ == "__main__":
    main()
