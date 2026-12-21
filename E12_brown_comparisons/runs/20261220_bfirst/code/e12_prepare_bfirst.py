#!/usr/bin/env python3
"""E12 run 20261220_bfirst: build the calls files of the label-order conditions from the frozen calls of run 20261218_main.

Input: ../20261218_main/calls/e12_calls.jsonl (sha256 checked against its calls/frozen.json). Every condition keeps the
call_id, the pair, the order, the X/Y methods, the label mapping (A_method, B_method) and the two image blocks
(path + sha256) of the main-run call; only the prompt text and the order of the two labelled blocks change:
  bfirst        [P0]  ["Code B image:"] [image of B] ["Code A image:"] [image of A]   (primary; P0 unchanged)
  p0plus_afirst [P0+] ["Code A image:"] [image of A] ["Code B image:"] [image of B]   (secondary)
  p0plus_bfirst [P0+] ["Code B image:"] [image of B] ["Code A image:"] [image of A]   (secondary)
P0+ = P0 + blank line + the E2 sentence (E2 run 20261216_main, code/e2_prepare.py, ADDED).
"""
import hashlib
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
RUN = Path(__file__).resolve().parents[1]
MAIN = RUN.parent / "20261218_main"
ADDED = "Choose the label printed before the preferred snippet. Labels may appear in either order."


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def write_jsonl(path: Path, rows: list) -> str:
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return sha(path)


def main():
    src = MAIN / "calls/e12_calls.jsonl"
    frozen_main = json.loads((MAIN / "calls/frozen.json").read_text())
    assert sha(src) == frozen_main["calls_sha256"], "main calls drift"
    calls = [json.loads(l) for l in open(src) if l.strip()]
    assert len(calls) == 1600
    out = {"bfirst": [], "p0plus_afirst": [], "p0plus_bfirst": []}
    for c in calls:
        p0, la, ia, lb, ib = c["content"]
        assert la == {"type": "text", "text": "Code A image:"} and lb == {"type": "text", "text": "Code B image:"}
        assert ia["type"] == ib["type"] == "image" and c["meta"]["label_first"] == "A"
        p0plus = {"type": "text", "text": p0["text"] + "\n\n" + ADDED}
        for cond, prompt, blocks in (("bfirst", p0, [lb, ib, la, ia]),
                                     ("p0plus_afirst", p0plus, [la, ia, lb, ib]),
                                     ("p0plus_bfirst", p0plus, [lb, ib, la, ia])):
            meta = dict(c["meta"], experiment="E12", condition=cond,
                        label_first="B" if cond.endswith("bfirst") else "A",
                        prompt="P0+" if cond.startswith("p0plus") else "P0")
            out[cond].append({"call_id": c["call_id"], "meta": meta, "content": [prompt] + blocks})
    frozen = {"source_calls": str(src.relative_to(RUN.parent)), "source_calls_sha256": frozen_main["calls_sha256"],
              "added_sentence": ADDED, "conditions": {}}
    for cond, rows in out.items():
        frozen["conditions"][cond] = {"file": f"e12_{cond}_calls.jsonl", "n_calls": len(rows),
                                      "sha256": write_jsonl(RUN / f"calls/e12_{cond}_calls.jsonl", rows)}
    (RUN / "calls/frozen.json").write_text(json.dumps(frozen, indent=2) + "\n")
    print(json.dumps(frozen, indent=2))


if __name__ == "__main__":
    main()
