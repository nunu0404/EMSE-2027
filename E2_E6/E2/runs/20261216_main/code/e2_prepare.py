#!/usr/bin/env python3
"""E2: build the frozen calls file (7,200 calls = 900 pairs x 2 code orders x 2 label
placements x 2 routes).  scoring_ONLY.csv is never opened here."""
import csv, json, sys
from pathlib import Path
sys.dont_write_bytecode = True
RUN = Path(__file__).resolve().parents[1]
E2 = RUN.parents[1]
sys.path.insert(0, str(E2.parent / "common"))
import prep_lib as L

ADDED = "Choose the label printed before the preferred snippet. Labels may appear in either order."


def p0_e2(language: str) -> str:
    """P0 unchanged (criteria and the A-then-B output example), mandated sentence appended
    as a final paragraph.  Placement frozen by the validity-only pilots (protocol.md)."""
    return L.p0_template().format(language=language) + "\n\n" + ADDED


def main():
    inv = L.inventory(E2)
    codes = L.load_codes()
    images = {r["id"]: r["path"] for r in csv.DictReader(open(E2 / "images.csv"))}
    jobs = list(csv.DictReader(open(E2 / "jobs.csv")))
    assert len(jobs) == 7200
    calls = []
    for j in jobs:
        fl, sl = j["first_label"], j["second_label"]
        assert {fl, sl} == {"A", "B"}
        prompt = p0_e2(j["language"])
        if j["route"] == "image":
            content = [{"type": "text", "text": prompt}]
            for label, sid in ((fl, j["first"]), (sl, j["second"])):
                content.append({"type": "text", "text": f"Code {label} image:"})
                content.append({"type": "image", "path": images[sid], "sha256": inv[images[sid]]})
        else:
            text = (prompt + "\n\n" + f"Code {fl}:\n" + L.fenced(codes[j["first"]]) + "\n\n"
                    + f"Code {sl}:\n" + L.fenced(codes[j["second"]]))
            content = [{"type": "text", "text": text}]
        calls.append({
            "call_id": f"{j['pair']}|{j['order']}|{fl}{sl}|{j['route']}",
            "meta": {"experiment": "E2", "pair": j["pair"], "language": j["language"],
                     "code_order": j["order"], "first": j["first"], "second": j["second"],
                     "first_label": fl, "second_label": sl, "route": j["route"]},
            "content": content})
    sha = L.write_jsonl(RUN / "calls/e2_calls.jsonl", calls)
    ex = RUN / "calls/examples"; ex.mkdir(exist_ok=True)
    for c in calls[:8]:
        name = c["call_id"].replace("|", "_")
        (ex / f"{name}.txt").write_text("\n".join(
            b["text"] if b["type"] == "text" else f"<IMAGE {b['path']}>" for b in c["content"]) + "\n")
    frozen = {"calls_sha256": sha, "n_calls": len(calls), "added_sentence": ADDED,
              "p0_sha256": L.P0_SHA, "p0_e2_template_sha256": L.hashlib.sha256(
                  p0_e2("{language}").encode()).hexdigest(),
              "jobs_sha256": L.sha256_file(E2 / "jobs.csv"),
              "images_csv_sha256": L.sha256_file(E2 / "images.csv"),
              "source_layout": "one text block: P0+sentence, blank line, 'Code <L>:' + fenced raw code, twice",
              "image_layout": "blocks: P0+sentence | 'Code <L> image:' | image | 'Code <L> image:' | image"}
    (RUN / "calls/frozen.json").write_text(json.dumps(frozen, indent=2) + "\n")
    print(json.dumps(frozen, indent=2))


if __name__ == "__main__":
    main()
