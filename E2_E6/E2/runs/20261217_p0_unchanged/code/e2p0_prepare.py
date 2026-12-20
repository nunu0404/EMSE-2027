#!/usr/bin/env python3
"""E2, unmodified-prompt condition: the same 7,200 jobs as the main E2 run, but the judging prompt is the
paper's P0 with no added sentence.  Cells with first label = A are, by construction, the paper's image call and
the E1 text call; cells with first label = B differ from them only in the two label letters."""
import csv, json, sys
from pathlib import Path
sys.dont_write_bytecode = True
RUN = Path(__file__).resolve().parents[1]
E2 = RUN.parents[1]
sys.path.insert(0, str(E2.parent / "common"))
import prep_lib as L
import core


def main():
    e1 = core.load_e1()
    inv = L.inventory(E2)
    codes = L.load_codes()
    p0 = L.p0_template()
    head, tail = p0.split(e1.SPLIT_MARK)
    body = lambda c: c if c.endswith("\n") else c + "\n"  # noqa: E731
    images = {r["id"]: r["path"] for r in csv.DictReader(open(E2 / "images.csv"))}
    jobs = list(csv.DictReader(open(E2 / "jobs.csv")))
    assert len(jobs) == 7200
    calls, same_as_e1, skipped_fence = [], 0, 0
    for j in jobs:
        fl, sl = j["first_label"], j["second_label"]
        if j["route"] == "image":
            content = [{"type": "text", "text": p0.format(language=j["language"])}]
            for label, sid in ((fl, j["first"]), (sl, j["second"])):
                content.append({"type": "text", "text": f"Code {label} image:"})
                content.append({"type": "image", "path": images[sid], "sha256": inv[images[sid]]})
        else:
            a, b = codes[j["first"]], codes[j["second"]]
            text = (head.format(language=j["language"]) + f"Code {fl}:\n```\n" + body(a) + f"```\n\nCode {sl}:\n```\n"
                    + body(b) + "```\n\n" + e1.SPLIT_MARK + tail)
            if fl == "A":      # must be exactly the frozen E1 text prompt
                try:
                    assert text == e1.build_text_prompt(p0, j["language"], a, b), j
                    same_as_e1 += 1
                except ValueError:
                    skipped_fence += 1
            content = [{"type": "text", "text": text}]
        calls.append({"call_id": f"{j['pair']}|{j['order']}|{fl}{sl}|{j['route']}",
                      "meta": {"experiment": "E2_p0_unchanged", "pair": j["pair"], "language": j["language"],
                               "code_order": j["order"], "first": j["first"], "second": j["second"],
                               "first_label": fl, "second_label": sl, "route": j["route"]},
                      "content": content})
    sha = L.write_jsonl(RUN / "calls/e2_calls.jsonl", calls)
    frozen = {"calls_sha256": sha, "n_calls": len(calls), "p0_sha256": L.P0_SHA, "added_sentence": None,
              "source_cells_first_A_identical_to_E1_text_prompt": same_as_e1, "source_first_A_with_fence_in_code": skipped_fence,
              "jobs_sha256": L.sha256_file(E2 / "jobs.csv"),
              "image_layout": "blocks: P0 | 'Code <L> image:' | image | 'Code <L> image:' | image (paper layout)",
              "source_layout": "E1 text template: P0 head, 'Code <L>:' fenced code twice, P0 output instruction"}
    (RUN / "calls/frozen.json").write_text(json.dumps(frozen, indent=2) + "\n"); print(json.dumps(frozen, indent=2))


if __name__ == "__main__":
    main()
