#!/usr/bin/env python3
"""Run a prepared list of judge calls for one model (restartable).

  run_calls.py --model qwen --calls <calls.jsonl> --out <dir> [--limit N]

Each line of the calls file is one independent conversation:
  {"call_id": str, "meta": {...}, "content": [{"type":"text","text":...} |
                                               {"type":"image","path":rel,"sha256":hex}]}
The calls file is built on CPU by the experiment's prepare script and holds no
rating, label, difficulty or scoring information.  Finished call_ids are
skipped; parse failures are stored and never regenerated; only infrastructure
errors (CUDA / OOM) are retried.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import core  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--calls", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--audit-decoded", type=int, default=8,
                    help="store the decoded model input for the first N calls of a session")
    args = ap.parse_args()

    e1 = core.load_e1()
    import torch

    calls = core.read_jsonl(args.calls)
    ids = [c["call_id"] for c in calls]
    if len(set(ids)) != len(ids):
        raise RuntimeError("duplicate call_id in calls file")
    args.out.mkdir(parents=True, exist_ok=True)
    stem = args.calls.stem
    raw_path = args.out / f"{args.model}__{stem}.jsonl"
    err_path = args.out / f"{args.model}__{stem}.errors.jsonl"
    man_path = args.out / f"{args.model}__{stem}.manifest.json"
    done = {k[0] for k in e1.read_done(raw_path, ("call_id",))}
    todo = [c for c in calls if c["call_id"] not in done]
    if args.limit:
        todo = todo[: args.limit]
    print(f"RUN model={args.model} calls={stem} total={len(calls)} done={len(done)} "
          f"todo={len(todo)}", flush=True)
    if not todo:
        print(f"RUN_DONE model={args.model} calls={stem} written=0", flush=True)
        return 0

    calls_sha = core.sha256_file(args.calls)
    manifest = json.loads(man_path.read_text()) if man_path.exists() else {
        "model_key": args.model, "calls_file": str(args.calls), "calls_sha256": calls_sha,
        "sessions": []}
    if manifest["calls_sha256"] != calls_sha:
        raise RuntimeError("calls file changed since the first session; refusing to append")

    t_load = time.perf_counter()
    session = e1.Session(args.model)
    load_s = time.perf_counter() - t_load
    session_id = f"{os.environ.get('SLURM_JOB_ID', 'local')}_{int(time.time())}"
    entry = {
        "session_id": session_id, "started_at_utc": e1.now(), "status": "running",
        "calls_at_start": len(done), "model_load_s": round(load_s, 2),
        "model_id": session.cfg["id"], "model_revision": session.cfg["revision"],
        "environment": e1.environment(session), "token_audit": session.token_audit(),
        "image_token_ids": core.image_token_ids(session.tokenizer),
        "code_sha256": {"core.py": core.sha256_file(Path(core.__file__)),
                        "run_calls.py": core.sha256_file(Path(__file__)),
                        "e1_run.py": core.E1_RUNNER_SHA},
        "original_modules": {k: {"path": str(p), "sha256": d} for k, (p, d) in e1.ORIG.items()},
        "generation": {"dtype": "bfloat16", "batch_size": 1, "do_sample": False,
                       "seed": e1.SEED, "thinking": False, "truncation": "none"},
    }

    def save_manifest():
        manifest["sessions"] = [s for s in manifest["sessions"]
                                if s["session_id"] != session_id] + [entry]
        tmp = man_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(manifest, indent=2) + "\n")
        tmp.replace(man_path)

    save_manifest()
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    written = 0
    with open(raw_path, "a", encoding="utf-8") as handle:
        for call in todo:
            max_new = int(call.get("max_new_tokens", e1.MAX_NEW_TOKENS))
            extract = call.get("extract", True)
            t_prep = time.perf_counter()
            content = []
            for block in call["content"]:
                if block["type"] == "image":
                    content.append({"type": "image",
                                    "image": core.open_image(block["path"], block["sha256"])})
                else:
                    content.append({"type": "text", "text": block["text"]})
            prep_s = time.perf_counter() - t_prep
            keep = written < args.audit_decoded
            t0 = time.perf_counter()
            info, attempts, history = e1.call_with_retry(
                lambda: core.generate(session, content, max_new, extract, keep), err_path,
                {"model_key": args.model, "call_id": call["call_id"]})
            torch.cuda.synchronize()
            latency = time.perf_counter() - t0
            row = {"call_id": call["call_id"], "model_key": args.model, **call.get("meta", {})}
            if extract:
                parsed = info.get("parsed_choice")
                row.update({
                    "strict_choice": core.strict_choice(info["raw_output"]),
                    "lenient_choice": parsed if parsed in ("A", "B") else None,
                    **info, **e1.add_effective(args.model, info),
                })
            else:
                row.update(info)
            row.update({
                "content_layout": [b["type"] for b in call["content"]],
                "text_sha256": [core.sha256_text(b["text"]) for b in call["content"]
                                if b["type"] == "text"],
                "image_sha256": [b["sha256"] for b in call["content"] if b["type"] == "image"],
                "max_new_tokens": max_new, "attempts": attempts, "retry_history": history,
                "image_load_s": round(prep_s, 4), "latency_s": round(latency, 4),
                "session_id": session_id, "created_at_utc": e1.now(),
            })
            handle.write(json.dumps(row, ensure_ascii=True) + "\n")
            handle.flush()
            written += 1
            if written % 100 == 0 or written == len(todo):
                rate = written / (time.monotonic() - start)
                print(f"PROGRESS model={args.model} calls={stem} {written}/{len(todo)} "
                      f"rate={rate:.3f}/s eta_min={(len(todo) - written) / rate / 60:.1f} "
                      f"peak_mem_mib={torch.cuda.max_memory_allocated() // 2**20}", flush=True)
            if written % 500 == 0:
                entry.update(calls_written=written, elapsed_s=round(time.monotonic() - start, 1))
                save_manifest()
    entry.update(status="complete", calls_written=written,
                 elapsed_s=round(time.monotonic() - start, 1),
                 peak_memory_mib=int(torch.cuda.max_memory_allocated() // 2**20),
                 finished_at_utc=e1.now())
    save_manifest()
    print(f"RUN_DONE model={args.model} calls={stem} written={written} "
          f"elapsed_s={entry['elapsed_s']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
