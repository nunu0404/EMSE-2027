#!/usr/bin/env python3
"""E13 runner: send the frozen calls to one API model, append-only, resumable.

  run_api.py --model opus55|haiku55|sol62 --subset pilot|all --out DIR
             [--concurrency 6] [--max-usd 150] [--limit N] [--dry-run] [--mock] [--retry-rejected]

Rules (protocol "Runner"):
- One independent single-turn request per call; no system prompt; content copied from the frozen call file.
- Any HTTP 200 response is final: written once to <model>.jsonl and never re-asked, whatever it contains
  (refusal, empty text, truncation, unparsable text).
- Only transport problems are retried (connection, timeout, 408/409/429/5xx/529), with backoff, up to 10
  attempts; a call still failing is logged in <model>.errors.jsonl and tried again on the next start.
- 401/403/404, quota exhaustion and server-side model substitution stop the run. Other 4xx answers are logged
  as request_rejected and not retried unless --retry-rejected is given after a protocol amendment; more than 10
  rejections stop the run.
- --max-usd stops the run when the list-price cost of the usage returned so far exceeds the limit.
- Keys come only from the environment (ANTHROPIC_API_KEY / OPENAI_API_KEY); this script never prints them.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import random
import socket
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

sys.dont_write_bytecode = True
RUN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import e13_lib as L  # noqa: E402

CALLS = RUN / "calls/e13_calls.jsonl"
FROZEN = RUN / "calls/frozen.json"
MAX_ATTEMPTS = 10
MAX_REJECTED = 10
TIMEOUT_S = 300.0


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


class Fatal(Exception):
    pass


class Rejected(Exception):
    pass


class Transient(Exception):
    def __init__(self, msg, retry_after=None):
        super().__init__(msg)
        self.retry_after = retry_after


# ------------------------------------------------------------------ providers
def _status_error(e, provider):
    code = getattr(e, "status_code", None)
    body = getattr(e, "body", None)
    headers = getattr(getattr(e, "response", None), "headers", None) or {}
    ra = headers.get("retry-after") if hasattr(headers, "get") else None
    msg = f"{provider} HTTP {code}: {str(e)[:500]}"
    text = json.dumps(body)[:2000] if body is not None else ""
    if code in (401, 403, 404) or "insufficient_quota" in text or "billing" in text.lower():
        raise Fatal(msg)
    if code in (408, 409, 429) or (code is not None and code >= 500):
        raise Transient(msg, float(ra) if ra and str(ra).replace(".", "", 1).isdigit() else None)
    raise Rejected(msg + " " + text)


def make_sender(model_key: str, mock: bool):
    m = L.MODELS[model_key]
    if mock:
        return mock_sender(model_key)
    if m["provider"] == "anthropic":
        import anthropic
        client = anthropic.Anthropic(max_retries=0, timeout=TIMEOUT_S)

        def send(req):
            try:
                r = client.messages.create(**req)
            except (anthropic.APIConnectionError, anthropic.APITimeoutError) as e:
                raise Transient(f"anthropic {type(e).__name__}: {e}")
            except anthropic.APIStatusError as e:
                _status_error(e, "anthropic")
            types = [b.type for b in r.content]
            text = "".join(b.text for b in r.content if b.type == "text")
            sd = getattr(r, "stop_details", None)
            return {"text": text, "response_model": r.model, "response_id": r.id,
                    "request_id": getattr(r, "_request_id", None), "stop_reason": r.stop_reason,
                    "refusal": r.stop_reason == "refusal",
                    "stop_details": sd.model_dump() if hasattr(sd, "model_dump") else sd,
                    "block_types": types, "usage": r.usage.model_dump(), "dump": r.model_dump(mode="json")}
        return send, f"anthropic=={anthropic.__version__}"
    import openai
    client = openai.OpenAI(max_retries=0, timeout=TIMEOUT_S)

    def send(req):
        try:
            r = client.responses.create(**req)
        except (openai.APIConnectionError, openai.APITimeoutError) as e:
            raise Transient(f"openai {type(e).__name__}: {e}")
        except openai.APIStatusError as e:
            _status_error(e, "openai")
        if r.status == "failed":
            raise Transient(f"openai response status failed: {getattr(r, 'error', None)}")
        inc = getattr(r, "incomplete_details", None)
        types = [o.type for o in (r.output or [])]
        refusal = any(getattr(c, "type", None) == "refusal" for o in (r.output or [])
                      for c in (getattr(o, "content", None) or []))
        return {"text": r.output_text or "", "response_model": r.model, "response_id": r.id,
                "request_id": getattr(r, "_request_id", None),
                "stop_reason": r.status + (f":{inc.reason}" if inc is not None and getattr(inc, "reason", None) else ""),
                "refusal": refusal, "stop_details": None, "block_types": types,
                "usage": r.usage.model_dump() if r.usage is not None else {}, "dump": r.model_dump(mode="json")}
    return send, f"openai=={openai.__version__}"


def mock_sender(model_key: str):
    """Deterministic offline stand-in used by the tests (never used for results)."""
    model_id = L.MODELS[model_key]["model"]
    lock = threading.Lock()
    state = {"n": 0}

    def send(req):
        with lock:
            state["n"] += 1
            n = state["n"]
        fp = L.request_fingerprint(req)
        h = int(fp[:8], 16)
        if os.environ.get("E13_MOCK_TRANSIENT") and n % 7 == 0 and not req.get("_retried"):
            req["_retried"] = True
            raise Transient("mock 429", 0.01)
        text = ["FINAL_VERDICT: A", "FINAL_VERDICT: B", "I think FINAL_VERDICT: B", ""][h % 4]
        return {"text": text, "response_model": os.environ.get("E13_MOCK_MODEL", model_id),
                "response_id": f"mock_{fp[:12]}", "request_id": None,
                "stop_reason": "end_turn", "refusal": False, "stop_details": None, "block_types": ["text"],
                "usage": {"input_tokens": 1900, "output_tokens": 80}, "dump": {"mock": True}}
    return send, "mock"


# ------------------------------------------------------------------ main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=sorted(L.MODELS))
    ap.add_argument("--subset", required=True, choices=["pilot", "all"])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--concurrency", type=int, default=6)
    ap.add_argument("--max-usd", type=float, required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true", help="build and fingerprint requests, send nothing")
    ap.add_argument("--mock", action="store_true", help="offline stand-in client (tests only)")
    ap.add_argument("--retry-rejected", action="store_true")
    args = ap.parse_args()

    frozen = json.loads(FROZEN.read_text())
    digest = hashlib.sha256(CALLS.read_bytes()).hexdigest()
    if digest != frozen["calls_sha256"]:
        raise SystemExit(f"call file drift: {digest}")
    calls = [json.loads(x) for x in open(CALLS)]
    if args.subset == "pilot":
        keep = set(frozen["pilot_pairs"])
        calls = [c for c in calls if c["meta"]["pair"] in keep]
        assert len(calls) == 20 * 12
    if args.limit:
        calls = calls[: args.limit]

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    key = args.model
    model_id = L.MODELS[key]["model"]
    raw_p, dump_p, err_p = out / f"{key}.jsonl", out / f"{key}.responses.jsonl", out / f"{key}.errors.jsonl"
    for marker in out.glob(f"{key}.STOPPED_*"):
        marker.rename(marker.with_name(marker.name + f".seen_{int(time.time())}"))

    if args.dry_run:
        rows = []
        for c in calls:
            req = L.build_request(key, c["content"])
            rows.append({"call_id": c["call_id"], "request_sha256": L.request_fingerprint(req),
                         "request_bytes": len(json.dumps(req))})
        (out / f"{key}.dryrun.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        print(f"dry run: {len(rows)} requests built, mean size {sum(r['request_bytes'] for r in rows)/len(rows):.0f} bytes")
        print("E13_DRYRUN_OK")
        return

    done, cost_so_far = set(), 0.0
    if raw_p.exists():
        for line in open(raw_p):
            r = json.loads(line)
            done.add(r["call_id"])
            cost_so_far += r.get("cost_usd") or 0.0
    rejected = set()
    if err_p.exists() and not args.retry_rejected:
        for line in open(err_p):
            e = json.loads(line)
            if e.get("kind") == "request_rejected":
                rejected.add(e["call_id"])
    todo = [c for c in calls if c["call_id"] not in done and c["call_id"] not in rejected]
    send, sdk = make_sender(key, args.mock)

    manifest = {"started": now(), "model_key": key, "model_requested": model_id, "subset": args.subset,
                "calls_sha256": digest, "n_selected": len(calls), "already_done": len(done),
                "skipped_rejected": len(rejected), "to_send": len(todo), "concurrency": args.concurrency,
                "max_usd": args.max_usd, "effort": L.EFFORT, "max_output_tokens": L.MAX_OUTPUT_TOKENS,
                "openai_image_detail": L.OPENAI_IMAGE_DETAIL, "sdk": sdk, "python": sys.version.split()[0],
                "host": socket.gethostname(), "platform": platform.platform(),
                "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "mock": args.mock,
                "lib_sha256": hashlib.sha256((Path(__file__).parent / "e13_lib.py").read_bytes()).hexdigest(),
                "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    with open(out / f"{key}.manifest.jsonl", "a") as f:
        f.write(json.dumps(manifest) + "\n")
    print(json.dumps(manifest), flush=True)

    lock = threading.Lock()
    stop = threading.Event()
    st = {"cost": cost_so_far, "ok": 0, "rejected": 0, "transient_left": 0, "reason": None, "t0": time.time()}

    def append(path, obj):
        with open(path, "a") as f:
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())

    def halt(reason):
        with lock:
            if st["reason"] is None:
                st["reason"] = reason
        stop.set()

    def work(c):
        if stop.is_set():
            return
        req = L.build_request(key, c["content"])
        fp = L.request_fingerprint(req)
        t_start, t0 = now(), time.perf_counter()
        last = None
        for attempt in range(1, MAX_ATTEMPTS + 1):
            if stop.is_set():
                return
            try:
                res = send(req)
                break
            except Transient as e:
                last = str(e)
                wait = e.retry_after if e.retry_after else min(120.0, 2.0 ** attempt) + random.random()
                time.sleep(wait)
            except Rejected as e:
                with lock:
                    st["rejected"] += 1
                    append(err_p, {"call_id": c["call_id"], "kind": "request_rejected", "time": now(),
                                   "error": str(e)[:3000], "request_sha256": fp})
                    n_rej = st["rejected"]
                if n_rej > MAX_REJECTED:
                    halt(f"more than {MAX_REJECTED} rejected requests")
                return
            except Fatal as e:
                with lock:
                    append(err_p, {"call_id": c["call_id"], "kind": "fatal", "time": now(), "error": str(e)[:3000]})
                halt("fatal: " + str(e)[:300])
                return
            except Exception as e:  # unexpected client-side error: log and stop
                with lock:
                    append(err_p, {"call_id": c["call_id"], "kind": "client_exception", "time": now(),
                                   "error": traceback.format_exc()[-3000:]})
                halt(f"client exception {type(e).__name__}")
                return
        else:
            with lock:
                st["transient_left"] += 1
                append(err_p, {"call_id": c["call_id"], "kind": "transient_exhausted", "time": now(),
                               "error": (last or "")[:3000], "attempts": MAX_ATTEMPTS})
            return
        latency = time.perf_counter() - t0
        meta = c["meta"]
        sc, lc = L.strict_choice(res["text"]), L.lenient_choice(res["text"])
        cost = L.cost_usd(key, res["usage"])
        row = {"call_id": c["call_id"], "model_key": key, "model_requested": model_id,
               "response_model": res["response_model"], **{k: meta[k] for k in
               ("condition", "pair", "language", "order", "first", "second", "first_label", "second_label", "route")},
               "raw_output": res["text"], "strict_choice": sc, "lenient_choice": lc,
               "strict_snippet": L.chosen_snippet(sc, meta), "lenient_snippet": L.chosen_snippet(lc, meta),
               "stop_reason": res["stop_reason"], "refusal": res["refusal"], "stop_details": res["stop_details"],
               "block_types": res["block_types"], "usage": res["usage"], "cost_usd": cost,
               "response_id": res["response_id"], "request_id": res["request_id"], "request_sha256": fp,
               "attempts": attempt, "latency_s": round(latency, 3), "t_start": t_start, "t_end": now(),
               "slurm_job_id": os.environ.get("SLURM_JOB_ID")}
        with lock:
            append(raw_p, row)
            append(dump_p, {"call_id": c["call_id"], "response": res["dump"]})
            st["ok"] += 1
            st["cost"] += cost
            n_ok, total = st["ok"], st["cost"]
        # the model that answered must be the model requested (no substitution); a dated alias is allowed
        rm = res["response_model"] or ""
        if not (rm == model_id or rm.startswith(model_id + "-")):
            halt(f"response model {rm!r} differs from requested {model_id!r}")
        if total > args.max_usd:
            halt(f"budget: {total:.2f} USD > {args.max_usd}")
        if n_ok % 100 == 0:
            el = time.time() - st["t0"]
            print(f"{now()} {key}: {n_ok}/{len(todo)} new responses, cost {total:.2f} USD, "
                  f"{n_ok / max(el, 1e-9) * 60:.1f}/min", flush=True)

    with ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        list(ex.map(work, todo))

    have = set()
    if raw_p.exists():
        have = {json.loads(x)["call_id"] for x in open(raw_p)}
    rej_all = set()
    if err_p.exists():
        rej_all = {json.loads(x)["call_id"] for x in open(err_p) if json.loads(x).get("kind") == "request_rejected"}
    rej_all -= have
    missing = [c["call_id"] for c in calls if c["call_id"] not in have and c["call_id"] not in rej_all]
    summary = {"finished": now(), "model_key": key, "subset": args.subset, "responses_total": len(have & {c["call_id"] for c in calls}),
               "selected": len(calls), "rejected_without_response": len(rej_all & {c["call_id"] for c in calls}),
               "missing": len(missing), "new_responses": st["ok"],
               "rejected_this_start": st["rejected"], "transient_exhausted": st["transient_left"],
               "cost_usd_total_list_price": round(st["cost"], 4), "stop_reason": st["reason"]}
    print(json.dumps(summary), flush=True)
    with open(out / f"{key}.manifest.jsonl", "a") as f:
        f.write(json.dumps(summary) + "\n")
    if st["reason"]:
        tag = st["reason"].split(":")[0].split()[0]
        (out / f"{key}.STOPPED_{tag}").write_text(json.dumps(summary) + "\n")
        print("E13_RUN_STOPPED", st["reason"])
        sys.exit(2)
    if missing:
        print(f"E13_RUN_INCOMPLETE missing={len(missing)} (rerun to retry transient failures)")
        sys.exit(3)
    (out / f"{key}.DONE").write_text(json.dumps(summary) + "\n")
    print("E13_RUN_OK")


if __name__ == "__main__":
    main()
