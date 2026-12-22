"""Low-memory copy of run_tm.py (amendment 2): parts of the network that text requests never use are kept on the CPU, the
allocator cache is emptied between calls, a call that does not fit is skipped and listed. E21 runner: E1 runner imported unchanged, message content replaced by the layout of the image request."""
_REPRO_ROOT = __import__("os").environ.get("REPRO_ROOT") or __import__("os").path.normpath(__import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "../../../.."))  # package root
import argparse, csv, hashlib, json, os, random, sys, time
from pathlib import Path
sys.dont_write_bytecode = True
EXP = Path(_REPRO_ROOT); R = EXP / "E21_text_layout/runs/20261222_main"
sys.path.insert(0, str(EXP / "E1_text_vs_image/code"))
import e1_run as E  # noqa: E402
a = argparse.ArgumentParser(); a.add_argument("--model", required=True); a.add_argument("--smoke", type=int, default=0); a.add_argument("--full-t0", action="store_true"); a.add_argument("--longest", action="store_true"); a = a.parse_args()
import torch  # noqa: E402
out = R / ("smoke" if a.smoke else "raw"); f_out = out / f"{a.model}.jsonl"
p0, codes = E.p0_template(), E.load_codes()
pairs = list(csv.DictReader(open(EXP / "E15_supplement/runs/20261221_main/inputs/pilot883.csv", encoding="utf-8-sig")))
assert len(pairs) == 883 and len({p["protocol_pair_id"] for p in pairs}) == 883
def fence(h, c): return f"Code {h}:\n{E.FENCE}\n{E.code_block_body(c)}{E.FENCE}"
def parts(lang, x, y): return [p0.format(language=lang), fence("A", codes[x]), fence("B", codes[y])]
jobs = [("TM", p, o) for p in pairs for o in ("AB", "BA")]
seen, rep = {}, []
for p in pairs:
    seen[p["language"]] = seen.get(p["language"], 0) + 1
    if seen[p["language"]] <= 10: rep.append(p)
jobs += [("T0", p, o) for p in (pairs if a.full_t0 else rep) for o in ("AB", "BA")]; assert len(jobs) == 1766 + (1766 if a.full_t0 else 60)
random.Random(20261222).shuffle(jobs)
LEN = {p["protocol_pair_id"]: len(codes[p["snippet_i"]]) + len(codes[p["snippet_j"]]) for p in pairs}
if a.longest: jobs = sorted(jobs, key=lambda j: -LEN[j[1]["protocol_pair_id"]])
if a.smoke: jobs = [j for j in jobs if j[0] == "TM"][: a.smoke] + [j for j in jobs if j[0] == "T0"][: a.smoke]
done = E.read_done(f_out, ("condition", "protocol_pair_id", "order"))
todo = [j for j in jobs if (j[0], j[1]["protocol_pair_id"], j[2]) not in done]
s = E.Session(a.model); env = E.environment(s); sid = f"{os.environ.get('SLURM_JOB_ID', 'local')}_{int(time.time())}"
moved = []
for q, mod in list(s.model.named_modules()):
    if q.split(".")[-1] in ("vision_tower", "multi_modal_projector", "embed_vision", "embed_audio", "vision_embedder", "audio_tower"): mod.to("cpu"); moved.append(q)
torch.cuda.empty_cache(); print("kept on CPU", moved, "allocated MiB", torch.cuda.memory_allocated() >> 20, flush=True); skipped = []
orig, cur = s.processor.apply_chat_template, {"parts": None, "text": None}
def patched(messages, **k):   # the E1 call sites stay unchanged; only the content list is swapped
    if cur["parts"] is not None: messages = [{"role": "user", "content": [{"type": "text", "text": t} for t in cur["parts"]]}]
    return orig(messages, **k)
s.processor.apply_chat_template = patched
t0 = time.monotonic(); lat = 0.0
with open(f_out, "a") as h:
    for n, (c, p, o) in enumerate(todo, 1):
        x, y = (p["snippet_i"], p["snippet_j"]) if o == "AB" else (p["snippet_j"], p["snippet_i"])
        if c == "TM": cur["parts"] = parts(p["language"], x, y); key = "\x00".join(cur["parts"]); prompt = ""
        else: cur["parts"] = None; key = prompt = E.build_text_prompt(p0, p["language"], codes[x], codes[y])
        t = time.perf_counter()
        torch.cuda.empty_cache()
        try: info, att, hist = E.call_with_retry(lambda: s.generate_text(prompt), out / f"{a.model}.errors.jsonl", {"condition": c, "protocol_pair_id": p["protocol_pair_id"], "order": o}, max_attempts=2)
        except RuntimeError as e:
            if not E.infra_error(e): raise
            skipped.append((c, p["protocol_pair_id"], o)); print("SKIPPED", skipped[-1], flush=True); continue
        info.update(E.add_effective(a.model, info))
        h.write(json.dumps({"experiment": "E21", "model_key": a.model, "condition": c, "protocol_pair_id": p["protocol_pair_id"], "order": o, "language": p["language"], "snippet_first": x, "snippet_second": y, **info, "request_sha256": hashlib.sha256(key.encode()).hexdigest(), "attempts": att, "latency_s": round(time.perf_counter() - t, 4), "session_id": sid, "created_at_utc": E.now()}) + "\n"); h.flush()
        if n % 200 == 0 or n == len(todo): print(f"PROGRESS {a.model} {n}/{len(todo)} {n / (time.monotonic() - t0):.2f}/s peak_mib={torch.cuda.max_memory_allocated() >> 20}", flush=True)
man = out / f"{a.model}.manifest.json"; M = json.loads(man.read_text()) if man.exists() else {"sessions": []}
M.update(model_id=s.cfg["id"], model_revision=s.cfg["revision"], runner_sha256=E.sha256_file(Path(__file__)), e1_runner_sha256=E.sha256_file(Path(E.__file__)), protocol_sha256=E.sha256_file(R / "protocol.md"), p0_sha256=E.P0_SHA)
M["sessions"].append(dict(session_id=sid, calls=len(todo), seconds=round(time.monotonic() - t0, 1), peak_mib=torch.cuda.max_memory_allocated() >> 20, environment=env, kept_on_cpu=moved, skipped=skipped, alloc_conf=os.environ.get("PYTORCH_ALLOC_CONF"), finished=E.now())); man.write_text(json.dumps(M, indent=1))
if a.smoke:
    cur["parts"] = ["<<P0>>", fence("A", "    int x;\n"), fence("B", "    int y;")]
    print("RENDERED", repr(s.processor.apply_chat_template([], tokenize=False, add_generation_prompt=True, **({"enable_thinking": False} if a.model == "gemma4" else {}))))
sha = lambda r: r["raw_output"]  # noqa: E731
arch = {}
for o in ("AB", "BA"):
    for l in open(EXP / f"E1_text_vs_image/results/raw/{a.model}/text_{o}.jsonl"):
        r = json.loads(l); arch[r["protocol_pair_id"], o] = r
rs = [json.loads(l) for l in open(f_out)]; t = [r for r in rs if r["condition"] == "T0"]
same_id = sum(r["input_ids_sha256"] == arch[r["protocol_pair_id"], r["order"]]["input_ids_sha256"] for r in t)
same_out = sum(r["raw_output"] == arch[r["protocol_pair_id"], r["order"]]["raw_output"] for r in t)
same_m = sum(r["effective_margin"] == arch[r["protocol_pair_id"], r["order"]]["effective_margin"] for r in t)
print(f"REPLAY {a.model} T0 calls={len(t)} same_input={same_id} same_output={same_out} same_margin={same_m}")
print(f"E21_RUN_{'INCOMPLETE' if skipped else 'OK'} {a.model} rows={len(rs)} skipped={len(skipped)}")
