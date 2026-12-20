#!/usr/bin/env python3
"""Legibility data set (protocol Addendum 5).  Reads raw files only; writes to a separate directory.
usage: e3_legibility.py [--raw RAW_DIR] [--out OUT_DIR]"""
import argparse, collections, csv, hashlib, json, re, sys
from pathlib import Path
sys.dont_write_bytecode = True
RUN = Path(__file__).resolve().parents[1]; E3 = RUN.parents[1]
sys.path.insert(0, str(E3.parent / "common"))
import prep_lib
from rapidfuzz.distance import Levenshtein
csv.field_size_limit(10**9)
OPS = sorted([">>>=", "<<=", ">>=", "**=", "//=", "...", "->", "::", "++", "--", "<<", ">>", "<=", ">=", "==", "!=", "&&", "||",
              "+=", "-=", "*=", "/=", "%=", "&=", "|=", "^=", "**", "//"], key=len, reverse=True)
TOK = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+(?:\.\d+)?|" + "|".join(re.escape(o) for o in OPS) + r"|[^\sA-Za-z0-9_]")
IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z"); NUM = re.compile(r"\d")


def tokens(s):
    return TOK.findall(s)


def kinds(toks):
    ident = [t for t in toks if IDENT.match(t)]
    ops = [t for t in toks if not IDENT.match(t) and not NUM.match(t)]
    return ident, ops


def overlap(a, b):
    ca, cb = collections.Counter(a), collections.Counter(b)
    return sum((ca & cb).values())


def strip_fence(text):
    lines = text.split("\n")
    if lines and lines[0].startswith("```"):
        lines = lines[1:]
    k = len(lines) - 1
    while k >= 0 and lines[k].strip() == "":
        k -= 1
    if k >= 0 and lines[k].strip() == "```":
        lines = lines[:k]
    return "\n".join(lines)


def strip_linenum(text):
    return "\n".join(re.sub(r"^\s*\d+(?:\s+|$)", "", l) for l in text.split("\n"))


def metrics(hyp, src, st, si, so):
    nows = lambda s: "".join(s.split())
    if not hyp.strip():
        return dict(cer=1.0, cer_no_whitespace=1.0, token_precision=0.0, token_recall=0.0, token_f1=0.0,
                    identifier_recovery=0.0, identifier_set_recovery=0.0, operator_recovery=0.0, n_tokens=0)
    ht = tokens(hyp); hi, ho = kinds(ht)
    ov = overlap(ht, st); p = ov / len(ht) if ht else 0.0; r = ov / len(st) if st else float("nan")
    return dict(cer=Levenshtein.distance(hyp, src) / len(src),
                cer_no_whitespace=Levenshtein.distance(nows(hyp), nows(src)) / max(1, len(nows(src))),
                token_precision=p, token_recall=r, token_f1=(2 * p * r / (p + r) if p + r else 0.0),
                identifier_recovery=overlap(hi, si) / len(si) if si else float("nan"),
                identifier_set_recovery=len(set(hi) & set(si)) / len(set(si)) if si else float("nan"),
                operator_recovery=overlap(ho, so) / len(so) if so else float("nan"), n_tokens=len(ht))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, default=RUN / "raw"); ap.add_argument("--out", type=Path, default=RUN / "legibility")
    a = ap.parse_args(); a.out.mkdir(parents=True, exist_ok=True)
    assert a.out.resolve() != a.raw.resolve()
    codes = prep_lib.load_codes()
    inv = dict(reversed(l.split("  ", 1)) for l in (E3 / "inputs.sha256").read_text().splitlines())
    images = {r["id"]: r["path"] for r in csv.DictReader(open(E3 / "images.csv"))}
    lang = {}
    for j in csv.DictReader(open(E3 / "jobs.csv")):
        lang[j["first"]] = j["language"]; lang[j["second"]] = j["language"]
    rows, seen = [], set()
    with open(a.out / "transcripts_export.jsonl", "w", encoding="utf-8") as ex:
        for line in open(a.raw / "transcripts.jsonl", encoding="utf-8"):
            t = json.loads(line); key = (t["repeat"], t["route"], t["snippet"])
            assert key not in seen, key; seen.add(key)
            sid, text = t["snippet"], t.get("text") or ""
            src = codes[sid]; st = tokens(src); si, so = kinds(st)
            base = {"repeat": t["repeat"], "route": t["route"], "image_id": sid, "image_path": images[sid],
                    "image_sha256": inv[images[sid]], "language": lang[sid], "status": t["status"],
                    "empty_response": int(not text.strip()), "truncated": int(bool(t.get("truncated")) or t["status"] == "truncated"),
                    "engine_error": t.get("error") or "", "gen_tokens": t.get("gen_tokens"), "ended_with_eos": t.get("ended_with_eos"),
                    "input_tokens": t.get("input_tokens"), "n_image_tokens": t.get("n_image_tokens"),
                    "ocr_boxes": t.get("n_boxes"), "ocr_mean_confidence": t.get("mean_confidence"),
                    "t_decode_s": t.get("t_decode"), "t_preprocess_s": t.get("t_preprocess"), "t_transcribe_s": t.get("t_transcribe"),
                    "t_assemble_s": t.get("t_assemble"),
                    "t_image_total_s": round(sum(t.get(k) or 0 for k in ("t_decode", "t_preprocess", "t_transcribe", "t_assemble")), 5),
                    "transcript_chars": len(text), "transcript_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
                    "source_chars": len(src), "source_tokens_lexical": len(st), "source_identifier_tokens": len(si),
                    "source_operator_tokens": len(so), "outer_fence_present": int(text.startswith("```"))}
            for name, hyp in (("raw", text), ("nofence", strip_fence(text)), ("nolinenum", strip_linenum(text))):
                for k, v in metrics(hyp, src, st, si, so).items():
                    base[f"{k}__{name}"] = v
            rows.append(base)
            ex.write(json.dumps({**{k: base[k] for k in ("repeat", "route", "image_id", "image_path", "image_sha256", "language", "status",
                                                          "transcript_sha256")}, "text": text}, ensure_ascii=False) + "\n")
    with open(a.out / "image_level.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    import pandas as pd
    d = pd.DataFrame(rows); mcols = [c for c in d.columns if "__" in c and not c.startswith("n_tokens")]
    parts = []
    for keys, g in list(d.groupby(["repeat", "route", "language"])) + [((r, ro, "all"), g) for (r, ro), g in d.groupby(["repeat", "route"])]:
        row = {"repeat": keys[0], "route": keys[1], "language": keys[2], "images": len(g), "empty": int(g.empty_response.sum()),
               "truncated": int(g.truncated.sum()), "engine_error": int((g.status == "engine_error").sum()),
               "outer_fence_present": int(g.outer_fence_present.sum()), "t_image_total_s_median": g.t_image_total_s.median(),
               "t_image_total_s_mean": g.t_image_total_s.mean()}
        for c in mcols:
            row[c + "_mean"] = g[c].mean(); row[c + "_median"] = g[c].median()
        parts.append(row)
    S = pd.DataFrame(parts); S.to_csv(a.out / "summary.csv", index=False)
    man = json.loads((a.raw / "manifest.json").read_text())["sessions"]
    snap = {"sessions": [{k: s.get(k) for k in ("session_id", "status", "started_at_utc", "finished_at_utc", "routes", "repeats", "n_pairs",
                                                 "transcribe_prompt", "self_max_new_tokens", "max_source_tokens", "generation", "p0_sha256",
                                                 "text_template_sha256", "packages", "easyocr_model_sha256", "ocr_impl_sha256", "code_sha256",
                                                 "tesseract", "environment", "token_audit")} for s in man],
            "model": {"id": "Qwen/Qwen2.5-VL-7B-Instruct", "revision": man[-1]["environment"]["model_snapshot"].rsplit("/", 1)[-1]},
            "decoding_note": "generate() is called with do_sample=False (greedy), batch 1, seed 42; judge max_new_tokens 24; "
                             "transcription max_new_tokens = self_max_new_tokens; the model's own generation_config is in environment",
            "inputs": {"images_csv_sha256": prep_lib.sha256_file(E3 / "images.csv"), "jobs_csv_sha256": prep_lib.sha256_file(E3 / "jobs.csv"),
                       "transcripts_jsonl_sha256": prep_lib.sha256_file(a.raw / "transcripts.jsonl")},
            "legibility_code_sha256": prep_lib.sha256_file(Path(__file__)), "rows": len(rows)}
    (a.out / "config_snapshot.json").write_text(json.dumps(snap, indent=1, default=str) + "\n")
    (a.out / "README.md").write_text(
        "# Legibility data set (E3 protocol Addendum 5)\nDerived from `" + str(a.raw) + "` without any new inference.\n"
        "- `transcripts_export.jsonl`: full transcript text per image x route x repeat with image id, path and sha256\n"
        "- `image_level.csv`: status flags, token counts, per-image times, CER, token F1, identifier / operator recovery\n"
        "  (column suffix `__raw`, `__nofence`, `__nolinenum`; definitions in protocol.md, Addendum 5)\n"
        "- `summary.csv`: means and medians by repeat, route and language\n- `config_snapshot.json`: model revision, prompts, decoding, versions, hashes\n"
        "Times are per image and repeat (first use in the route); OCR routes have no token counts.\n")
    pd.set_option("display.width", 220)
    show = S[S.language == "all"][["repeat", "route", "images", "empty", "truncated", "t_image_total_s_median", "cer__raw_mean", "cer__nofence_mean",
                                   "token_f1__raw_mean", "token_f1__nofence_mean", "token_f1__nolinenum_mean",
                                   "identifier_recovery__raw_mean", "operator_recovery__raw_mean"]]
    print(show.round(3).to_string(index=False)); print(f"LEGIBILITY_OK rows={len(rows)} out={a.out}")


if __name__ == "__main__":
    main()
