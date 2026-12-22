#!/usr/bin/env python3
"""J0: audit of the 108 Java archive snippets outside the 313 used ones, and rendering of the eligible ones.

Inclusion rule (protocol.md section 4, frozen before this script existed): a candidate is eligible if its source
file exists (and decodes as UTF-8), its rating column maps uniquely, its whitespace-normalised source differs from
every other eligible Java snippet (existing snippets first), and it renders with the archive renderer without error.

Sources: benchmarks/downloads/{DatasetBW.zip, DatasetDorn.zip, Dataset.zip} (benchmarks/fetch_benchmarks.sh).
Rating mapping: Buse oracle.csv (no header) columns 3..102, file k -> column k (0-based index k+1);
Dorn dataset/scores/java.csv (no header), first column dropped, file k (101..221) -> column k-100 (corrected mapping);
Scalabrino Dataset/scores.csv column 'Snippet<k>'.
raw_code convention of the 313 used snippets (checked here on all 313): UTF-8 text with CRLF/CR -> LF.
Renderer: original_archive/code/01_rendering/token_preserving_renderer.py, Monokai, 20 px, wrap 80, line numbers on, tab 4,
pad 10, line gap 6 (the settings of images/rq2_rendering_grid/monokai_dark__fs20__wrap80__lnon). Before any new
image is written, all 313 used Java snippets are re-rendered and must be byte-identical to the archive PNGs.

No model output is read.  Ratings are written only under scoring_ONLY/.  Prints J_CANDIDATES_OK.
"""
_REPRO_ROOT = __import__("os").environ.get("REPRO_ROOT") or __import__("os").path.normpath(__import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "../../../.."))  # package root
import csv, hashlib, importlib.util, io, json, re, sys, zipfile
from pathlib import Path
import numpy as np, pandas as pd
sys.dont_write_bytecode = True
RUN = Path(__file__).resolve().parents[1]
EXP = Path(_REPRO_ROOT + "")
PKG = EXP / "original_archive"
DL = EXP / "benchmarks/downloads"
OUT = RUN / "analysis/J0_candidates"
IMG = RUN / "images/java_new"
RENDERER = PKG / "code/01_rendering/token_preserving_renderer.py"
RENDERER_SHA = "a10adafec4f7ffe23cd674f25ccd7ec5b42cd411055e71c56fc0b96ae5fc0027"
FONT = PKG / "code/01_rendering/fonts/DejaVuSansMono.ttf"
FONT_SHA = "39c29931201f08dd89fdba4129c76288e6baeecf7c94fe4f6a757f2b50718b1b"
BASE = "monokai_dark__fs20__wrap80__lnon"
SPEC = {"Buse": ("DatasetBW.zip", "snippets/{k}.jsnp", range(1, 101)),
        "Dorn": ("DatasetDorn.zip", "dataset/snippets/java/{k}.jsnp", range(101, 222)),
        "Scalabrino": ("Dataset.zip", "Dataset/Snippets/{k}.jsnp", range(1, 201))}
csv.field_size_limit(10**9)

def sha(b): return hashlib.sha256(b).hexdigest()
def sha_file(p): return sha(Path(p).read_bytes())
def ws_hash(t): return sha(re.sub(r"\s+", " ", t).strip().encode())

def main():
    log = {}
    zips = {b: zipfile.ZipFile(DL / z) for b, (z, _, _) in SPEC.items()}
    log["archives_sha256"] = {z: sha_file(DL / z) for z, _, _ in SPEC.values()}
    buse_r = pd.read_csv(io.BytesIO(zips["Buse"].read("oracle.csv")), header=None).iloc[:, 2:].apply(pd.to_numeric, errors="coerce")
    dorn_r = pd.read_csv(io.BytesIO(zips["Dorn"].read("dataset/scores/java.csv")), header=None).iloc[:, 1:].apply(pd.to_numeric, errors="coerce")
    scal_r = pd.read_csv(io.BytesIO(zips["Scalabrino"].read("Dataset/scores.csv")))
    log["rating_matrix_shapes"] = {"Buse": list(buse_r.shape), "Dorn": list(dorn_r.shape), "Scalabrino": list(scal_r.shape)}
    assert buse_r.shape[1] == 100 and dorn_r.shape[1] == 121, log
    scal_cols = [c for c in scal_r.columns if re.fullmatch(r"Snippet\d+", c)]
    assert len(scal_cols) == 200 == len(set(scal_cols))

    def ratings(b, k):
        """returns (vector or None, n matching columns)"""
        if b == "Buse":
            return buse_r.iloc[:, k - 1].to_numpy(), 1
        if b == "Dorn":
            return dorn_r.iloc[:, k - 101].to_numpy(), 1
        cols = [c for c in scal_cols if c == f"Snippet{k}"]
        return (pd.to_numeric(scal_r[cols[0]], errors="coerce").to_numpy() if len(cols) == 1 else None), len(cols)

    pool = pd.read_csv(EXP / "original_archive/data/features_and_baseline_predictions/java/pooled_313_processed.csv",
                       usecols=["rq0_id", "snippet_id", "dataset_name"])
    kept = {(r.dataset_name, int(r.snippet_id)): r.rq0_id for r in pool.itertuples()}
    assert len(kept) == 313
    corr = pd.read_csv(EXP / "labels_dorn_corrected/snippets_552_with_human_ratings.csv")
    corr = corr[corr.language == "java"].set_index("rq0_id")
    orig_codes = pd.read_csv(PKG / "data/snippets/snippets_552_with_human_ratings.csv", usecols=["rq0_id", "raw_code"]).set_index("rq0_id")["raw_code"]

    rows = []
    for b, (_, pat, ks) in SPEC.items():
        names = set(zips[b].namelist())
        for k in ks:
            entry = pat.format(k=k)
            r = {"benchmark": b, "file_number": k, "archive_entry": entry, "existing_rq0_id": kept.get((b, k), ""),
                 "source_exists": entry in names, "utf8_ok": False, "raw_code": None}
            if r["source_exists"]:
                raw = zips[b].read(entry)
                try:
                    t = raw.decode("utf-8"); r["utf8_ok"] = True
                    r["raw_code"] = t.replace("\r\n", "\n").replace("\r", "\n")
                    r["source_sha256"] = sha(r["raw_code"].encode()); r["ws_hash"] = ws_hash(r["raw_code"])
                    r["lines"] = r["raw_code"].strip("\n").count("\n") + 1
                    r["nonblank"] = bool(r["raw_code"].strip())
                except UnicodeDecodeError:
                    pass
            v, nmatch = ratings(b, k)
            r["rating_columns_matched"] = nmatch
            r["n_ratings"] = int(np.isfinite(v).sum()) if v is not None else 0
            r["mean_rating"] = float(np.nanmean(v)) if r["n_ratings"] else np.nan
            rows.append(r)
    df = pd.DataFrame(rows)
    assert len(df) == 421 and (df.existing_rq0_id != "").sum() == 313

    # checks on the 313 used snippets: source text convention and rating mapping (incl. corrected Dorn column)
    ex = df[df.existing_rq0_id != ""]
    code_equal = sum(r.raw_code == orig_codes[r.existing_rq0_id] for r in ex.itertuples())
    dev = np.abs(ex.mean_rating.to_numpy() - corr.loc[ex.existing_rq0_id, "human_mean_score"].to_numpy())
    log["existing_313_raw_code_equal_to_archive_text_crlf_to_lf"] = int(code_equal)
    log["existing_313_mean_rating_max_abs_dev_from_corrected_table"] = float(dev.max())
    dk = ex[ex.benchmark == "Dorn"]
    prev = np.array([np.nanmean(dorn_r.iloc[:, k - 102].to_numpy()) if k > 101 else np.nan for k in dk.file_number])
    log["dorn_kept_90_mean_equals_column_k_minus_100"] = int((np.abs(dk.mean_rating.to_numpy() - corr.loc[dk.existing_rq0_id, "human_mean_score"].to_numpy()) < 1e-12).sum())
    log["dorn_kept_90_previous_column_would_equal_corrected"] = int((np.abs(prev - corr.loc[dk.existing_rq0_id, "human_mean_score"].to_numpy()) < 1e-12).sum())
    assert code_equal == 313 and dev.max() < 1e-12

    # duplicates over all 421 (whitespace-normalised)
    grp = df.groupby("ws_hash")
    df["ws_dup_size"] = grp.ws_hash.transform("size")
    df["ws_dup_members"] = df.ws_hash.map(lambda h: ";".join(f"{r.benchmark}:{r.file_number}" for r in df[df.ws_hash == h].itertuples()))
    df.loc[df.ws_dup_size == 1, "ws_dup_members"] = ""
    df["exact_dup_size"] = df.groupby("source_sha256").source_sha256.transform("size")
    log["ws_duplicate_groups_all421"] = sorted(set(df[df.ws_dup_size > 1].ws_dup_members))

    # pre-render eligibility of candidates (existing snippets first within a duplicate group)
    def pre_reason(r):
        if not r.source_exists: return "source_missing"
        if not r.utf8_ok or not r.nonblank: return "source_unreadable"
        if r.rating_columns_matched != 1: return "rating_not_unique"
        if r.n_ratings == 0: return "rating_missing"
        return ""
    cand = df[df.existing_rq0_id == ""].copy()
    assert len(cand) == 108 and cand.benchmark.value_counts().to_dict() == {"Scalabrino": 76, "Dorn": 31, "Buse": 1}
    cand["new_id"] = [f"jnew_{r.benchmark.lower()}_{r.file_number:03d}" for r in cand.itertuples()]
    cand["reason"] = [pre_reason(r) for r in cand.itertuples()]
    seen = set(ex.ws_hash)
    for i, r in cand.sort_values(["benchmark", "file_number"]).iterrows():
        if r.reason: continue
        if r.ws_hash in seen: cand.loc[i, "reason"] = "duplicate_normalised_source"
        else: seen.add(r.ws_hash)

    # renderer: identity proof on all 313 used Java snippets, then the candidates
    assert sha_file(RENDERER) == RENDERER_SHA and sha_file(FONT) == FONT_SHA
    spec = importlib.util.spec_from_file_location("token_preserving_renderer", RENDERER)
    mod = importlib.util.module_from_spec(spec); sys.modules["token_preserving_renderer"] = mod; spec.loader.exec_module(mod)
    def render(code, out):
        return mod.render_code(code, "java", out, FONT, "monokai", 20, 80, line_numbers=True, tab_width=4, image_pad=10, line_gap=6)
    grid = {r["rq0_id"]: r for r in csv.DictReader(open(PKG / "data/render_metadata/grid_render_metadata.csv")) if r["condition"] == BASE}
    tmp = OUT / "identity_tmp"; tmp.mkdir(parents=True, exist_ok=True)
    ident, bad = 0, []
    for r in ex.itertuples():
        rid = r.existing_rq0_id
        base = PKG / "images/rq2_rendering_grid" / BASE / f"{rid}.png"
        assert not base.exists() or sha_file(base) == grid[rid]["image_sha256"], rid  # images are not in the package
        out = tmp / f"{rid}.png"; render(r.raw_code, out)
        same = sha_file(out) == grid[rid]["image_sha256"]; ident += same
        if not same: bad.append(rid)
        out.unlink()
    tmp.rmdir()
    import PIL, pygments
    log["render_identity"] = {"existing_java_rerendered": 313, "byte_identical": int(ident), "not_identical": bad,
                              "pillow": PIL.__version__, "pygments": pygments.__version__, "python": sys.version.split()[0]}
    render_ok = ident == 313
    cand["image_path"] = ""; cand["image_sha256"] = ""; cand["image_width"] = 0; cand["image_height"] = 0
    if render_ok:
        IMG.mkdir(parents=True, exist_ok=True)
        for i, r in cand.iterrows():
            if r.reason: continue
            out = IMG / f"{r.new_id}.png"
            try:
                lay = render(r.raw_code, out)
                from PIL import Image
                with Image.open(out) as im:
                    im.load(); assert im.size == (lay["image_width"], lay["image_height"]) and im.convert("L").getextrema()[0] != im.convert("L").getextrema()[1]
                cand.loc[i, ["image_path", "image_sha256", "image_width", "image_height"]] = ["../" + out.relative_to(RUN.parents[2]).as_posix(), sha_file(out), lay["image_width"], lay["image_height"]]
            except Exception as e:  # noqa: BLE001
                cand.loc[i, "reason"] = "render_error"; log.setdefault("render_errors", {})[r.new_id] = repr(e)
    else:
        cand.loc[cand.reason == "", "reason"] = "render_not_attempted_identity_check_failed"
    cand["eligible"] = cand.reason == ""
    cand.loc[cand.eligible, "reason"] = "eligible"

    cols = ["new_id", "benchmark", "file_number", "archive_entry", "source_exists", "utf8_ok", "lines", "source_sha256", "ws_hash",
            "exact_dup_size", "ws_dup_size", "ws_dup_members", "rating_columns_matched", "n_ratings", "image_path", "image_sha256",
            "image_width", "image_height", "eligible", "reason"]
    cand[cols].to_csv(OUT / "candidates.csv", index=False)
    counts = cand.groupby(["benchmark", "reason"]).size().rename("n").reset_index()
    tot = cand.groupby("reason").size().rename("n").reset_index(); tot.insert(0, "benchmark", "ALL")
    pd.concat([counts, tot]).to_csv(OUT / "counts_by_reason.csv", index=False)

    # eligible Java pool: the 313 used snippets + eligible candidates (no ratings in this file)
    el = pd.concat([
        pd.DataFrame({"snippet": ex.existing_rq0_id, "benchmark": ex.benchmark, "file_number": ex.file_number, "is_new": False,
                      "ws_hash": ex.ws_hash, "source_sha256": ex.source_sha256,
                      "image_path": [f"images/rq2_rendering_grid/{BASE}/{i}.png" for i in ex.existing_rq0_id],
                      "image_sha256": [grid[i]["image_sha256"] for i in ex.existing_rq0_id]}),
        pd.DataFrame({"snippet": cand[cand.eligible].new_id, "benchmark": cand[cand.eligible].benchmark,
                      "file_number": cand[cand.eligible].file_number, "is_new": True, "ws_hash": cand[cand.eligible].ws_hash,
                      "source_sha256": cand[cand.eligible].source_sha256, "image_path": cand[cand.eligible].image_path,
                      "image_sha256": cand[cand.eligible].image_sha256})]).sort_values("snippet")
    el.to_csv(OUT / "java_eligible_snippets.csv", index=False)
    (OUT / "java_new_sources.json").write_text(json.dumps({r.new_id: r.raw_code for r in cand[cand.eligible].itertuples()}, ensure_ascii=True, indent=0))
    # ratings: scoring only
    sc = pd.concat([pd.DataFrame({"snippet": ex.existing_rq0_id, "benchmark": ex.benchmark, "mean_rating": ex.mean_rating, "n_ratings": ex.n_ratings}),
                    pd.DataFrame({"snippet": cand[cand.eligible].new_id, "benchmark": cand[cand.eligible].benchmark,
                                  "mean_rating": cand[cand.eligible].mean_rating, "n_ratings": cand[cand.eligible].n_ratings})])
    sc["z_within_study_eligible"] = sc.groupby("benchmark").mean_rating.transform(lambda s: (s - s.mean()) / s.std(ddof=0))
    sc = sc.merge(corr[["human_score_z_within_dataset"]].rename(columns={"human_score_z_within_dataset": "z_within_study_313_corrected"}),
                  left_on="snippet", right_index=True, how="left").sort_values("snippet")
    (OUT / "scoring_ONLY").mkdir(exist_ok=True)
    sc.to_csv(OUT / "scoring_ONLY/java_ratings_eligible.csv", index=False)
    log["eligible_pool"] = {"total": int(len(el)), "new": int(el.is_new.sum()), "by_benchmark": el.groupby(["benchmark", "is_new"]).size().rename("n").reset_index().to_dict("records")}
    log["counts_by_reason"] = tot.set_index("reason").n.to_dict()
    log["new_images_sha256_of_listing"] = sha("".join(f"{r.image_sha256}  {Path(r.image_path).name}\n" for r in cand[cand.eligible].sort_values("new_id").itertuples()).encode())
    (IMG / "SHA256SUMS").write_text("".join(f"{r.image_sha256}  {Path(r.image_path).name}\n" for r in cand[cand.eligible].sort_values("new_id").itertuples()))
    (OUT / "audit_log.json").write_text(json.dumps(log, indent=2) + "\n")
    print(json.dumps(log, indent=2))
    print("J_CANDIDATES_OK" if render_ok else "J_CANDIDATES_STOP_RENDER_NOT_IDENTICAL")

if __name__ == "__main__":
    main()
