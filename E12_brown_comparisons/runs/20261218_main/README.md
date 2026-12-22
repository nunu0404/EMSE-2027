# E12: agreement with individual comparative judgements (Brown et al.)

This run measures how often a model picks the same Java method as the participant did in the 800 public comparative judgements of Brown et al. (OSF project cyudn). The judgements come from 20 participants, 40 each, over 80 methods from the Menagerie dataset. Qwen2.5-VL-7B-Instruct and InternVL3.5-8B see each pair as two images (RQ1 main rendering, prompt P0) in both orders, XY and YX. That gives 800 pairs x 2 orders x 2 models = 3,200 calls, all with greedy decoding and seed 42. The design and outcomes are set in `protocol.md`, which was frozen before the first call (hashes in `logs/frozen_before_run.sha256`). The protocol has no amendments.

## Files

| Path | Content |
|---|---|
| `protocol.md` | frozen protocol |
| `code/comparisons.py` | downloads the OSF CSVs (SHA-256 pinned), links methods to their source and writes the blinded inputs and held-out choices |
| `code/e12_render.py`, `code/render_job.sh` | renderer check against the RQ1 images (`audit/rq1_rerender_check.csv`) and rendering of the 80 methods |
| `code/e12_prepare.py`, `calls/` | the 1,600 calls per model and their fingerprints (`calls/frozen.json`) |
| `code/infer_job.sh`, `code/e12_throughput.py`, `code/e12_freeze.py` | model calls, a 40-call throughput pilot (`logs/throughput.json`) and the freeze (`raw/FROZEN.json`) |
| `raw/` | model outputs and manifests, one pair of files per model |
| `code/e12_analyze.py`, `code/e12_independent_check.py` | analysis, plus a separate pandas reimplementation that checks every number |
| `analysis/` | per-call and summary tables, ranges over the participants and over the leave-one-method-out recomputations, plus `validation.log` and `independent_check.log` |

The OSF decision files have no licence, so they are not shipped. `comparisons.py --prepare` downloads them into `private-cache/` and writes `code.json`, `pairs.csv` and `heldout.csv` there. `blinded_inputs/` holds copies of `code.json` and `pairs.csv`, which are the only inputs to rendering and to the calls. The analysis reads `heldout.csv` only after `raw/FROZEN.json` matches the raw files. For the same reason three result tables are not shipped: `analysis/pair_outcomes.csv`, `analysis/per_participant.csv` and `analysis/leave_one_method_out.csv`. Together with the shipped model choices, the last one is enough to compute the participants' individual choices. The analysis writes all three again; their ranges are in `per_participant_spread.csv` and `leave_one_method_out_range.csv`.

## Rerun

Run these from the package root (pandas, see `requirements-analysis.txt`). The first command needs network access to osf.io.

```bash
R=E12_brown_comparisons/runs/20261218_main
python3 -I $R/code/comparisons.py $R/private-cache --prepare
mkdir -p $R/blinded_inputs && cp $R/private-cache/code.json $R/private-cache/pairs.csv $R/blinded_inputs/
python3 $R/code/e12_analyze.py && python3 $R/code/e12_independent_check.py
```

On success the two scripts print `E12_ANALYZE_OK` and `INDEPENDENT_CHECK_OK`.

Model calls (GPU): `bash $R/code/render_job.sh`, then `python3 $R/code/e12_prepare.py`, then `bash $R/code/infer_job.sh`. They end with `RENDER_JOB_OK` and `E12_INFER_OK`. Rendering uses the renderer of the original archive. The calls need the rendered images (`images/`), which are not shipped. Move the shipped `raw/` aside before a new run, because `infer_job.sh` skips calls that are already present.

## Notes

- `code/analyze_job.sh` runs `e12_freeze.py` first. That step fails on the shipped calls file, because its image paths were made package-relative and its hash changed (`HASH_LIST_CHANGES.csv`). Use the commands above instead.
- X is the method key that sorts first alphabetically. The left/right position each participant saw cannot be recovered.
- Participants judged PDFs, while the models see the RQ1 images.
- The optional B-first condition in `protocol.md` was not run.
