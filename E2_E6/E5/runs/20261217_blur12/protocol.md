# E5 addition — Gaussian blur sigma 1 and sigma 2 (frozen 2026-12-17 before any call)
Added by the authors after the E5 main run was complete. The main run and its files are not changed.

- Sources: the same 300 sources as the E5 main run (`E5/jobs.csv`, rows of factor `gaussian_sigma_4`).
- Displays: baseline = `images/rq2_rendering_grid/monokai_dark__fs20__wrap80__lnon/<id>.png` (as in the main run);
  changed = `images/rq2_perturbation/gaussian_sigma_1/<id>.png` and `.../gaussian_sigma_2/<id>.png`. These are the
  package's own renderings (same renderer, font, theme, width and line numbers as sigma 4); nothing is re-rendered.
  Every file is verified against the sha256 in `data/render_metadata/perturbation_render_metadata.csv` /
  `grid_render_metadata.csv`.
- Models: Qwen2.5-VL-7B and Gemma4-12B, same revisions, runner, decoding (BF16, greedy, batch 1, seed 42,
  max_new_tokens 24), unmodified P0, original image layout, both presentation orders, no retry.
- Calls: 300 x 2 sigma levels x 2 orders x 2 models = 2,400. Device: 48 GB Slurm slice (`--vram 40`), as the main run.
- Reused, not re-run: the baseline-vs-sigma-4 calls of the main run (`../20261216_main/raw/`), 1,200 calls.
- Reported per model and blur level (1, 2, 4), pooled and per language, strict parser (lenient alongside):
  baseline-consistent rate ("original preferred" in both orders), changed-consistent rate, order-discordant rate,
  parse-failure rate, net baseline preference; differences between blur levels on the same sources
  (2 − 1, 4 − 2, 4 − 1). Intervals: paired source-cluster bootstrap, seed 20261216, 10,000 replicates, 95% percentile,
  equal-weight mean over languages.
- Post hoc addition; outside the pre-specified Holm family of the main run. Blur-level differences are reported
  with Holm adjustment within model (3 tests) for the net baseline preference.
