# Legibility data set (E3 protocol Addendum 5)
Derived from `<REPRO_ROOT>/E2_E6/E3/runs/20261219_gemma4/raw_tess` without any new inference.
- `transcripts_export.jsonl`: full transcript text per image x route x repeat with image id, path and sha256
- `image_level.csv`: status flags, token counts, per-image times, CER, token F1, identifier / operator recovery
  (column suffix `__raw`, `__nofence`, `__nolinenum`; definitions in protocol.md, Addendum 5)
- `summary.csv`: means and medians by repeat, route and language
- `config_snapshot.json`: model revision, prompts, decoding, versions, hashes
Times are per image and repeat (first use in the route); OCR routes have no token counts.
