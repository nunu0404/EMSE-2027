# E22: the source forest applied to transcripts of the code images

CPU only, no model call. E3 lets a judge or an OCR engine transcribe the code image first. This run asks how well a predictor that reads source features does when it gets these transcripts instead of the source. It uses the forest of RQ3a (`RQ3a_source_forest/`) without change. The forest is trained on source features and never on transcripts.

**These values replace the forest values of the E3 folders** (`E2_E6/E3/runs/*/forest*/` and the tables made from them). The E3 forest has the same settings and the same corrected ratings, but it uses the folds of the preliminary study, and it leaves out only the fold of the snippet that is scored. The RQ3a forest has its own folds and leaves out the folds of both snippets of a pair. This run was added after the E3 values were known; its definitions were fixed before any new value was computed (`protocol.md`).

## Result

Accuracy (%) on the 883 pairs of E3, mean of the three languages, 95% intervals; transcripts of repeat 1.

| Input of the forest | Earlier E3 forest | Final forest | Final forest, difference from source |
|---|---|---|---|
| Source | 71.1 | 69.5 [63.5, 75.1] | |
| Transcript by Qwen2.5-VL-7B | 66.9 | 66.8 [60.8, 72.5] | −2.6 [−7.5, 2.2] |
| Transcript by Gemma4-12B | 65.4 | 65.7 [59.6, 71.6] | −3.8 [−9.5, 1.8] |
| Transcript by Qwen3-VL-8B | 64.9 | 66.6 [60.7, 72.2] | −2.9 [−7.7, 1.8] |
| Tesseract | 62.1 | 62.3 [56.3, 68.2] | −7.2 [−13.8, −0.6] |
| EasyOCR with preprocessing | 59.1 | 57.5 [51.4, 63.5] | −12.0 [−19.3, −4.5] |
| EasyOCR | 55.0 | 56.3 [49.9, 62.6] | −13.1 [−20.6, −5.6] |
| RapidOCR | 54.3 | 57.1 [50.6, 63.3] | −12.4 [−19.8, −5.0] |

RapidOCR returned no text for some images, so 37 of the 883 pairs could not be scored; they count as wrong. Repeats 1 to 3 give the same result for every pair, except repeat 3 of Qwen3-VL-8B (20 of the 883 pairs differ).

## Files

| Path | Content |
|---|---|
| `protocol.md` | definitions |
| `code/transcript_forest.py` | fits the 45 models, extracts features from the transcripts, scores the pairs |
| `code/check.py` | fits the earlier E3 forest again (its stored scores must come out) and scores the final forest a second time in another way |
| `code/run_all.sh` | runs both |
| `analysis/accuracy.csv` | accuracy by input, language and feature variant, with intervals and paired differences from the source |
| `analysis/pair_correctness.csv` | 1 = the forest chose the snippet that people preferred, one column per input and feature variant |
| `analysis/earlier_and_final.csv` | both forests side by side (transcripts) |
| `logs/` | output of both scripts |

Column `route`: `source`, `self` (transcript by the judge in column `judge`), `tess` (Tesseract), `easy` and `easy_pre` (EasyOCR without and with preprocessing), `rapid` (RapidOCR). Column `features`: `archived_call` is the main variant and calls the feature extractor as in E3, without the language; `language_aware` passes the language.

Intervals: 95% percentile bootstrap over source groups within language, 10,000 draws, seed 20261216 (`E2_E6/common/stats.py`), the same draws for all inputs. They condition on the fitted forests.

## Rerun

From the package root (CPU, two minutes, after `bash benchmarks/fetch_benchmarks.sh`):

```bash
bash E22_transcript_forest/runs/20261222_main/code/run_all.sh     # E22_RUN_ALL_OK
```
