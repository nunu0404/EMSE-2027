# E14 follow-up: five-judge values for the display tables and diagnostics of unusable answers (CPU only)

No model call. Reads existing outputs of the five-judge display grid (E7), the same-code display runs (E5), the API judges (E13) and E3 inputs. Post hoc and exploratory, like `../20261220_main`. `protocol.md` (R1–R6) was written and hashed before any script (`logs/frozen_before_run.sha256`); amendment 1 corrects the E5 input folder (`logs/amendment_1_before_rerun.sha256`); amendment 2 adds R7–R12 (`logs/amendment_2_before_run.sha256`). Code hashes: `logs/code_*.sha256`; history of the runs in `logs/NOTES.md`. Human reference: `labels_dorn_corrected/` (2,938 grid pairs).

## Analyses
| Id | Content | Output |
|---|---|---|
| R1 | E under Gaussian blur sigma 1, 2, 4 per judge; sigma 4 minus default with interval and Holm p (read from the grid analysis) | `analysis/R1_blur/` |
| R2 | reversals among pairs accepted at both displays, seven single-setting changes | `analysis/R2_joint_reversals/` |
| R3 | reversals of larger type, 60 columns and sigma 4 within pairs accepted at all four displays | `analysis/R3_four_display/` |
| R4 | two-width referral rule: referrals and automatic disagreements per judge | `analysis/R4_referral_policy/` |
| R5 | Gemma4 Java reversals between 80 and 60 columns | `analysis/R5_example/` |
| R6 | E5 answers without a strict verdict (stated identical or not); E13 refusals and format classes | `analysis/R6_unusable/` |
| R7 | larger type versus default per judge (read from the grid analysis) | `analysis/R7_larger_type/` |
| R8 | sample inclusion and unique snippets of every pair sample | `analysis/R8_samples/` |
| R9 | per-order verdicts, human ratings and image hashes of pair u3_0775 | `analysis/R9_fig5/` |
| R10 | classification rules and representative raw responses of the unusable-answer classes | `analysis/R10_examples/` |
| R11 | copies of the E10 and transcription-F1 result tables used by the supplement, with hashes | `analysis/R11_supplement/` |
| R12 | width changes among same-dataset pairs (reproduces the five-judge transition counts first) | `analysis/R12_within_dataset/` |

`code/check.py` recounts R2 and R4 with separately written code.

## Rerun
CPU, from the package root:

```bash
bash E14_cpu_reanalyses/runs/20261221_reduction/code/job.sh         # R1-R6 and the check
bash E14_cpu_reanalyses/runs/20261221_reduction/code/job_extra.sh   # R7-R12
```

R9 also checks and copies four rendered images of the original archive (pair u3_0775), which are not shipped. Without
them it skips that part, says so in its output, keeps the shipped `analysis/R9_fig5/u3_0775_images.csv` and goes on; the
R9 table and R10-R12 are regenerated.
