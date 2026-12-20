# E12 protocol — agreement with individual comparative judgements (Brown et al.)

Frozen 2026-12-18, before any model call.

## Question and estimand
How often does a model choose the method that the participant chose, in the 800 public
comparative judgements of "Investigating Comparative Judgement for Grading Readability of
Programming Assignments" (OSF `cyudn`)? Each pair has exactly one human vote, so the target is
agreement with an observed individual choice. It is not grade prediction, not agreement with a
human consensus, and there are no repeated human judgements of the same input.

## Data and terms of use (checked 2026-12-18)
- OSF `cyudn` (public project; no licence set on the node, `node_license: null`). Its `cj-analysis`
  folder supplies `anon-decisions.csv`, `anon-hint-ranking.csv`, `chosen_methods.csv`. The README
  says the decisions are anonymised and the raw, non-anonymous data were not released.
- The method source code comes from the Menagerie dataset (OSF `q8jbt`, "Menagerie: A Dataset of
  Graded Programming Assignments"), licence CC BY 4.0.
- Consequence: the files are used for this analysis only. The decision files are not redistributed
  in any package; the package keeps the download script with SHA-256 pins. Nothing (source, data,
  personal information) is sent to an external service; models run locally.

## Preparation (done, `logs/prepare.log`)
`python3 -I code/comparisons.py private-cache --prepare` downloaded the three CSVs; all three
SHA-256 fingerprints matched. 20 participants x 40 decisions, 800 unique unordered pairs, 80
methods with 19-22 appearances. Methods were linked by QRCode and submission number. Outputs:
`code.json` (80 methods), `pairs.csv` (pair, X, Y), `heldout.csv` (pair, winner, judge).

Blinding: only `blinded_inputs/code.json` and `blinded_inputs/pairs.csv` (read-only copies) are
used for rendering and calls. `private-cache/heldout.csv` and the original CSVs are read only by the
evaluation script, and only after `raw/FROZEN.json` exists and its hashes match the raw files.

Input checks on `code.json` (before rendering): 80 non-empty methods, every pair id present, no
e-mail address, `@author`, student-number pattern or "written by / name:" text; one URL
(a StackOverflow reference in a comment of M057, not personal); braces and parentheses balanced
outside strings and comments in all 80; every method ends with `}`; all use CRLF (normalised by the
renderer); 3 contain tabs (expanded to 4); 53 have a line longer than 80 characters (soft-wrapped,
no characters dropped).

X and Y: X is the alphabetically smaller method key; it is a reproducible order, not the left/right
position the participant saw, which cannot be recovered.

## Display (differs from the original study)
Participants judged PDFs made with Pandoc/XeLaTeX on the No More Marking platform. The models see
the paper's RQ1 main images instead: token-preserving renderer
`original_archive/code/01_rendering/token_preserving_renderer.py` (sha256 a10adafe…), DejaVu Sans Mono, Monokai
dark, 20 px, wrap 80, line numbers, tab 4, padding 10, line gap 6, lexer `java`. Check: re-rendering
all 552 RQ1 snippets with these settings reproduced the archived RQ1 PNGs byte for byte (552/552,
`audit/rq1_rerender_check.csv`). The 80 methods: width 1028 px, height 398-1028 px,
`images/images.csv`.

## Models and calls
- Qwen2.5-VL-7B-Instruct @ cc594898… and InternVL3.5-8B-HF @ 741a7d03… (the paper's pinned
  revisions, via the shared runner `E2_E6/common/run_job.sh` -> `run_calls.py` -> `core.py`, which
  imports the original RQ1 adapters hash-pinned through the E1 runner).
- Prompt: P0 (sha256 1eb486ba…) with `language=java`, unchanged.
- Layout (RQ1 image route, label A first): `[P0] ["Code A image:"] [A] ["Code B image:"] [B]`.
- Orders: XY (A = X, B = Y) and YX (A = Y, B = X). 800 pairs x 2 orders x 2 models = 3,200 calls.
  The optional B-first condition (another 3,200 calls) is not run.
- Decoding: BF16, greedy, batch 1, seed 42, `max_new_tokens=24`, no truncation, one call per
  conversation, no re-asking.
- Recorded per call: model, revision, pair, order, label mapping (A_method, B_method), raw response,
  raw and effective A/B verdict-token logits, strict and lenient parse, input/pixel hashes,
  latency.
- Hardware: one Slurm job on a 48 GB slice, both models in the same job.
  The job logs the GPU name; `e12_freeze.py` refuses to freeze if sessions ran on different GPU
  models.
- Throughput pilot: the calls file lists pairs in `pairs.csv` order, XY then YX, so the first 40
  calls are 20 pairs x 2 orders. Each model runs these 40 first (`LIMIT=40`);
  `logs/throughput.json` records latency and the projected remaining time. The pilot calls are the
  first calls of the main run (no re-run, no decision depends on their outputs).
- E7 and E9 are not stopped. The E12 job waits for one of the two Slurm GPU slots available to the authors.

## Parsing
Primary: strict — after stripping whitespace the response is exactly `FINAL_VERDICT: A` or
`FINAL_VERDICT: B`. Sensitivity: the original lenient parser. A response that fails is a parse
failure; it is never re-asked.

## Outcomes (per model; strict primary, lenient reported alongside)
Per pair, with verdicts v_XY and v_YX:
- parse failure: at least one of the two calls is unparsed;
- AA: both calls answer A (different methods chosen; first-position preference);
- BB: both calls answer B;
- same method: the two calls choose the same method (XY:A or YX:B -> X; XY:B or YX:A -> Y).
Check: AA + BB + same method + parse failure = 800.

Reported with numerator and denominator, missing data shown:
1. acceptance rate = same-method pairs / 800;
2. agreed acceptances = same-method pairs whose method is the participant's choice / 800;
3. agreement among accepted pairs = agreed acceptances / same-method pairs;
4. two-direction score mean: m = (margin_XY - margin_YX) / 2 where margin = effective logit A -
   effective logit B, so m > 0 favours X. Available when both calls have verdict-token logits.
   Reported as agreement among pairs with m != 0 (ties and unavailable pairs counted and shown) and
   as agreements / 800.

Dependence: the 800 decisions come from 20 participants (40 each) and 80 methods (19-22 pairs
each); they are not independent trials. No binomial interval or test is computed. Reported instead:
- per participant (20 rows): all four outcomes with denominators, and min/median/max;
- leave one method out (80 recomputations, dropping every pair that contains that method): the
  min-max range of each outcome.
No result is called better or worse than chance.

## Verification
- `e12_freeze.py`: 1,600 rows per model, every call_id exactly once, calls hash unchanged, one GPU
  model; writes `raw/FROZEN.json`.
- `e12_analyze.py` checks FROZEN.json before reading heldout.csv and asserts the 800-sum per model
  and parser.
- `e12_independent_check.py`: separate implementation from the raw JSONL and the original CSVs
  (winner re-derived by re-running the preparation into a scratch folder and comparing
  `code.json`, `pairs.csv`, `heldout.csv` byte for byte); compares every reported number.

## Outputs
`analysis/`: per-call export, per-pair outcomes, summary, per-participant, leave-one-method-out,
validation log; `logs/`: job logs, throughput; `report/`: methods/results/limitations text.
