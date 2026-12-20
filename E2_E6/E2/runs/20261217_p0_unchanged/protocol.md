# E2, unmodified-prompt condition (frozen 2026-12-17 before any call)

**Why.** The main E2 run (`../20261216_main`) appends one sentence to the judging prompt
("Choose the label printed before the preferred snippet. Labels may appear in either order."). That sentence
changed model behaviour (e.g. Qwen2.5-VL with images), so the main run cannot be mapped onto the paper's
numbers. This condition repeats the same design with the paper's prompt P0 **unchanged**; the only manipulation
relative to the paper is which letter is printed before which snippet. It was added after the main E2 results
were known and is reported as a second, separately labelled condition, not as a replacement.

- Sample, cells, models, decoding, parsing, estimands, bootstrap and Holm family (image − source of the position
  and label effect, 5 models × 2 = 10 tests, within this condition) are exactly those of the main E2 protocol.
  Same `jobs.csv`; 7,200 calls per model; models qwen, gemma4, qwen3, gemma, internvl3_5 (all five planned from
  the start for this condition).
- Image calls: paper layout — P0, `Code <L> image:`, image, `Code <L> image:`, image. With first label A this is
  the paper's call.
- Source calls: the frozen E1 text template (P0 head, `Code <L>:` fenced code twice, P0 output instruction).
  With first label A the prompt is string-identical to the E1 text prompt (verified for all 1,800 such calls).
- Known limitation, accepted by design: P0 does not say what "A" refers to when the labels are printed in
  reverse order. A verdict is mapped to the snippet that carries the chosen letter. If a model instead answers by
  position ("A" = first), this appears as a label effect of the corresponding sign; the comparison with the main
  E2 run (explicit instruction) is the check on that reading and is reported descriptively.
- Checks: label sequence and image order received by each model, pixels independent of labelling, label
  position audit as in the main run; replication check of the first-label-A cells against E1 records made on
  the same GPU size (image re-run and text), reported, not used for tuning.
- Device: 48 GB slices through Slurm, as in the main run.
