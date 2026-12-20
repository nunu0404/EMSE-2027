# Input-pipeline audit: what each model pipeline receives

This probe checks whether each judging pipeline passes the whole code image to the model. It loads the image processor of each model at its pinned revision, calls it as the judging adapter does (default arguments) on the 552 RQ2 baseline images, and records the pixel tensor. No model is called and no GPU is used. For each image, a strip of 6 % of the width or height at one edge is colour-inverted, one edge at a time; if the processor output does not change, that edge never reaches the model. There is no separate protocol: `code/probe_inputs.py` defines the method, and the table `M` at its top lists the model ids and pinned revisions.

Model keys: `qwen` (Qwen2.5-VL-7B), `qwen3` (Qwen3-VL-8B), `gemma` (Gemma-3-12B), `gemma4` (Gemma-4-12B), `internvl3_5` (InternVL3.5-8B, HF), `internvl3` (InternVL3-8B with the processor of the original repository, as in the adapter of the original archive runs), `ministral` (Ministral-3-8B), `phi` (Phi-4-multimodal).

## Files

| Path | Content |
|---|---|
| `code/probe_inputs.py` | the probe |
| `code/probe_job.sh` | environment and model order of the shipped run |
| `out/<model>.per_image.csv` | one row per image: language, size, tensor name and shape, patch or tile counts where the processor returns them, `sees_<edge>_edge` for the four edges |
| `out/<model>.image_processor_config.json` | processor settings as loaded |
| `out/summary.csv` | one row per model, computed from the per-image files |
| `out/ministral.FAILED.txt`, `out/phi.FAILED.txt` | load errors of the two models without output |

## Rerun

From the package root, on CPU:

```
HF_HUB_OFFLINE=1 python input_pipeline_audit/code/probe_inputs.py qwen qwen3 gemma internvl3_5 internvl3 ministral phi
HF_HUB_OFFLINE=1 python input_pipeline_audit/code/probe_inputs.py gemma4
```

The script prints `DONE <model> ...` for each model and `PROBE_END` at the end. A model whose processor cannot be loaded prints `FAILED <model>` and writes `out/<model>.FAILED.txt`. The probe needs the processor files of each pinned revision in the local Hugging Face cache, including the remote code for the models that load with `trust_remote_code`. It also needs the rendered RQ2 baseline images and their render metadata from the original archive. These are not shipped because they show benchmark code. The shipped run used transformers 5.9.0 for all models except `gemma4`, which needs transformers 5.16.1.

## Notes

- `ministral` and `phi` have no output because the processor files of their pinned revisions could not be loaded (see the `.FAILED.txt` files).
- No script in `code/` writes `out/summary.csv`. It summarises the per-image files.
