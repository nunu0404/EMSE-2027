#!/usr/bin/env python3
"""Compare replayed image calls with the archived RQ1 image records."""
import json, sys
from pathlib import Path
import pandas as pd
sys.dont_write_bytecode = True
E1 = Path(__file__).resolve().parents[1]
PKG = E1.parent / "original_archive"
MODELS = ["qwen", "qwen3", "gemma", "gemma4", "internvl3_5"]
rows, detail = [], []
for m in MODELS:
    path = E1 / f"results/raw/{m}/image_replay.jsonl"
    if not path.exists():
        rows.append({"model_key": m, "status": "not_run"}); continue
    new = pd.read_json(path, lines=True)
    arch = pd.read_json(PKG / f"results/rq1_viability/raw_inference/{m}/raw.jsonl", lines=True)
    arch = arch.rename(columns={"pair_id": "protocol_pair_id"})
    eff_path = PKG / f"results/rq1_viability/raw_inference/{m}/effective_logits.jsonl"
    if eff_path.exists():
        eff = pd.read_json(eff_path, lines=True).rename(columns={"pair_id": "protocol_pair_id"})
        arch = arch.merge(eff[["protocol_pair_id", "order", "effective_margin"]], on=["protocol_pair_id", "order"], validate="one_to_one")
    else:
        arch["effective_margin"] = arch["margin"]
    j = new.merge(arch, on=["protocol_pair_id", "order"], suffixes=("_new", "_arch"), validate="one_to_one")
    assert len(j) == len(new)
    assert (j.snippet_first_new == j.snippet_first_arch).all() and (j.image_first_sha256_new == j.image_first_sha256_arch).all()
    pn = j.parsed_choice_new.where(j.parsed_choice_new.notna(), "NA"); pa = j.parsed_choice_arch.where(j.parsed_choice_arch.notna(), "NA")
    both = j.effective_margin_new.notna() & j.effective_margin_arch.notna()
    d_eff = (j.effective_margin_new - j.effective_margin_arch).abs()[both]
    d_raw = (j.margin_new - j.margin_arch).abs()[both]
    sign = ((j.effective_margin_new > 0) != (j.effective_margin_arch > 0))[both] | ((j.effective_margin_new < 0) != (j.effective_margin_arch < 0))[both]
    rows.append({
        "model_key": m, "status": "run", "calls": len(j), "pairs": j.protocol_pair_id.nunique(),
        "raw_output_identical": int((j.raw_output_new == j.raw_output_arch).sum()),
        "parse_status_identical": int((j.parsed_choice_new.isna() == j.parsed_choice_arch.isna()).sum()),
        "verdict_identical": int((pn == pa).sum()),
        "verdict_agreement_pct": round(100 * (pn == pa).mean(), 2),
        "verdict_token_id_identical": int((j.verdict_token_id_new.fillna(-1) == j.verdict_token_id_arch.fillna(-1)).sum()),
        "margins_compared": int(both.sum()),
        "effective_margin_exact": int((d_eff == 0).sum()),
        "effective_margin_max_abs_dev": float(d_eff.max()) if len(d_eff) else None,
        "effective_margin_mean_abs_dev": float(d_eff.mean()) if len(d_eff) else None,
        "raw_margin_max_abs_dev": float(d_raw.max()) if len(d_raw) else None,
        "margin_sign_changes": int(sign.sum()),
        "replay_torch": None,
    })
    j["model_key"] = m
    detail.append(j[["model_key", "protocol_pair_id", "order", "raw_output_new", "raw_output_arch", "parsed_choice_new", "parsed_choice_arch", "margin_new", "margin_arch", "effective_margin_new", "effective_margin_arch"]])
out = pd.DataFrame(rows).drop(columns=["replay_torch"], errors="ignore")
out.to_csv(E1 / "results/replay_audit.csv", index=False)
if detail:
    pd.concat(detail).to_csv(E1 / "results/replay_audit_calls.csv", index=False)
print(out.T.to_string())
