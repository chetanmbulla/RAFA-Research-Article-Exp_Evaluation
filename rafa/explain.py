"""Explainability Agent and Generative Case-Summary Agent.

Explanations are TreeSHAP feature attributions from the supervised agent. They
describe the model's output, not causes of fraud. The case-summary agent may
only restate facts present in the structured evidence record; any summary that
mentions a number or feature not in the record is rejected and the structured
evidence is kept instead.
"""
from __future__ import annotations

import json
import os
import re

import numpy as np
import pandas as pd


def global_importance(contribs: np.ndarray, features: list[str], top: int = 20) -> pd.DataFrame:
    imp = np.abs(contribs[:, :-1]).mean(0)
    df = pd.DataFrame({"feature": features, "mean_abs_shap": imp})
    return df.sort_values("mean_abs_shap", ascending=False).head(top).reset_index(drop=True)


def evidence_records(rows: pd.DataFrame, contribs, features, agent_out: dict, fused: dict,
                     versions: dict, k: int = 5) -> list[dict]:
    recs = []
    for pos, (idx, row) in enumerate(rows.iterrows()):
        rec = {"case_id": int(idx), "time": float(row["_time"]),
               "amount": round(float(row["_amount"]), 2),
               "risk_category": fused["category"][pos],
               "fused_risk": round(float(fused["z"][pos]), 4),
               "agent_disagreement": round(float(fused["V"][pos]), 4),
               "agents": {name: {"calibrated_score": None if np.isnan(v["q"][pos]) else round(float(v["q"][pos]), 4),
                                 "usable": bool(v["m"][pos])} for name, v in agent_out.items()},
               "versions": versions}
        if contribs is not None:
            c = contribs[pos, :-1]
            order = np.argsort(c)
            rec["top_risk_increasing"] = [{"feature": features[i], "shap": round(float(c[i]), 4)}
                                          for i in order[::-1][:k] if c[i] > 0]
            rec["top_risk_decreasing"] = [{"feature": features[i], "shap": round(float(c[i]), 4)}
                                          for i in order[:k] if c[i] < 0]
        recs.append(rec)
    return recs


def template_summary(rec: dict) -> str:
    """Deterministic baseline summary built only from the evidence record."""
    inc = ", ".join(f"{d['feature']} ({d['shap']})" for d in rec.get("top_risk_increasing", [])[:3])
    parts = [f"Case {rec['case_id']} is rated {rec['risk_category']} with fused risk "
             f"{rec['fused_risk']} for an amount of {rec['amount']}."]
    if inc:
        parts.append(f"Main risk-increasing factors: {inc}.")
    parts.append(f"Agent disagreement is {rec['agent_disagreement']}.")
    return " ".join(parts)


def _record_tokens(rec: dict) -> tuple[set, set]:
    text = json.dumps(rec)
    nums = {float(x) for x in re.findall(r"-?\d+\.?\d*", text)}
    feats = {d["feature"] for key in ("top_risk_increasing", "top_risk_decreasing")
             for d in rec.get(key, [])}
    return nums, feats


def validate_summary(summary: str, rec: dict, all_features: list[str]) -> dict:
    """Reject summaries that state numbers or features absent from the evidence."""
    nums, feats = _record_tokens(rec)
    stated = [float(x) for x in re.findall(r"-?\d+\.?\d*", summary)]
    bad_nums = [x for x in stated if not any(abs(x - n) <= 1e-4 * max(1, abs(n)) for n in nums)]
    named = {f for f in all_features if re.search(rf"\b{re.escape(f)}\b", summary)}
    record_fields = set(re.findall(r'"(\w+)":', json.dumps(rec)))
    bad_feats = sorted(named - feats - record_fields)
    return {"valid": not bad_nums and not bad_feats, "unsupported_numbers": bad_nums,
            "unsupported_features": bad_feats}


def llm_summary(rec: dict, model: str) -> str:
    """Optional: LLM summary restricted to the evidence record.
    Requires `pip install anthropic` and ANTHROPIC_API_KEY."""
    import anthropic  # noqa: imported only when enabled
    client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
    prompt = ("Write a 2-3 sentence case summary for a bank fraud investigator using ONLY the "
              "facts in this JSON evidence record. Do not add numbers, features, causes or "
              "recommendations that are not in the record. Do not state that fraud occurred.\n\n"
              + json.dumps(rec))
    msg = client.messages.create(model=model, max_tokens=300,
                                 messages=[{"role": "user", "content": prompt}])
    return "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")
