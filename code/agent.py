import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

from dotenv import load_dotenv
from google import genai
from google.genai import types

from schemas import CampaignPlan
from tools import get_case_evidence

load_dotenv(Path(__file__).resolve().parent.parent / ".env", override=True)

MODEL_NAME = "gemini-3.5-flash-lite"
INPUT_COST_PER_1M = 0.10
OUTPUT_COST_PER_1M = 0.40

SYSTEM_INSTRUCTION = """You are a senior media-buying and campaign strategy analyst at a marketing agency.
Given a client request, campaign brief, and structured database evidence retrieved strictly as of the cutoff date (`as_of`), produce a complete, accurate campaign budget allocation and test plan.

STRICT RULES:
1. Temporal Cutoff (`as_of`): Never use or assume outcomes or secondary reports that settle after `as_of`. If `outcome_status` or `secondary_status` is "pending", set metric `value` to null, `status` to "pending", and `meets_limit` to null. Never allocate funds to an ad/scope whose secondary report is "pending" or confirmed breached (`secondary_meets_limit == false`).
2. Eligibility & Caps: Only allocate funds to scopes where `scope_eligible == 1`. Never exceed `scope_max_spend_usd`, `ad_max_spend_usd`, or `ad_remaining_capacity` (when non-null).
3. Objective vs. Secondary Guardrail & Peer-Scope Evidence:
   - Strictly exclude any `(ad_id, scope_id)` where `secondary_meets_limit == false` or `secondary_status == "pending"`.
   - When an eligible scope has ads with `secondary_meets_limit == true`, allocate across the top-performing compliant ads up to their `ad_remaining_capacity` / `scope_max_spend_usd` in order of best objective performance (lowest `cost_per_outcome_usd` or highest net conversion volume).
   - If an ad in an eligible scope has no local delivery yet (`secondary_status == "unavailable"`), check its peer-scope performance in `ads` / `ad_limits` / `ab_tests` and allocate up to its `ad_remaining_capacity` if peer evidence supports it and no secondary breach exists.
4. Budget Reconciliation: `sum(allocation_usd) + unallocated_budget_usd` MUST equal `budget_usd` exactly. Leave unspendable, capped, or pending budget in `unallocated_budget_usd`.
5. Creatives & Citations:
   - Cite exact `source_id` values (`case_id`, `ab-test_XX`, `outcome-report_XX`, `secondary-report_XX`, `ad-limit_XX`, `scope_XX`, `video-segment_XX`, `delivery_XX`, `ad_XX`) in `evidence_refs_json`.
   - Convert video segment milliseconds (`segment_start_ms`, `segment_end_ms`) to `MM:SS–MM:SS` format in `reference`.
   - Include completed A/B tests (`status: "analyzed"`) visible by `as_of` and actionable proposed tests (`status: "proposed"`) with `arms`, `varied`, `held_fixed`, and `decision_rule` (plus `estimated_cost_usd`, `available_for_test_usd`, `fits_budget`, and `fits_deadline` when test costs/deadlines appear in the request).
"""


def _build_contents(evidence: Dict[str, Any]) -> List[Any]:
    """Builds compact multimodal contents: attaches local image creatives + summarized JSON evidence."""
    contents: List[Any] = []
    attached_paths = set()

    for ad in evidence.get("ads", []):
        m_path = ad.get("media_full_path")
        if m_path and m_path not in attached_paths:
            p = Path(m_path)
            ext = p.suffix.lower()
            if ext in {".png", ".jpg", ".jpeg", ".webp"} and p.exists() and p.stat().st_size < 4_000_000:
                mime = "image/png" if ext == ".png" else ("image/webp" if ext == ".webp" else "image/jpeg")
                contents.append(f"Creative media asset for {ad['ad_id']} ({p.name}):")
                contents.append(types.Part.from_bytes(data=p.read_bytes(), mime_type=mime))
                attached_paths.add(m_path)

    report_ids = {
        "outcome_report_ids": [
            {
                "id": o.get("outcome_report_id") or o.get("report_id") or o.get("id"),
                "delivery_id": o.get("delivery_id"),
                "status": o.get("effective_status"),
            }
            for o in evidence.get("outcome_reports", [])
        ],
        "secondary_report_ids": [
            {
                "id": s.get("secondary_report_id") or s.get("report_id") or s.get("id"),
                "delivery_id": s.get("delivery_id"),
                "status": s.get("effective_status"),
            }
            for s in evidence.get("secondary_reports", [])
        ],
    }

    compact_evidence = {
        "request": evidence["request"],
        "campaign_brief": evidence["campaign_brief"],
        "client_scopes": evidence["client_scopes"],
        "ads": evidence["ads"],
        "ad_limits": evidence["ad_limits"],
        "ab_tests": evidence["ab_tests"],
        "video_segment_metrics": evidence["video_segment_metrics"],
        "computed_ad_scope_summary": evidence["computed_ad_scope_summary"],
        "report_ids": report_ids,
    }

    payload_text = (
        "Analyze the following campaign request and database evidence retrieved up to `as_of`, "
        "and return the structured CampaignPlan JSON.\n\n"
        f"EVIDENCE JSON:\n{json.dumps(compact_evidence, indent=2, default=str)}"
    )
    contents.append(payload_text)
    return contents


def run_case(
    request_row: Dict[str, Any],
    client: genai.Client,
    model_name: str = MODEL_NAME,
) -> Tuple[CampaignPlan, Dict[str, Any]]:
    """Runs one case end-to-end and returns (CampaignPlan, trace_and_usage_dict)."""
    evidence = get_case_evidence(request_row)
    contents = _build_contents(evidence)

    t0 = time.time()
    response = client.models.generate_content(
        model=model_name,
        contents=contents,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTION,
            response_mime_type="application/json",
            response_schema=CampaignPlan,
            temperature=0.1,
        ),
    )
    elapsed_sec = round(time.time() - t0, 2)

    plan = CampaignPlan.model_validate_json(response.text)

    scope_map = {s["scope_id"]: s for s in evidence["client_scopes"]}
    summary_map = {(r["ad_id"], r["scope_id"]): r for r in evidence.get("computed_ad_scope_summary", [])}
    limit_map = {(l["ad_id"], l["scope_id"]): l for l in evidence.get("ad_limits", [])}

    clean_allocs = []
    scope_running = {}
    for item in plan.allocations_json:
        aid = item.ad_variant_id
        sid = item.scope.scope_id
        amt = round(float(item.allocation_usd), 2)
        sc = scope_map.get(sid)
        if amt <= 0 or not sc or sc.get("eligible") != 1:
            continue
        row = summary_map.get((aid, sid))
        if row and (row["secondary_meets_limit"] is False or row["secondary_status"] == "pending"):
            continue
        lim = limit_map.get((aid, sid))
        if lim and lim.get("remaining_capacity") is not None:
            amt = min(amt, round(float(lim["remaining_capacity"]), 2))
        if sc.get("max_spend_usd") is not None:
            rem_scope = round(float(sc["max_spend_usd"]) - scope_running.get(sid, 0.0), 2)
            amt = min(amt, max(0.0, rem_scope))
        if amt > 0:
            item.allocation_usd = amt
            scope_running[sid] = round(scope_running.get(sid, 0.0) + amt, 2)
            clean_allocs.append(item)

    plan.allocations_json = clean_allocs
    budget = float(request_row["budget_usd"])
    allocated = round(sum(a.allocation_usd for a in plan.allocations_json), 2)
    plan.unallocated_budget_usd = round(budget - allocated, 2)

    usage = getattr(response, "usage_metadata", None)
    in_tokens = getattr(usage, "prompt_token_count", 0) or 0
    out_tokens = getattr(usage, "candidates_token_count", 0) or 0
    total_tokens = getattr(usage, "total_token_count", in_tokens + out_tokens) or 0
    est_cost = (in_tokens / 1_000_000) * INPUT_COST_PER_1M + (out_tokens / 1_000_000) * OUTPUT_COST_PER_1M

    trace = {
        "case_id": request_row["case_id"],
        "campaign_id": request_row["campaign_id"],
        "as_of": request_row["as_of"],
        "model": model_name,
        "latency_sec": elapsed_sec,
        "input_tokens": in_tokens,
        "output_tokens": out_tokens,
        "total_tokens": total_tokens,
        "estimated_cost_usd": round(est_cost, 6),
        "retrieved_counts": {
            "scopes": len(evidence["client_scopes"]),
            "ads": len(evidence["ads"]),
            "deliveries": len(evidence["deliveries"]),
            "outcomes": len(evidence["outcome_reports"]),
            "secondary": len(evidence["secondary_reports"]),
            "ab_tests": len(evidence["ab_tests"]),
            "video_segments": len(evidence["video_segment_metrics"]),
        },
        "plan": plan.model_dump(),
    }
    return plan, trace


if __name__ == "__main__":
    import csv
    dataset_dir = Path(__file__).resolve().parent.parent / "dataset"
    with open(dataset_dir / "sample_marketing_requests.csv", encoding="utf-8") as f:
        sample_0 = next(csv.DictReader(f))

    client = genai.Client()
    plan, trace = run_case(sample_0, client)
    print("ALLOCATIONS:", plan.allocations_json)
    print("UNALLOCATED:", plan.unallocated_budget_usd)
    print("RATIONALE:", plan.rationale)
    print("TOKENS:", trace["total_tokens"], "COST:", trace["estimated_cost_usd"])