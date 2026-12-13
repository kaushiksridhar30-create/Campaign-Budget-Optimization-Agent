import json
from pathlib import Path
from typing import Any, Dict, List


def evaluate_case(request_row: Dict[str, Any], evidence: Dict[str, Any], trace: Dict[str, Any]) -> Dict[str, Any]:
    plan = trace["plan"]
    budget = float(request_row["budget_usd"])
    allocs = plan["allocations_json"]
    unalloc = float(plan["unallocated_budget_usd"])
    issues: List[str] = []

    # 1. Budget reconciliation
    total_alloc = round(sum(a["allocation_usd"] for a in allocs), 2)
    if abs((total_alloc + unalloc) - budget) > 0.01:
        issues.append(f"Budget mismatch: {total_alloc} + {unalloc} != {budget}")

    # 2. Scope eligibility & secondary limit compliance
    scope_map = {s["scope_id"]: s for s in evidence["client_scopes"]}
    summary_map = {(r["ad_id"], r["scope_id"]): r for r in evidence.get("computed_ad_scope_summary", [])}

    for a in allocs:
        aid = a["ad_variant_id"]
        sid = a["scope"]["scope_id"]
        amt = float(a["allocation_usd"])
        if amt <= 0:
            continue
        sc = scope_map.get(sid)
        if not sc or sc.get("eligible") != 1:
            issues.append(f"Ineligible scope funded: {sid}")
        if sc and sc.get("max_spend_usd") is not None and amt > float(sc["max_spend_usd"]) + 0.01:
            issues.append(f"Scope cap exceeded on {sid}: {amt} > {sc['max_spend_usd']}")
        row = summary_map.get((aid, sid))
        if row and row["secondary_meets_limit"] is False:
            issues.append(f"Secondary guardrail violated: {aid} in {sid} ({row['secondary_rate_pct']}%)")

    # 3. Evidence citations check
    if not plan.get("evidence_refs_json"):
        issues.append("Missing evidence_refs_json citations")

    verdict = "PASS" if not issues else "FAIL"
    return {
        "case_id": request_row["case_id"],
        "verdict": verdict,
        "issues": issues,
        "allocated_usd": total_alloc,
        "unallocated_budget_usd": unalloc,
    }


def write_reports(eval_results: List[Dict[str, Any]], traces: List[Dict[str, Any]], eval_dir: Path) -> None:
    eval_dir.mkdir(parents=True, exist_ok=True)
    passed = sum(1 for r in eval_results if r["verdict"] == "PASS")
    total = len(eval_results)

    lines = [
        "# Campaign Agent Evaluation Report",
        "",
        f"- **Total Evaluated Cases:** {total}",
        f"- **Passed:** {passed} ({round((passed / max(total, 1)) * 100, 2)}%)",
        f"- **Failed:** {total - passed}",
        "",
        "## Per-Case Verdicts",
        "",
        "| Case ID | Verdict | Allocated (USD) | Unallocated (USD) | Notes |",
        "| --- | --- | --- | --- | --- |",
    ]
    for r in eval_results:
        notes = "All checks passed" if not r["issues"] else "; ".join(r["issues"])
        lines.append(f"| {r['case_id']} | {r['verdict']} | {r['allocated_usd']} | {r['unallocated_budget_usd']} | {notes} |")

    (eval_dir / "evaluation.md").write_text("\n".join(lines), encoding="utf-8")

    # Usage report
    total_calls = len(traces)
    total_in = sum(t["input_tokens"] for t in traces)
    total_out = sum(t["output_tokens"] for t in traces)
    total_tok = sum(t["total_tokens"] for t in traces)
    total_cost = round(sum(t["estimated_cost_usd"] for t in traces), 4)
    avg_tok = round(total_tok / max(total_calls, 1), 1)
    avg_cost = round(total_cost / max(total_calls, 1), 6)

    usage_lines = [
        "# Token Usage and Cost Report",
        "",
        "- **Provider:** Google Gemini API (`google-genai`)",
        f"- **Model:** `{traces[0]['model'] if traces else 'gemini-3.5-flash-lite'}`",
        f"- **Total Requests / Model Calls:** {total_calls}",
        f"- **Total Input Tokens:** {total_in:,}",
        f"- **Total Output Tokens:** {total_out:,}",
        f"- **Total Tokens:** {total_tok:,}",
        f"- **Average Tokens per Request:** {avg_tok:,}",
        f"- **Estimated Total Cost (USD):** ${total_cost:.4f}",
        f"- **Estimated Cost per Request (USD):** ${avg_cost:.6f}",
    ]
    (eval_dir / "usage_report.md").write_text("\n".join(usage_lines), encoding="utf-8")