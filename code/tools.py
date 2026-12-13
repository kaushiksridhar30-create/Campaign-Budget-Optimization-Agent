import os
import json
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional

DATASET_DIR = Path(__file__).resolve().parent.parent / "dataset"


def _connect(db_name: str) -> sqlite3.Connection:
    conn = sqlite3.connect(DATASET_DIR / db_name)
    conn.row_factory = sqlite3.Row
    return conn


def _rows_to_dicts(rows: List[sqlite3.Row]) -> List[Dict[str, Any]]:
    return [dict(r) for r in rows]


def get_campaign_brief(campaign_id: str) -> str:
    """Reads the markdown/text brief for the given campaign_id."""
    briefs_dir = DATASET_DIR / "campaign_briefs"
    if not briefs_dir.exists():
        return f"No campaign_briefs directory found for {campaign_id}."
    for f in sorted(briefs_dir.iterdir()):
        if campaign_id in f.name:
            return f.read_text(encoding="utf-8")
    return f"Brief file not found for {campaign_id}."


def get_case_evidence(request_row: Dict[str, Any]) -> Dict[str, Any]:
    """
    Retrieves all eligible scopes, deliveries, confirmed/pending outcomes,
    secondary metrics, ad limits, A/B tests, video segments, and ad creatives
    strictly filtered by the request's `as_of` cutoff date.
    """
    case_id = request_row["case_id"]
    campaign_id = request_row["campaign_id"]
    as_of = request_row["as_of"]

    # 1. Campaign brief
    brief_text = get_campaign_brief(campaign_id)

    # 2. Case scopes (client scopes for this case)
    with _connect("case_scopes.sqlite") as conn:
        client_scopes = _rows_to_dicts(
            conn.execute(
                "SELECT * FROM case_scopes WHERE case_id = ?", (case_id,)
            ).fetchall()
        )
        scope_ids = [s["scope_id"] for s in client_scopes]

    # 3. Ads catalog (campaign ads + peer ads for this campaign_id)
    with _connect("ads.sqlite") as conn:
        ads = _rows_to_dicts(
            conn.execute(
                "SELECT * FROM ads WHERE campaign_id = ?", (campaign_id,)
            ).fetchall()
        )
        ad_ids = [a["ad_id"] for a in ads]

    # Check which media files exist locally
    for ad in ads:
        m_path = ad.get("media_path", "")
        if m_path:
            full_path = DATASET_DIR / m_path
            ad["media_exists"] = full_path.exists()
            ad["media_full_path"] = str(full_path) if full_path.exists() else None
        else:
            ad["media_exists"] = False
            ad["media_full_path"] = None

    # 4. Delivery reports strictly on or before `as_of`
    deliveries: List[Dict[str, Any]] = []
    if scope_ids or ad_ids:
        with _connect("delivery_report.sqlite") as conn:
            placeholders_s = ",".join("?" for _ in scope_ids) if scope_ids else "''"
            placeholders_a = ",".join("?" for _ in ad_ids) if ad_ids else "''"
            query = f"""
                SELECT * FROM delivery_report
                WHERE delivery_date <= ?
                  AND (scope_id IN ({placeholders_s}) OR ad_id IN ({placeholders_a}))
                ORDER BY delivery_date ASC, delivery_id ASC
            """
            params = [as_of] + scope_ids + ad_ids
            deliveries = _rows_to_dicts(conn.execute(query, params).fetchall())

    delivery_ids = [d["delivery_id"] for d in deliveries]

    # 5. Outcome reports visible by `as_of`
    outcomes: List[Dict[str, Any]] = []
    if delivery_ids:
        with _connect("outcome_reports.sqlite") as conn:
            ph = ",".join("?" for _ in delivery_ids)
            rows = _rows_to_dicts(
                conn.execute(
                    f"SELECT * FROM outcome_reports WHERE delivery_id IN ({ph}) AND reported_on <= ?",
                    delivery_ids + [as_of],
                ).fetchall()
            )
            for r in rows:
                if r.get("settles_on") and r["settles_on"] > as_of:
                    r["count"] = None
                    r["effective_status"] = "pending"
                elif r.get("count") is None:
                    r["effective_status"] = "pending"
                else:
                    r["effective_status"] = "confirmed"
                outcomes.append(r)

    # 6. Secondary reports visible by `as_of`
    secondary_reports: List[Dict[str, Any]] = []
    if delivery_ids:
        with _connect("secondary_reports.sqlite") as conn:
            ph = ",".join("?" for _ in delivery_ids)
            rows = _rows_to_dicts(
                conn.execute(
                    f"SELECT * FROM secondary_reports WHERE delivery_id IN ({ph}) AND reported_on <= ?",
                    delivery_ids + [as_of],
                ).fetchall()
            )
            for r in rows:
                if r.get("settles_on") and r["settles_on"] > as_of:
                    r["numerator"] = None
                    r["rate_pct"] = None
                    r["effective_status"] = "pending"
                elif r.get("numerator") is None or not r.get("denominator"):
                    r["rate_pct"] = None
                    r["effective_status"] = "pending" if r.get("numerator") is None else "unavailable"
                else:
                    r["rate_pct"] = round((r["numerator"] / r["denominator"]) * 100.0, 4)
                    r["effective_status"] = "confirmed"
                secondary_reports.append(r)

    # 7. Ad limits visible by `as_of`
    ad_limits: List[Dict[str, Any]] = []
    if scope_ids:
        with _connect("ad_limits.sqlite") as conn:
            ph = ",".join("?" for _ in scope_ids)
            ad_limits = _rows_to_dicts(
                conn.execute(
                    f"SELECT * FROM ad_limits WHERE scope_id IN ({ph}) AND reported_on <= ?",
                    scope_ids + [as_of],
                ).fetchall()
            )

    # 8. A/B tests visible by `as_of`
    ab_tests: List[Dict[str, Any]] = []
    if delivery_ids:
        with _connect("ab_tests.sqlite") as conn:
            ph = ",".join("?" for _ in delivery_ids)
            ab_tests = _rows_to_dicts(
                conn.execute(
                    f"SELECT * FROM ab_tests WHERE delivery_id IN ({ph}) AND reported_on <= ?",
                    delivery_ids + [as_of],
                ).fetchall()
            )

    # 9. Video segment metrics visible by `as_of`
    video_segments: List[Dict[str, Any]] = []
    if delivery_ids:
        with _connect("video_segment_metrics.sqlite") as conn:
            ph = ",".join("?" for _ in delivery_ids)
            video_segments = _rows_to_dicts(
                conn.execute(
                    f"SELECT * FROM video_segment_metrics WHERE delivery_id IN ({ph}) AND reported_on <= ?",
                    delivery_ids + [as_of],
                ).fetchall()
            )

    # 10. Pre-compute deterministic metrics per (ad_id, scope_id) for client scopes
    client_scope_map = {s["scope_id"]: s for s in client_scopes}
    ad_limit_map = {(l["ad_id"], l["scope_id"]): l for l in ad_limits}
    ad_summary: List[Dict[str, Any]] = []

    for d in deliveries:
        sid = d["scope_id"]
        if sid not in client_scope_map:
            continue
        did = d["delivery_id"]
        aid = d["ad_id"]

        rel_outcomes = [o for o in outcomes if o["delivery_id"] == did and o["stage"] == "outcome"]
        rel_sec = [s for s in secondary_reports if s["delivery_id"] == did]

        confirmed_out = sum(o["count"] for o in rel_outcomes if o["count"] is not None)
        out_status = (
            "confirmed"
            if any(o["effective_status"] == "confirmed" for o in rel_outcomes)
            else ("pending" if rel_outcomes else "unavailable")
        )
        cpo = round(d["spend_usd"] / confirmed_out, 4) if confirmed_out > 0 else None

        sec_status = rel_sec[0]["effective_status"] if rel_sec else "unavailable"
        sec_val = rel_sec[0]["rate_pct"] if rel_sec else None
        limit_pct = float(request_row["secondary_limit_pct"]) if request_row.get("secondary_limit_pct") else None
        op = request_row.get("secondary_operator", "<=")

        meets = None
        if sec_val is not None and limit_pct is not None:
            if op == "<=":
                meets = sec_val <= limit_pct
            elif op == "<":
                meets = sec_val < limit_pct
            elif op == ">=":
                meets = sec_val >= limit_pct
            elif op == ">":
                meets = sec_val > limit_pct

        lim = ad_limit_map.get((aid, sid))
        ad_summary.append({
            "delivery_id": did,
            "ad_id": aid,
            "scope_id": sid,
            "scope_eligible": client_scope_map[sid]["eligible"],
            "scope_max_spend_usd": client_scope_map[sid]["max_spend_usd"],
            "ad_max_spend_usd": lim["max_spend_usd"] if lim else None,
            "ad_remaining_capacity": lim["remaining_capacity"] if lim else None,
            "spend_usd": d["spend_usd"],
            "confirmed_outcomes": confirmed_out,
            "outcome_status": out_status,
            "cost_per_outcome_usd": cpo,
            "secondary_rate_pct": sec_val,
            "secondary_status": sec_status,
            "secondary_meets_limit": meets,
        })

    return {
        "request": request_row,
        "campaign_brief": brief_text,
        "client_scopes": client_scopes,
        "ads": ads,
        "deliveries": deliveries,
        "outcome_reports": outcomes,
        "secondary_reports": secondary_reports,
        "ad_limits": ad_limits,
        "ab_tests": ab_tests,
        "video_segment_metrics": video_segments,
        "computed_ad_scope_summary": ad_summary,
    }


if __name__ == "__main__":
    import csv
    with open(DATASET_DIR / "sample_marketing_requests.csv", encoding="utf-8") as f:
        sample_0 = next(csv.DictReader(f))
    evidence = get_case_evidence(sample_0)
    print(json.dumps(evidence["computed_ad_scope_summary"], indent=2))