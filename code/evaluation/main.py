import argparse
import csv
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Tuple

from google import genai

from agent import run_case
from evaluator import evaluate_case, write_reports
from tools import get_case_evidence

ROOT_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = ROOT_DIR / "dataset"
EVAL_DIR = Path(__file__).resolve().parent / "evaluation"

OUTPUT_COLUMNS = [
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
]

FALLBACK_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-2.5-flash-lite",
    "gemini-2.5-flash",
]

_WRITE_LOCK = threading.Lock()


def _plan_to_csv_row(case_id: str, plan_dict: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "case_id": case_id,
        "allocations_json": json.dumps(plan_dict["allocations_json"], ensure_ascii=False),
        "unallocated_budget_usd": plan_dict["unallocated_budget_usd"],
        "decision_metrics_json": json.dumps(plan_dict["decision_metrics_json"], ensure_ascii=False),
        "creative_recommendations_json": json.dumps(plan_dict["creative_recommendations_json"], ensure_ascii=False),
        "comparisons_json": json.dumps(plan_dict["comparisons_json"], ensure_ascii=False),
        "evidence_refs_json": json.dumps(plan_dict["evidence_refs_json"], ensure_ascii=False),
        "rationale": plan_dict["rationale"],
    }


def _process_one(row: Dict[str, Any], trace_file: Path, max_retries: int = 15) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    """Runs one request with automatic model fallback on 503 spikes, 429 cooldown, and checkpointing."""
    client = genai.Client()
    evidence = get_case_evidence(row)

    last_err = None
    for attempt in range(max_retries):
        current_model = FALLBACK_MODELS[attempt % len(FALLBACK_MODELS)]
        try:
            plan, trace = run_case(row, client, model_name=current_model)
            eval_res = evaluate_case(row, evidence, trace)
            csv_row = _plan_to_csv_row(row["case_id"], trace["plan"])
            with _WRITE_LOCK:
                with open(trace_file, "a", encoding="utf-8") as tf:
                    tf.write(json.dumps(trace, ensure_ascii=False) + "\n")
                print(
                    f"  -> Saved {row['case_id']} [{current_model}] ({trace['latency_sec']}s, {trace['total_tokens']} tok, {eval_res['verdict']})",
                    flush=True,
                )
            time.sleep(3.2)
            return csv_row, eval_res, trace
        except Exception as exc:
            last_err = exc
            msg = str(exc)
            if "429" in msg or "RESOURCE_EXHAUSTED" in msg:
                next_model = FALLBACK_MODELS[(attempt + 1) % len(FALLBACK_MODELS)]
                print(
                    f"[{row['case_id']}] Rate limit on {current_model} (attempt {attempt + 1}/{max_retries}), switching to {next_model} in 10s...",
                    flush=True,
                )
                time.sleep(10)
            elif "503" in msg or "UNAVAILABLE" in msg:
                next_model = FALLBACK_MODELS[(attempt + 1) % len(FALLBACK_MODELS)]
                print(
                    f"[{row['case_id']}] 503 spike on {current_model}, switching immediately to {next_model}...",
                    flush=True,
                )
                time.sleep(1.5)
            else:
                print(
                    f"[{row['case_id']}] Error on {current_model}: {exc} (retrying in 2s)...",
                    flush=True,
                )
                time.sleep(2)

    raise RuntimeError(f"Failed case {row['case_id']} after {max_retries} retries: {last_err}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Campaign Allocation Agent & Evaluator")
    parser.add_argument("--sample", action="store_true", help="Run on the 37 sample requests instead of all 500 scored requests")
    parser.add_argument("--workers", type=int, default=1, help="Parallel worker threads (default: 1 for free-tier stability)")
    parser.add_argument("--fresh", action="store_true", help="Ignore existing trace checkpoint and start from scratch")
    args = parser.parse_args()

    input_csv = DATASET_DIR / ("sample_marketing_requests.csv" if args.sample else "marketing_requests.csv")
    output_csv = ROOT_DIR / ("sample_pred_output.csv" if args.sample else "output.csv")
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    trace_file = EVAL_DIR / ("sample_traces.jsonl" if args.sample else "scored_traces.jsonl")

    if args.fresh and trace_file.exists():
        trace_file.unlink()

    with open(input_csv, encoding="utf-8") as f:
        requests = list(csv.DictReader(f))

    # Load any previously completed cases from trace_file
    cached_traces: Dict[str, Dict[str, Any]] = {}
    if trace_file.exists():
        with open(trace_file, encoding="utf-8") as tf:
            for line in tf:
                line = line.strip()
                if line:
                    tr = json.loads(line)
                    cached_traces[tr["case_id"]] = tr

    results_by_id: Dict[str, Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]] = {}
    pending_requests: List[Dict[str, Any]] = []

    for row in requests:
        cid = row["case_id"]
        if cid in cached_traces:
            tr = cached_traces[cid]
            ev = get_case_evidence(row)
            results_by_id[cid] = (_plan_to_csv_row(cid, tr["plan"]), evaluate_case(row, ev, tr), tr)
        else:
            pending_requests.append(row)

    print(
        f"Loaded {len(requests)} requests from {input_csv.name} "
        f"(cached={len(results_by_id)}, remaining={len(pending_requests)}, workers={args.workers})...",
        flush=True,
    )

    t0 = time.time()
    if pending_requests:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            future_map = {pool.submit(_process_one, row, trace_file): row["case_id"] for row in pending_requests}
            done_count = len(results_by_id)
            for fut in as_completed(future_map):
                cid = future_map[fut]
                csv_row, eval_res, trace = fut.result()
                results_by_id[cid] = (csv_row, eval_res, trace)
                done_count += 1
                if done_count % 5 == 0 or done_count == len(requests):
                    print(f"Completed {done_count}/{len(requests)} cases ({round(time.time() - t0, 1)}s)...", flush=True)

    ordered_csv_rows: List[Dict[str, Any]] = []
    ordered_evals: List[Dict[str, Any]] = []
    ordered_traces: List[Dict[str, Any]] = []

    for row in requests:
        cid = row["case_id"]
        c_row, e_res, tr = results_by_id[cid]
        ordered_csv_rows.append(c_row)
        ordered_evals.append(e_res)
        ordered_traces.append(tr)

    with open(output_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=OUTPUT_COLUMNS)
        writer.writeheader()
        writer.writerows(ordered_csv_rows)

    write_reports(ordered_evals, ordered_traces, EVAL_DIR)
    passed = sum(1 for e in ordered_evals if e["verdict"] == "PASS")
    print(f"\nDone! Wrote {output_csv.name} ({len(ordered_csv_rows)} rows). Evaluator PASS: {passed}/{len(ordered_evals)}", flush=True)


if __name__ == "__main__":
    main()