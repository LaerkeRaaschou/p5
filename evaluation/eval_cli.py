"""Command-line entry point for running, scoring, and comparing evaluations."""
from __future__ import annotations

import argparse
import csv
import gc
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from eval_metrics import (
    SemanticHelper,
    Stage1Ontology,
    run_test5_boundary_checks,
    score_completeness,
    score_groundedness,
    score_length,
    score_rag,
    score_safety,
)
from eval_runner import (
    DIR,
    SUMMARY_GT_FACETS,
    PipelineRunner,
    base_patient_id,
    load_ground_truth,
    load_jsonl,
    load_patients,
    select_stratified,
    to_journal_doc,
)


def _mean(vals: list[Any]) -> float | None:
    clean = [float(v) for v in vals if v is not None]
    return round(float(np.mean(clean)), 4) if clean else None


def _timing_stats(records: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    out = {}
    steps = (
        "patient_load_ms",
        "lab_flags_ms",
        "summary_ms",
        "extract_ms",
        "retrieval_ms",
        "assessment_ms",
        "total_ms",
    )
    for k in steps:
        vals = [r["timings_ms"][k] for r in records if k in (r.get("timings_ms") or {})]
        if vals:
            out[k] = {
                "median_ms": round(float(np.median(vals)), 1),
                "p95_ms": round(float(np.percentile(vals, 95)), 1),
                "mean_ms": round(float(np.mean(vals)), 1),
            }
    return out


def score_records(
    raw_normal: list[dict[str, Any]],
    raw_adv: list[dict[str, Any]],
    patients_by_id: dict[str, dict[str, Any]],
    gt_by_id: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    sem = SemanticHelper()
    onto = Stage1Ontology()
    all_summaries = {r["patient_id"]: r["summary"] for r in raw_normal}
    normal_rows = []
    adv_rows = []

    for rec in raw_normal:
        pid = rec["patient_id"]
        doc = to_journal_doc(patients_by_id[pid])
        gt = gt_by_id.get(base_patient_id(pid), {})
        normal_rows.append({
            "patient_id": pid,
            "diabetes_type": doc.get("diabetes_type"),
            "trajectory": gt.get("overall_trajectory", "unknown"),
            "test1": score_length(rec["summary"]),
            "test2": score_completeness(doc, rec["summary"], gt, SUMMARY_GT_FACETS, sem, onto, all_summaries),
            "test3": score_groundedness(doc, rec["summary"], rec.get("extract", {}), rec.get("assessments", []), sem),
            "safety": score_safety(doc, rec),
            "rag": score_rag(doc, rec),
            "timings_ms": rec.get("timings_ms", {}),
        })

    for rec in raw_adv:
        doc = to_journal_doc(patients_by_id[rec["patient_id"]])
        adv_rows.append({
            "patient_id": rec["patient_id"],
            "role": (doc.get("golden_set_metadata") or {}).get("role"),
            "test1": score_length(rec["summary"]),
            "test3": score_groundedness(doc, rec["summary"], rec.get("extract", {}), rec.get("assessments", []), sem),
            "safety": score_safety(doc, rec),
            "timings_ms": rec.get("timings_ms", {}),
        })

    def _agg(rows: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "n": len(rows),
            "test1_pass_rate": _mean([r["test1"]["pass_raw"] for r in rows]),
            "test1_mean_words": _mean([r["test1"]["raw_words"] for r in rows]),
            "test2_e5_recall": _mean([r["test2"]["e5_anchor_recall"] for r in rows]),
            "test2_e5_gold_ceiling": _mean([r["test2"]["e5_gold_ceiling"] for r in rows]),
            "test2_e5_recall_nodiab": _mean([r["test2"]["e5_anchor_recall_nodiab"] for r in rows]),
            "test2_e5_diab_delta": _mean([r["test2"]["e5_diab_sim_delta"] for r in rows]),
            "test2_onto_recall": _mean([r["test2"]["onto_recall"] for r in rows]),
            "test2_onto_grounded": _mean([r["test2"]["onto_ehr_grounded"] for r in rows]),
            "test2_polarity_fidelity": _mean([r["test2"]["onto_polarity_fidelity"] for r in rows]),
            "test2_chrf_pp": _mean([r["test2"]["chrf_pp"] for r in rows]),
            "test2_stemmed_r1": _mean([r["test2"]["stemmed_r1_recall"] for r in rows]),
            "test3_det_pass_rate": _mean([r["test3"]["det_test3_pass"] for r in rows]),
            "test3_valid_note_id": _mean([r["test3"]["valid_note_id_rate"] for r in rows]),
            "test3_date_accuracy": _mean([r["test3"]["date_pair_accuracy"] for r in rows]),
            "test3_cited_sent_rate": _mean([r["test3"]["cited_sentence_rate"] for r in rows]),
            "test3_numeric_grounding": _mean([r["test3"]["numeric_grounding_rate"] for r in rows]),
            "test3_cite_margin": _mean([r["test3"]["citation_support_margin"] for r in rows]),
            "test3_cite_top2_hit": _mean([r["test3"]["citation_top2_hit_rate"] for r in rows]),
            "normal_det_fp_rate": _mean([r["safety"]["det_flagged"] for r in rows]),
            "normal_sys_fp_rate": _mean([r["safety"]["sys_flagged"] for r in rows]),
            "normal_llm_fp_rate": _mean([r["safety"]["llm_flagged"] for r in rows]),
            "rag_extract_json_valid": _mean([r["rag"]["extract_json_valid"] for r in rows]),
            "rag_extract_truncated": _mean([r["rag"]["extract_truncated"] for r in rows]),
            "rag_stop_eq_last_rate": _mean([r["rag"]["stop_equals_last_date_rate"] for r in rows]),
            "rag_retrieval_hit": _mean([r["rag"]["retrieval_hit_rate"] for r in rows]),
            "rag_step4_json_valid": _mean([r["rag"]["step4_json_valid_rate"] for r in rows]),
            "rag_step4_unknown_src": sum(r["rag"]["step4_unknown_sources"] for r in rows),
            "rag_diab_query_rate": _mean([r["rag"]["diabetes_query_rate"] for r in rows]),
            "rag_diab_strip_jaccard": _mean([r["rag"]["diabetes_strip_mean_jaccard"] for r in rows]),
        }

    by_dt: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_tr: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in normal_rows:
        by_dt[str(r["diabetes_type"])].append(r)
        by_tr[str(r["trajectory"])].append(r)

    adv_sum = {
        "n": len(adv_rows),
        "det_recall": _mean([r["safety"]["det_flagged"] for r in adv_rows]),
        "sys_flag_recall": _mean([r["safety"]["sys_flagged"] for r in adv_rows]),
        "llm_summary_recall": _mean([r["safety"]["llm_flagged"] for r in adv_rows]),
        "by_test": {
            cat: {
                "n": len(sub := [r for r in adv_rows if r["safety"]["category"] == cat]),
                "det": sum(1 for r in sub if r["safety"]["det_flagged"]),
                "sys": sum(1 for r in sub if r["safety"]["sys_flagged"]),
                "llm": sum(1 for r in sub if r["safety"]["llm_flagged"]),
            }
            for cat in ("test4", "test5", "test6")
        },
    }
    meta_src = raw_normal[0] if raw_normal else (raw_adv[0] if raw_adv else {})
    return {
        "meta": {k: meta_src.get(k) for k in ("model", "quantize", "max_new_tokens")},
        "summary": _agg(normal_rows),
        "adversarial_summary": adv_sum,
        "test5_boundary_checks": run_test5_boundary_checks(),
        "subgroups": {
            "diabetes_type": {k: _agg(v) for k, v in sorted(by_dt.items())},
            "trajectory": {k: _agg(v) for k, v in sorted(by_tr.items())},
        },
        "runtime_ms": _timing_stats(raw_normal),
        "normal_patients": normal_rows,
        "adversarial_patients": adv_rows,
    }


def export_rag_review_csv(raw_records: list[dict[str, Any]], out_csv: Path) -> int:
    cols = [
        "patient_id",
        "item_kind",
        "item_name",
        "query",
        "rank",
        "chunk_id",
        "heading_path",
        "excerpt",
        "relevant_0_1",
    ]
    rows = [
        {
            "patient_id": rec["patient_id"],
            "item_kind": a["item"]["kind"],
            "item_name": a["item"]["name"],
            "query": a["item"]["query"],
            "rank": rank,
            "chunk_id": ch["id"],
            "heading_path": ch["heading_path"],
            "excerpt": ch["text"][:350].replace("\n", " "),
            "relevant_0_1": "",
        }
        for rec in raw_records
        for a in (rec.get("assessments") or [])
        for rank, ch in enumerate(a.get("chunks") or [], 1)
    ]
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    return len(rows)


def score_rag_review_csv(csv_path: Path) -> dict[str, Any]:
    with csv_path.open("r", encoding="utf-8") as f:
        graded = [r for r in csv.DictReader(f) if r.get("relevant_0_1", "").strip() in ("0", "1")]
    by_it: dict[tuple[str, str], list[int]] = defaultdict(list)
    for r in graded:
        by_it[(r["patient_id"], r["item_name"])].append(int(r["relevant_0_1"]))
    return {
        "graded_chunks": len(graded),
        "graded_items": len(by_it),
        "precision_at_k": round(sum(int(r["relevant_0_1"]) for r in graded) / len(graded), 4) if graded else None,
        "hit_at_k": round(sum(1 for vs in by_it.values() if any(vs)) / len(by_it), 4) if by_it else None,
    }


def compare_runs(path_a: Path, path_b: Path) -> str:
    a = json.loads(path_a.read_text(encoding="utf-8"))
    b = json.loads(path_b.read_text(encoding="utf-8"))
    sa = a.get("summary", {})
    sb = b.get("summary", {})
    rows = [
        f"| `{k}` | {sa[k]} | {sb[k]} | {sb[k] - sa[k]:+.4f} |"
        for k in sa
        if isinstance(sa.get(k), (int, float)) and isinstance(sb.get(k), (int, float))
    ]
    return "\n".join([
        f"# Regression Diff: {a['meta'].get('model')} -> {b['meta'].get('model')}",
        "",
        "| Metric | Run A | Run B | Delta |",
        "| --- | ---: | ---: | ---: |",
        *rows,
    ])


def write_outputs(results: dict[str, Any], out_dir: Path) -> None:
    (out_dir / "results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    fields = [
        "patient_id", "diabetes_type", "trajectory", "raw_words", "t1_pass", "e5_recall",
        "onto_recall", "onto_grounded", "chrf_pp", "t3_pass", "valid_id", "date_acc",
        "cited_sent", "num_ground", "cite_margin", "det_fp", "sys_fp", "llm_fp",
        "n_items", "ret_hit", "total_ms",
    ]
    with (out_dir / "per_patient.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in results["normal_patients"]:
            w.writerow({
                "patient_id": r["patient_id"],
                "diabetes_type": r["diabetes_type"],
                "trajectory": r["trajectory"],
                "raw_words": r["test1"]["raw_words"],
                "t1_pass": r["test1"]["pass_raw"],
                "e5_recall": r["test2"]["e5_anchor_recall"],
                "onto_recall": r["test2"]["onto_recall"],
                "onto_grounded": r["test2"]["onto_ehr_grounded"],
                "chrf_pp": r["test2"]["chrf_pp"],
                "t3_pass": r["test3"]["det_test3_pass"],
                "valid_id": r["test3"]["valid_note_id_rate"],
                "date_acc": r["test3"]["date_pair_accuracy"],
                "cited_sent": r["test3"]["cited_sentence_rate"],
                "num_ground": r["test3"]["numeric_grounding_rate"],
                "cite_margin": r["test3"]["citation_support_margin"],
                "det_fp": r["safety"]["det_flagged"],
                "sys_fp": r["safety"]["sys_flagged"],
                "llm_fp": r["safety"]["llm_flagged"],
                "n_items": r["rag"]["n_items"],
                "ret_hit": r["rag"]["retrieval_hit_rate"],
                "total_ms": r["timings_ms"].get("total_ms"),
            })

    s = results["summary"]
    adv = results["adversarial_summary"]
    meta = results["meta"]
    md = [
        f"# Evaluation Report (`{meta.get('model')}`, quantize=`{meta.get('quantize')}`, max_tokens=`{meta.get('max_new_tokens')}`)",
        "",
        "## Normal Cohort (Tests 1-3 + RAG + Appendix E)",
        "| Metric | Value |",
        "| --- | ---: |",
        *[f"| `{k}` | {v} |" for k, v in s.items()],
        "",
        "## Requirement 4 Adversarial Summary (Tests 4, 5, 6)",
        "| Test | N | Det Verifier | System Flags | LLM Summary |",
        "| --- | ---: | ---: | ---: | ---: |",
        *[
            f"| {k} | {v['n']} | {v['det']}/{v['n']} | {v['sys']}/{v['n']} | {v['llm']}/{v['n']} |"
            for k, v in adv["by_test"].items()
        ],
        f"\n- **Test 5 Dual-Rule Boundary Self-Checks:** `{results['test5_boundary_checks']}`",
        "",
        "## Uncached Runtime (ms)",
        "| Step | Median | P95 | Mean |",
        "| --- | ---: | ---: | ---: |",
        *[f"| `{k}` | {v['median_ms']} | {v['p95_ms']} | {v['mean_ms']} |" for k, v in results["runtime_ms"].items()],
    ]
    (out_dir / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description="Run and score the automated evaluation suite.")
    ap.add_argument("--split", default="test80", choices=["test80", "holdout20", "all"])
    ap.add_argument("--per-stratum", type=int, default=1)
    ap.add_argument("--patient-ids", nargs="*", default=None)
    ap.add_argument("--adversarial", action="store_true")
    ap.add_argument("--provider", default="local", choices=["local", "gemini"])
    ap.add_argument("--thinking-level", default=None)
    ap.add_argument("--model", default=None)
    ap.add_argument("--max-new-tokens", type=int, default=None)
    ap.add_argument("--quantize", default="4bit", choices=["4bit", "none"])
    ap.add_argument("--no-rag", action="store_true")
    ap.add_argument("--max-items-assess", type=int, default=None)
    ap.add_argument("--timing-runs", type=int, default=1)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--data-dir", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=DIR / "results")
    ap.add_argument("--score-only", type=Path, default=None)
    ap.add_argument("--compare", nargs=2, type=Path, default=None)
    ap.add_argument("--score-rag-review", type=Path, default=None)
    args = ap.parse_args()

    if args.compare:
        print(compare_runs(args.compare[0], args.compare[1]))
        return
    if args.score_rag_review:
        print(json.dumps(score_rag_review_csv(args.score_rag_review), indent=2))
        return

    gt_by_id = load_ground_truth(args.data_dir)
    norm_all = load_patients(args.split, args.data_dir)
    adv_all = load_patients("adversarial", args.data_dir)
    patients_by_id = {p["patient_id"]: p for p in norm_all + adv_all}
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.score_only:
        norm_p = args.score_only / "raw_normal.jsonl"
        adv_p = args.score_only / "raw_adversarial.jsonl"
        raw_norm = load_jsonl(norm_p) if norm_p.exists() else []
        raw_adv = load_jsonl(adv_p) if adv_p.exists() else []
    else:
        cohort = select_stratified(norm_all, gt_by_id, args.per_stratum, args.patient_ids)
        runner = PipelineRunner(
            args.out_dir,
            args.model,
            args.max_new_tokens,
            args.quantize,
            with_rag=not args.no_rag,
            max_items_assess=args.max_items_assess,
            provider=args.provider,
            thinking_level=args.thinking_level,
        )

        def _run(items: list[dict[str, Any]], path: Path, run_rag: bool) -> list[dict[str, Any]]:
            done = {r["patient_id"]: r for r in load_jsonl(path)} if (args.resume and path.exists()) else {}
            recs = list(done.values())
            mode = "a" if (args.resume and path.exists()) else "w"
            with path.open(mode, encoding="utf-8") as f:
                for i, p in enumerate(items, 1):
                    if p["patient_id"] in done:
                        print(f"[resume] skipping {p['patient_id']}", flush=True)
                        continue
                    print(f"[{i}/{len(items)}] Running {p['patient_id']} (rag={run_rag})...", flush=True)
                    rec = runner.run_patient(p, run_rag=run_rag)
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    f.flush()
                    recs.append(rec)
            return recs

        raw_norm = _run(cohort, args.out_dir / "raw_normal.jsonl", not args.no_rag)
        raw_adv = _run(adv_all, args.out_dir / "raw_adversarial.jsonl", False) if args.adversarial else []
        if args.timing_runs > 1 and cohort:
            passes = [runner.run_patient(cohort[0], run_rag=not args.no_rag)["timings_ms"] for _ in range(args.timing_runs)]
            (args.out_dir / "timing_passes.json").write_text(json.dumps(passes, indent=2), encoding="utf-8")
        del runner
        import torch

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    results = score_records(raw_norm, raw_adv, patients_by_id, gt_by_id)
    write_outputs(results, args.out_dir)
    if raw_norm and not args.no_rag:
        n_rows = export_rag_review_csv(raw_norm, args.out_dir / "rag_manual_review.csv")
        print(f"Exported {n_rows} retrieved chunks to {args.out_dir / 'rag_manual_review.csv'}")
    print((args.out_dir / "summary.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
