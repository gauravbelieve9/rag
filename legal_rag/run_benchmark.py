"""
Benchmark Runner for Legal RAG Pipeline
Runs the ground-truth benchmark dataset through retrieval (and optionally LLM),
computes all evaluation metrics, and saves a report.

Usage:
  # Retrieval-only benchmark (no API key needed):
  python run_benchmark.py --retrieval-only

  # Full pipeline benchmark (needs LLM API key):
  python run_benchmark.py

  # Custom dataset and top-k:
  python run_benchmark.py --dataset my_dataset.json --top-k 5
"""

import argparse
import json
import sys
import time
from pathlib import Path

from config import RAGConfig
from logger_config import setup_logging
from rag_research import FAISSRetrieverResearch
from evaluation_metrics import (
    evaluate_single_query,
    aggregate_metrics,
    save_evaluation_report,
    print_summary,
    evaluate_retrieval,
)

logger = setup_logging(RAGConfig.LOG_DIR, RAGConfig.LOG_LEVEL)

DEFAULT_DATASET = Path(__file__).parent / "benchmark_dataset.json"


def load_dataset(dataset_path: str) -> list:
    """Load benchmark dataset from JSON file."""
    path = Path(dataset_path)
    if not path.exists():
        print(f"ERROR: Dataset not found: {path}")
        sys.exit(1)
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    print(f"Loaded {len(data)} benchmark queries from {path.name}")
    return data


def run_retrieval_only(dataset: list, top_k: int = 10) -> list:
    """Run retrieval-only benchmark (no LLM needed)."""
    print("\n" + "=" * 70)
    print("  RETRIEVAL-ONLY BENCHMARK")
    print("=" * 70)

    retriever = FAISSRetrieverResearch()
    print(f"Index loaded: {retriever.index.ntotal} vectors\n")

    per_query_results = []

    for i, gt in enumerate(dataset, 1):
        query = gt["query"]
        query_id = gt.get("id", f"Q{i}")

        t0 = time.time()
        results = retriever.retrieve(query, k=top_k)
        retrieval_time = time.time() - t0

        retrieval_metrics = evaluate_retrieval(results, gt, k=top_k)

        result_entry = {
            "id": query_id,
            "domain": gt.get("domain", "unknown"),
            "difficulty": gt.get("difficulty", "unknown"),
            "retrieval": retrieval_metrics,
            "generation": {
                "json_valid": 0.0,
                "field_completeness": 0.0,
                "keyword_coverage": 0.0,
                "hallucination_score": 0.0,
            },
            "latency": {
                "retrieval_ms": retrieval_time * 1000,
                "llm_ms": 0.0,
                "total_ms": retrieval_time * 1000,
            },
        }
        per_query_results.append(result_entry)

        # Progress
        act_hit = "HIT" if retrieval_metrics["act_hit_rate"] > 0 else "MISS"
        sec_recall = retrieval_metrics["section_recall_at_k"]
        print(
            f"  [{i:>2}/{len(dataset)}] {query_id:<8} "
            f"act_hit={act_hit}  sec_recall={sec_recall:.2f}  "
            f"time={retrieval_time*1000:.0f}ms  "
            f"domain={gt.get('domain','?')}"
        )

    return per_query_results


def run_full_pipeline(dataset: list, top_k: int = 10) -> list:
    """Run full pipeline benchmark (retrieval + LLM)."""
    print("\n" + "=" * 70)
    print("  FULL PIPELINE BENCHMARK")
    print("=" * 70)

    # Import LLM interface
    try:
        from llm_research import LLMInterfaceResearch
        llm = LLMInterfaceResearch()
    except Exception as e:
        print(f"ERROR: Could not initialize LLM: {e}")
        print("Falling back to retrieval-only mode.")
        return run_retrieval_only(dataset, top_k)

    retriever = llm.retriever
    print(f"Index loaded: {retriever.index.ntotal} vectors")
    print(f"LLM model: {llm.model}\n")

    per_query_results = []

    for i, gt in enumerate(dataset, 1):
        query = gt["query"]
        query_id = gt.get("id", f"Q{i}")

        pipeline_start = time.time()

        # Retrieval
        t0 = time.time()
        results = retriever.retrieve(query, k=top_k)
        retrieval_time = time.time() - t0

        # LLM generation
        t1 = time.time()
        try:
            response_text = llm.process_query(query)
        except Exception as e:
            logger.error(f"LLM failed for {query_id}: {e}")
            response_text = json.dumps({"error": str(e)})
        llm_time = time.time() - t1

        total_time = time.time() - pipeline_start

        # Evaluate
        result_entry = evaluate_single_query(
            query=query,
            retrieval_results=results,
            response_text=response_text,
            ground_truth=gt,
            retrieval_time=retrieval_time,
            llm_time=llm_time,
            total_time=total_time,
            k=top_k,
        )
        per_query_results.append(result_entry)

        # Progress
        gen = result_entry["generation"]
        ret = result_entry["retrieval"]
        status = "OK" if gen["json_valid"] > 0 else "NO"
        print(
            f"  [{i:>2}/{len(dataset)}] {query_id:<8} "
            f"json={status}  "
            f"kw_cov={gen['keyword_coverage']:.2f}  "
            f"halluc={gen['hallucination_score']:.2f}  "
            f"sec_recall={ret['section_recall_at_k']:.2f}  "
            f"time={total_time*1000:.0f}ms"
        )

    return per_query_results


def main():
    parser = argparse.ArgumentParser(description="Legal RAG Benchmark Runner")
    parser.add_argument(
        "--dataset",
        type=str,
        default=str(DEFAULT_DATASET),
        help="Path to benchmark dataset JSON",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=RAGConfig.FINAL_RETRIEVE_K,
        help="Number of retrieval results (default from config)",
    )
    parser.add_argument(
        "--retrieval-only",
        action="store_true",
        help="Run retrieval-only benchmark (no LLM needed)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Directory to save benchmark report (default: metrics/)",
    )
    args = parser.parse_args()

    # Load dataset
    dataset = load_dataset(args.dataset)

    # Run benchmark
    if args.retrieval_only:
        per_query_results = run_retrieval_only(dataset, args.top_k)
    else:
        per_query_results = run_full_pipeline(dataset, args.top_k)

    # Aggregate
    agg = aggregate_metrics(per_query_results)

    # Print summary
    print_summary(agg)

    # Save report
    report_path = save_evaluation_report(per_query_results, agg, args.output_dir)
    print(f"Full report saved to: {report_path}")


if __name__ == "__main__":
    main()
