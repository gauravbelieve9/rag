"""
Evaluation Metrics for Legal RAG Pipeline
Measures retrieval quality, generation quality, and end-to-end system performance
against a ground-truth benchmark dataset.

Metrics implemented:
  Retrieval:
    - Precision@K, Recall@K, F1@K (act-level and section-level)
    - Mean Reciprocal Rank (MRR)
    - Hit Rate (at least one relevant result in top-K)
  Generation (LLM output):
    - JSON validity rate
    - Field completeness score
    - Keyword coverage (soft recall against expected keywords)
    - Hallucination indicator (acts cited but not in expected list)
  Pipeline:
    - Latency breakdown (retrieval, LLM, total)
    - Success rate
    - Cache hit rate
"""

import json
import re
import time
from typing import List, Dict, Any, Optional, Tuple
from pathlib import Path
from datetime import datetime

from config import RAGConfig
from logger_config import setup_logging

logger = setup_logging(RAGConfig.LOG_DIR, RAGConfig.LOG_LEVEL)


# ---------------------------------------------------------------------------
# Retrieval metrics
# ---------------------------------------------------------------------------

def precision_at_k(retrieved_items: List[str], relevant_items: List[str], k: int) -> float:
    """Fraction of top-k retrieved items that are relevant."""
    top_k = retrieved_items[:k]
    if not top_k:
        return 0.0
    hits = sum(1 for item in top_k if item in relevant_items)
    return hits / len(top_k)


def recall_at_k(retrieved_items: List[str], relevant_items: List[str], k: int) -> float:
    """Fraction of relevant items found in top-k retrieved items."""
    if not relevant_items:
        return 0.0
    top_k = retrieved_items[:k]
    hits = sum(1 for item in relevant_items if item in top_k)
    return hits / len(relevant_items)


def f1_at_k(retrieved_items: List[str], relevant_items: List[str], k: int) -> float:
    """Harmonic mean of precision and recall at k."""
    p = precision_at_k(retrieved_items, relevant_items, k)
    r = recall_at_k(retrieved_items, relevant_items, k)
    if p + r == 0:
        return 0.0
    return 2 * p * r / (p + r)


def mean_reciprocal_rank(retrieved_items: List[str], relevant_items: List[str]) -> float:
    """Reciprocal of the rank of the first relevant item."""
    for i, item in enumerate(retrieved_items):
        if item in relevant_items:
            return 1.0 / (i + 1)
    return 0.0


def hit_rate(retrieved_items: List[str], relevant_items: List[str], k: int) -> float:
    """1 if any relevant item appears in top-k, else 0."""
    top_k = retrieved_items[:k]
    return 1.0 if any(item in relevant_items for item in top_k) else 0.0


# ---------------------------------------------------------------------------
# Generation / LLM output metrics
# ---------------------------------------------------------------------------

def json_validity(response_text: str) -> bool:
    """Check whether the LLM response is valid JSON (or contains extractable JSON)."""
    try:
        json.loads(response_text)
        return True
    except json.JSONDecodeError:
        pass
    # Try extracting from markdown code block
    for pattern in [r'```json\s*(.*?)\s*```', r'```\s*(.*?)\s*```', r'\{.*\}']:
        matches = re.findall(pattern, response_text, re.DOTALL)
        for m in matches:
            try:
                json.loads(m)
                return True
            except json.JSONDecodeError:
                continue
    return False


def parse_response(response_text: str) -> Optional[Dict[str, Any]]:
    """Best-effort parse of LLM response into dict."""
    try:
        return json.loads(response_text)
    except json.JSONDecodeError:
        pass
    for pattern in [r'```json\s*(.*?)\s*```', r'```\s*(.*?)\s*```', r'\{.*\}']:
        matches = re.findall(pattern, response_text, re.DOTALL)
        for m in matches:
            try:
                return json.loads(m)
            except json.JSONDecodeError:
                continue
    try:
        cleaned = re.sub(r',(\s*[}\]])', r'\1', response_text)
        return json.loads(cleaned)
    except json.JSONDecodeError:
        return None


def field_completeness(parsed: Optional[Dict[str, Any]],
                       expected_fields: Dict[str, bool]) -> float:
    """Fraction of expected fields that are present and non-empty in the response."""
    if parsed is None or not expected_fields:
        return 0.0
    present = 0
    for field, required in expected_fields.items():
        if not required:
            continue
        value = parsed.get(field)
        if value is not None and value != "" and value != []:
            present += 1
    total_required = sum(1 for v in expected_fields.values() if v)
    return present / total_required if total_required else 1.0


def keyword_coverage(parsed: Optional[Dict[str, Any]],
                     expected_keywords: List[str]) -> float:
    """Fraction of expected keywords that appear somewhere in the response text."""
    if parsed is None or not expected_keywords:
        return 0.0
    response_lower = json.dumps(parsed).lower()
    hits = sum(1 for kw in expected_keywords if kw.lower() in response_lower)
    return hits / len(expected_keywords)


def hallucination_score(parsed: Optional[Dict[str, Any]],
                        expected_acts: List[str]) -> float:
    """Fraction of cited acts/laws that are NOT in the expected list.
    Lower is better; 0 = no hallucination."""
    if parsed is None:
        return 0.0
    charges = parsed.get("charges", [])
    if not charges:
        return 0.0

    expected_lower = [a.lower() for a in expected_acts]
    cited_acts = []
    for charge in charges:
        law = charge.get("law", "")
        if law:
            cited_acts.append(law.lower())

    if not cited_acts:
        return 0.0

    hallucinated = 0
    for cited in cited_acts:
        if not any(exp in cited or cited in exp for exp in expected_lower):
            hallucinated += 1
    return hallucinated / len(cited_acts)


# ---------------------------------------------------------------------------
# Fuzzy act-name matching
# ---------------------------------------------------------------------------

# Maps human-readable act names (from ground truth) to substrings that appear
# in the FAISS index act_name field (derived from PDF filenames).
_ACT_ALIASES: Dict[str, List[str]] = {
    "bharatiya nyaya sanhita": ["650059", "200016", "bns", "bharatiya nyaya", "sanhita"],
    "bharatiya nagarik suraksha sanhita": ["2026-04-07", "bnss", "nagarik suraksha"],
    "bharatiya sakshya adhiniyam": ["bsa", "sakshya"],
    "information technology act, 2000": ["it act", "information technology"],
    "consumer protection act, 2019": ["cpa2019", "consumer protection"],
    "protection of women from domestic violence act, 2005": [
        "domestic violence", "protection of women"
    ],
    "constitution of india": ["constitution of india"],
    "special marriage act, 1954": ["special marriage"],
    "trade marks act, 1999": ["trade marks act"],
    "copyright act, 1957": ["copyright"],
    "real estate (regulation and development) act, 2016": ["real estate"],
    "scheduled castes and scheduled tribes (prevention of atrocities) act, 1989": [
        "scheduled castes", "scheduled tribes"
    ],
    "sexual harassment of women at workplace (prevention, prohibition and redressal) act, 2013": [
        "sexual harassment", "prevention sexual harassment", "doe prevention"
    ],
    "wild life (protection) act, 1972": ["wild life"],
    "prevention of corruption act, 1988": ["pc act", "corruption"],
    "juvenile justice (care and protection of children) act, 2015": ["jj act", "juvenile"],
    "environment (protection) act, 1986": ["ep act", "environment"],
    "companies act, 2013": ["a2013-18", "companies"],
    "arbitration and conciliation act, 1996": ["a1996-26", "arbitration"],
    "indian contract act, 1872": ["a187209", "contract"],
    "transfer of property act, 1882": ["a1882-04", "transfer of property"],
    "hindu marriage act, 1955": ["a1955-25", "hindu marriage"],
    "income tax act, 1961": ["a1961-43", "income tax"],
    "limitation act, 1963": ["a1963-47", "limitation"],
    "patents act, 1970": ["a1970-39", "patent"],
    "family courts act, 1984": ["a1984  66", "a1984__66", "family court"],
    "code of civil procedure, 1908": ["aa1908-05", "civil procedure"],
    "right to information act, 2005": ["aa2005", "right to information", "rti"],
    "protection of children from sexual offences act, 2012": ["aa2012-32", "pocso"],
    "competition act, 2002": ["a2003-12", "competition"],
    "prevention of money laundering act, 2002": ["a2003-15", "money laundering", "pmla"],
    "geographical indications of goods act, 1999": ["a1999-48", "geographical indication"],
    "industrial relations code, 2020": ["a2020-35", "industrial relations"],
    "code on wages, 2019": ["aa2019-29", "wages"],
    "code on social security, 2020": ["aa2020-36", "social security"],
    "tribunals reforms act, 2021": ["tribunals reforms"],
}


def _normalize(text: str) -> str:
    """Lowercase and strip extra whitespace."""
    return " ".join(text.lower().split())


def _act_matches(retrieved_act: str, expected_act: str) -> bool:
    """Check whether a retrieved act name matches an expected act using aliases."""
    ra = _normalize(retrieved_act)
    ea = _normalize(expected_act)

    # Direct substring match
    if ea in ra or ra in ea:
        return True

    # Check aliases for the expected act
    aliases = _ACT_ALIASES.get(ea, [])
    for alias in aliases:
        if alias in ra:
            return True

    return False


def _fuzzy_precision_at_k(retrieved: List[str], expected: List[str], k: int) -> float:
    top_k = retrieved[:k]
    if not top_k:
        return 0.0
    hits = sum(1 for r in top_k if any(_act_matches(r, e) for e in expected))
    return hits / len(top_k)


def _fuzzy_recall_at_k(retrieved: List[str], expected: List[str], k: int) -> float:
    if not expected:
        return 0.0
    top_k = retrieved[:k]
    hits = sum(1 for e in expected if any(_act_matches(r, e) for r in top_k))
    return hits / len(expected)


def _fuzzy_f1_at_k(retrieved: List[str], expected: List[str], k: int) -> float:
    p = _fuzzy_precision_at_k(retrieved, expected, k)
    r = _fuzzy_recall_at_k(retrieved, expected, k)
    if p + r == 0:
        return 0.0
    return 2 * p * r / (p + r)


def _fuzzy_hit_rate(retrieved: List[str], expected: List[str], k: int) -> float:
    top_k = retrieved[:k]
    return 1.0 if any(_act_matches(r, e) for r in top_k for e in expected) else 0.0


def _fuzzy_mrr(retrieved: List[str], expected: List[str]) -> float:
    for i, r in enumerate(retrieved):
        if any(_act_matches(r, e) for e in expected):
            return 1.0 / (i + 1)
    return 0.0


# ---------------------------------------------------------------------------
# Single-query evaluation
# ---------------------------------------------------------------------------

def evaluate_retrieval(retrieval_results: List[Dict[str, Any]],
                       ground_truth: Dict[str, Any],
                       k: int = 10) -> Dict[str, float]:
    """Evaluate retrieval quality for a single query against ground truth."""
    # Extract act names and section numbers from retrieval results
    retrieved_acts = []
    retrieved_sections = []
    for r in retrieval_results:
        meta = r.get("metadata", {})
        act = meta.get("act_name", "")
        sec = meta.get("section_number", "")
        if act:
            retrieved_acts.append(act.lower())
        if sec:
            retrieved_sections.append(sec)

    expected_acts = [a.lower() for a in ground_truth.get("expected_acts", [])]
    expected_sections = ground_truth.get("expected_sections", [])

    return {
        "act_precision_at_k": _fuzzy_precision_at_k(retrieved_acts, expected_acts, k),
        "act_recall_at_k": _fuzzy_recall_at_k(retrieved_acts, expected_acts, k),
        "act_f1_at_k": _fuzzy_f1_at_k(retrieved_acts, expected_acts, k),
        "act_hit_rate": _fuzzy_hit_rate(retrieved_acts, expected_acts, k),
        "act_mrr": _fuzzy_mrr(retrieved_acts, expected_acts),
        "section_precision_at_k": precision_at_k(retrieved_sections, expected_sections, k),
        "section_recall_at_k": recall_at_k(retrieved_sections, expected_sections, k),
        "section_f1_at_k": f1_at_k(retrieved_sections, expected_sections, k),
        "section_hit_rate": hit_rate(retrieved_sections, expected_sections, k),
        "section_mrr": mean_reciprocal_rank(retrieved_sections, expected_sections),
    }


def evaluate_generation(response_text: str,
                        ground_truth: Dict[str, Any]) -> Dict[str, float]:
    """Evaluate LLM generation quality for a single query."""
    is_valid = json_validity(response_text)
    parsed = parse_response(response_text)

    return {
        "json_valid": 1.0 if is_valid else 0.0,
        "field_completeness": field_completeness(
            parsed, ground_truth.get("expected_fields", {})
        ),
        "keyword_coverage": keyword_coverage(
            parsed, ground_truth.get("expected_keywords", [])
        ),
        "hallucination_score": hallucination_score(
            parsed, ground_truth.get("expected_acts", [])
        ),
    }


def evaluate_single_query(
    query: str,
    retrieval_results: List[Dict[str, Any]],
    response_text: str,
    ground_truth: Dict[str, Any],
    retrieval_time: float,
    llm_time: float,
    total_time: float,
    k: int = 10,
) -> Dict[str, Any]:
    """Full evaluation for a single query."""
    retrieval_metrics = evaluate_retrieval(retrieval_results, ground_truth, k)
    generation_metrics = evaluate_generation(response_text, ground_truth)

    return {
        "id": ground_truth.get("id", "unknown"),
        "domain": ground_truth.get("domain", "unknown"),
        "difficulty": ground_truth.get("difficulty", "unknown"),
        "retrieval": retrieval_metrics,
        "generation": generation_metrics,
        "latency": {
            "retrieval_ms": retrieval_time * 1000,
            "llm_ms": llm_time * 1000,
            "total_ms": total_time * 1000,
        },
    }


# ---------------------------------------------------------------------------
# Aggregate metrics across entire benchmark
# ---------------------------------------------------------------------------

def aggregate_metrics(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute aggregate statistics from a list of per-query evaluation results."""
    n = len(results)
    if n == 0:
        return {}

    def _mean(key_path: str) -> float:
        """Average a nested metric across all results. key_path like 'retrieval.act_recall_at_k'."""
        parts = key_path.split(".")
        total = 0.0
        count = 0
        for r in results:
            val = r
            for p in parts:
                val = val.get(p, None) if isinstance(val, dict) else None
                if val is None:
                    break
            if val is not None:
                total += float(val)
                count += 1
        return total / count if count else 0.0

    agg = {
        "total_queries": n,
        "retrieval": {
            "mean_act_precision": _mean("retrieval.act_precision_at_k"),
            "mean_act_recall": _mean("retrieval.act_recall_at_k"),
            "mean_act_f1": _mean("retrieval.act_f1_at_k"),
            "mean_act_hit_rate": _mean("retrieval.act_hit_rate"),
            "mean_act_mrr": _mean("retrieval.act_mrr"),
            "mean_section_precision": _mean("retrieval.section_precision_at_k"),
            "mean_section_recall": _mean("retrieval.section_recall_at_k"),
            "mean_section_f1": _mean("retrieval.section_f1_at_k"),
            "mean_section_hit_rate": _mean("retrieval.section_hit_rate"),
            "mean_section_mrr": _mean("retrieval.section_mrr"),
        },
        "generation": {
            "json_validity_rate": _mean("generation.json_valid"),
            "mean_field_completeness": _mean("generation.field_completeness"),
            "mean_keyword_coverage": _mean("generation.keyword_coverage"),
            "mean_hallucination_score": _mean("generation.hallucination_score"),
        },
        "latency": {
            "mean_retrieval_ms": _mean("latency.retrieval_ms"),
            "mean_llm_ms": _mean("latency.llm_ms"),
            "mean_total_ms": _mean("latency.total_ms"),
        },
    }

    # Per-domain breakdown
    domains = set(r.get("domain", "unknown") for r in results)
    by_domain = {}
    for domain in sorted(domains):
        domain_results = [r for r in results if r.get("domain") == domain]
        by_domain[domain] = {
            "count": len(domain_results),
            "mean_act_recall": sum(
                r["retrieval"]["act_recall_at_k"] for r in domain_results
            ) / len(domain_results),
            "mean_section_recall": sum(
                r["retrieval"]["section_recall_at_k"] for r in domain_results
            ) / len(domain_results),
            "mean_keyword_coverage": sum(
                r["generation"]["keyword_coverage"] for r in domain_results
            ) / len(domain_results),
            "mean_hallucination": sum(
                r["generation"]["hallucination_score"] for r in domain_results
            ) / len(domain_results),
        }
    agg["by_domain"] = by_domain

    # Per-difficulty breakdown
    difficulties = set(r.get("difficulty", "unknown") for r in results)
    by_difficulty = {}
    for diff in sorted(difficulties):
        diff_results = [r for r in results if r.get("difficulty") == diff]
        by_difficulty[diff] = {
            "count": len(diff_results),
            "mean_act_recall": sum(
                r["retrieval"]["act_recall_at_k"] for r in diff_results
            ) / len(diff_results),
            "mean_keyword_coverage": sum(
                r["generation"]["keyword_coverage"] for r in diff_results
            ) / len(diff_results),
        }
    agg["by_difficulty"] = by_difficulty

    return agg


# ---------------------------------------------------------------------------
# Report generation
# ---------------------------------------------------------------------------

def save_evaluation_report(
    per_query_results: List[Dict[str, Any]],
    aggregate: Dict[str, Any],
    output_dir: str = None,
) -> str:
    """Save full evaluation report to JSON."""
    output_path = Path(output_dir or RAGConfig.METRICS_DIR)
    output_path.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_file = output_path / f"benchmark_report_{timestamp}.json"

    report = {
        "timestamp": datetime.now().isoformat(),
        "config": {
            "embedding_model": RAGConfig.EMBEDDING_MODEL,
            "reranker_model": RAGConfig.RERANKER_MODEL,
            "llm_model": RAGConfig.LLM_MODEL,
            "chunk_size": RAGConfig.CHUNK_SIZE,
            "chunk_overlap": RAGConfig.CHUNK_OVERLAP,
            "initial_k": RAGConfig.INITIAL_RETRIEVE_K,
            "final_k": RAGConfig.FINAL_RETRIEVE_K,
            "reranking_threshold": RAGConfig.RERANKING_THRESHOLD,
        },
        "aggregate": aggregate,
        "per_query": per_query_results,
    }

    with open(report_file, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    logger.info(f"Benchmark report saved to {report_file}")
    return str(report_file)


def print_summary(aggregate: Dict[str, Any]) -> None:
    """Print a human-readable summary of aggregate metrics."""
    print("\n" + "=" * 70)
    print("  BENCHMARK EVALUATION SUMMARY")
    print("=" * 70)

    print(f"\n  Total queries evaluated: {aggregate.get('total_queries', 0)}")

    ret = aggregate.get("retrieval", {})
    print("\n  RETRIEVAL METRICS:")
    print(f"    Act-level Precision@K:    {ret.get('mean_act_precision', 0):.4f}")
    print(f"    Act-level Recall@K:       {ret.get('mean_act_recall', 0):.4f}")
    print(f"    Act-level F1@K:           {ret.get('mean_act_f1', 0):.4f}")
    print(f"    Act-level Hit Rate:       {ret.get('mean_act_hit_rate', 0):.4f}")
    print(f"    Act-level MRR:            {ret.get('mean_act_mrr', 0):.4f}")
    print(f"    Section Precision@K:      {ret.get('mean_section_precision', 0):.4f}")
    print(f"    Section Recall@K:         {ret.get('mean_section_recall', 0):.4f}")
    print(f"    Section F1@K:             {ret.get('mean_section_f1', 0):.4f}")
    print(f"    Section Hit Rate:         {ret.get('mean_section_hit_rate', 0):.4f}")
    print(f"    Section MRR:              {ret.get('mean_section_mrr', 0):.4f}")

    gen = aggregate.get("generation", {})
    print("\n  GENERATION METRICS:")
    print(f"    JSON Validity Rate:       {gen.get('json_validity_rate', 0):.4f}")
    print(f"    Field Completeness:       {gen.get('mean_field_completeness', 0):.4f}")
    print(f"    Keyword Coverage:         {gen.get('mean_keyword_coverage', 0):.4f}")
    print(f"    Hallucination Score:      {gen.get('mean_hallucination_score', 0):.4f}")

    lat = aggregate.get("latency", {})
    print("\n  LATENCY:")
    print(f"    Mean Retrieval:           {lat.get('mean_retrieval_ms', 0):.1f} ms")
    print(f"    Mean LLM:                 {lat.get('mean_llm_ms', 0):.1f} ms")
    print(f"    Mean Total:               {lat.get('mean_total_ms', 0):.1f} ms")

    by_domain = aggregate.get("by_domain", {})
    if by_domain:
        print("\n  PER-DOMAIN BREAKDOWN:")
        print(f"    {'Domain':<25} {'N':>3}  {'ActRecall':>9}  {'SecRecall':>9}  {'KwCov':>7}  {'Halluc':>7}")
        print("    " + "-" * 65)
        for domain, stats in by_domain.items():
            print(
                f"    {domain:<25} {stats['count']:>3}  "
                f"{stats['mean_act_recall']:>9.4f}  "
                f"{stats['mean_section_recall']:>9.4f}  "
                f"{stats['mean_keyword_coverage']:>7.4f}  "
                f"{stats['mean_hallucination']:>7.4f}"
            )

    print("\n" + "=" * 70 + "\n")
