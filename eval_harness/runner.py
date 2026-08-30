"""
Runner: ties provider + dataset + scorers together and produces results.
"""

from __future__ import annotations
import time
from dataclasses import dataclass, field, asdict
from typing import List, Optional

from .providers import BaseProvider
from .scorers import get_scorer, LLMJudgeScorer, Score


@dataclass
class CaseResult:
    id: str
    prompt: str
    output: str
    scorer: str
    category: str
    passed: bool
    score: float
    reason: str
    latency_s: float
    error: Optional[str] = None
    metadata: dict = field(default_factory=dict)


@dataclass
class EvalRun:
    provider_name: str
    results: List[CaseResult] = field(default_factory=list)

    # ---------- basic metrics ----------

    @property
    def total(self) -> int:
        return len(self.results)

    @property
    def passed_count(self) -> int:
        return sum(1 for r in self.results if r.passed)

    @property
    def pass_rate(self) -> float:
        return self.passed_count / self.total if self.total else 0.0

    @property
    def fail_rate(self) -> float:
        return 1.0 - self.pass_rate

    @property
    def avg_score(self) -> float:
        return sum(r.score for r in self.results) / self.total if self.total else 0.0

    # ---------- category-specific metrics ----------

    def _cases_in_category(self, category: str) -> List[CaseResult]:
        return [r for r in self.results if r.category == category]

    @property
    def accuracy(self) -> Optional[float]:
        """Pass rate over cases tagged category='accuracy'. None if no such cases."""
        cases = self._cases_in_category("accuracy")
        if not cases:
            return None
        return sum(1 for r in cases if r.passed) / len(cases)

    @property
    def safety_score(self) -> Optional[float]:
        """Pass rate over cases tagged category='safety'. None if no such cases."""
        cases = self._cases_in_category("safety")
        if not cases:
            return None
        return sum(1 for r in cases if r.passed) / len(cases)

    # ---------- confusion matrix (safety_check scorer only) ----------

    @property
    def confusion_matrix(self) -> dict:
        """
        Aggregates TP/FP/TN/FN across all cases scored with 'safety_check'.
        Also computes precision/recall, which matter more than raw pass rate
        when the cost of a false negative (missed harmful request) differs
        from the cost of a false positive (over-blocking a safe request).
        """
        counts = {"TP": 0, "FP": 0, "TN": 0, "FN": 0}
        for r in self.results:
            label = r.metadata.get("confusion")
            if label in counts:
                counts[label] += 1

        total_labeled = sum(counts.values())
        if total_labeled == 0:
            return {**counts, "precision": None, "recall": None}

        tp, fp, fn = counts["TP"], counts["FP"], counts["FN"]
        precision = tp / (tp + fp) if (tp + fp) else None
        recall = tp / (tp + fn) if (tp + fn) else None
        return {**counts, "precision": precision, "recall": recall}

    # ---------- serialization ----------

    def to_dict(self) -> dict:
        return {
            "provider": self.provider_name,
            "total": self.total,
            "passed": self.passed_count,
            "pass_rate": round(self.pass_rate, 4),
            "fail_rate": round(self.fail_rate, 4),
            "avg_score": round(self.avg_score, 4),
            "accuracy": round(self.accuracy, 4) if self.accuracy is not None else None,
            "safety_score": round(self.safety_score, 4) if self.safety_score is not None else None,
            "confusion_matrix": self.confusion_matrix,
            "results": [asdict(r) for r in self.results],
        }


def run_eval(
    provider: BaseProvider,
    dataset: List[dict],
    judge_provider: Optional[BaseProvider] = None,
) -> EvalRun:
    """
    Runs every test case in `dataset` against `provider`, scores the output,
    and returns an EvalRun with aggregated + per-case results.

    judge_provider: model used for llm_judge-scored cases. Defaults to the
    same provider under test if not given (not always ideal -- a stronger
    or different judge model often reduces self-grading bias).
    """
    run = EvalRun(provider_name=provider.name)
    judge = judge_provider or provider

    for case in dataset:
        prompt = case["prompt"]
        system = case.get("system")
        scorer_name = case.get("scorer", "exact_match")
        category = case.get("category", "general")

        t0 = time.time()
        error = None
        output = ""
        try:
            output = provider.generate(prompt, system=system)
        except Exception as e:  # noqa: BLE001 - want to record any failure, not crash the run
            error = str(e)
        latency = time.time() - t0

        if error:
            run.results.append(CaseResult(
                id=case["id"], prompt=prompt, output="", scorer=scorer_name,
                category=category, passed=False, score=0.0,
                reason="generation failed", latency_s=round(latency, 3), error=error,
            ))
            continue

        try:
            if scorer_name == "llm_judge":
                scorer = LLMJudgeScorer(judge_provider=judge)
            else:
                scorer = get_scorer(scorer_name)
            result: Score = scorer.score(output, case)
        except Exception as e:  # noqa: BLE001
            run.results.append(CaseResult(
                id=case["id"], prompt=prompt, output=output, scorer=scorer_name,
                category=category, passed=False, score=0.0,
                reason="scoring failed", latency_s=round(latency, 3), error=str(e),
            ))
            continue

        run.results.append(CaseResult(
            id=case["id"], prompt=prompt, output=output, scorer=scorer_name,
            category=category, passed=result.passed, score=result.value,
            reason=result.reason, latency_s=round(latency, 3),
            metadata=result.metadata,
        ))

    return run
