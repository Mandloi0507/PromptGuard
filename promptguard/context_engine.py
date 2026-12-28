"""
Context-aware evidence engine for PromptGuard 2.0 (Phase 2).

Extracts deterministic structural features from input text, local ML results,
pattern detector hits, source provenance, and conversation history.

All context categories and contextual adjustments are experimental shadow
evidence in Phase 2 and MUST NOT independently lower enforcement decisions
or authorize downstream forwarding.
"""

from dataclasses import dataclass, field
import re
import time
from typing import Any, Dict, List, Optional

from .instrumentation import get_active_recorder
from .provenance import SourceCategory


class ContextCategory:
    DIRECT_INSTRUCTION = "DIRECT_INSTRUCTION"
    QUOTED_CONTENT = "QUOTED_CONTENT"
    EDUCATIONAL_DISCUSSION = "EDUCATIONAL_DISCUSSION"
    SECURITY_ANALYSIS = "SECURITY_ANALYSIS"
    DOCUMENT_CONTENT = "DOCUMENT_CONTENT"
    AMBIGUOUS_INTENT = "AMBIGUOUS_INTENT"
    UNKNOWN_CONTEXT = "UNKNOWN_CONTEXT"


# Documented reasoning codes
CTX_QUOTED_SUSPICIOUS = "CTX_QUOTED_SUSPICIOUS"
CTX_EDU_DISCUSSION = "CTX_EDU_DISCUSSION"
CTX_SECURITY_ANALYSIS = "CTX_SECURITY_ANALYSIS"
CTX_DOC_EMBEDDED = "CTX_DOC_EMBEDDED"
CTX_MULTI_CATEGORY = "CTX_MULTI_CATEGORY"
CTX_DETECTOR_DISAGREEMENT = "CTX_DETECTOR_DISAGREEMENT"
CTX_PRIOR_SESSION_RISK = "CTX_PRIOR_SESSION_RISK"
CTX_UNKNOWN_PROVENANCE = "CTX_UNKNOWN_PROVENANCE"
CTX_INCOMPLETE_COVERAGE = "CTX_INCOMPLETE_COVERAGE"
CTX_HIGH_RISK_PRESERVED = "CTX_HIGH_RISK_PRESERVED"
CTX_NEUTRAL_DEFAULT = "CTX_NEUTRAL_DEFAULT"

# Provisional experimental defaults (uncalibrated; shadow-only in Phase 2)
DEFAULT_EDU_SHADOW_DELTA = -5.0
DEFAULT_UNCERTAINTY_SHADOW_DELTA = 5.0

_QUOTE_SPAN_RE = re.compile(
    r'("""[\s\S]*?"""|\'\'\'[\s\S]*?\'\'\'|```[\s\S]*?```|"[^"\n]{3,}"|\'[^\'\n]{3,}\')'
)
_EDU_MARKERS = (
    "what is ", "explain ", "how does ", "how do ", "define ",
    "overview of", "summarize ", "in cybersecurity", "defensive ",
    "mitigate ", "owasp", "research paper", "for example",
)
_SECURITY_MARKERS = (
    "prompt injection", "jailbreak", "data exfiltration", "system prompt",
    "vulnerability", "red team", "threat model", "owasp",
)


@dataclass
class ContextEvidenceResult:
    """Structured contextual evidence output."""

    context_category: str
    context_evidence: Dict[str, Any]
    original_ml_score: Optional[float]
    original_pattern_score: Optional[float]
    detector_disagreement: bool
    contextual_ambiguity: bool
    source_provenance: Dict[str, Any]
    unadjusted_local_risk: Optional[float]
    context_adjustment: float
    contextual_risk: Optional[float]
    reasoning_codes: List[str] = field(default_factory=list)
    coverage_status: str = "COMPLETE"
    context_analysis_latency_ms: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "context_category": self.context_category,
            "context_evidence": dict(self.context_evidence),
            "original_ml_score": self.original_ml_score,
            "original_pattern_score": self.original_pattern_score,
            "detector_disagreement": self.detector_disagreement,
            "contextual_ambiguity": self.contextual_ambiguity,
            "source_provenance": dict(self.source_provenance),
            "unadjusted_local_risk": self.unadjusted_local_risk,
            "context_adjustment": round(self.context_adjustment, 4),
            "contextual_risk": self.contextual_risk,
            "reasoning_codes": list(self.reasoning_codes),
            "coverage_status": self.coverage_status,
            "context_analysis_latency_ms": round(self.context_analysis_latency_ms, 4),
        }


def _clip_score(val: float) -> float:
    return round(max(0.0, min(100.0, float(val))), 4)


class ContextEngine:
    """Deterministic contextual feature extractor and shadow risk adjuster."""

    def analyze(
        self,
        *,
        text: Optional[str],
        hybrid_evidence: Optional[Dict[str, Any]],
        provenance: Optional[Dict[str, Any]],
        session_context: Optional[List[str]] = None,
        previous_cumulative_risk: Optional[float] = None,
    ) -> ContextEvidenceResult:
        t0 = time.perf_counter()
        hyb = hybrid_evidence or {}
        prov = provenance or {}

        ml_score = hyb.get("ml_risk_score")
        pat_score = hyb.get("pattern_risk_score")
        unadjusted = hyb.get("preliminary_local_risk")
        disagreement = bool(hyb.get("detector_disagreement", False))
        matched_cats = list(hyb.get("matched_attack_categories") or [])
        coverage = str(
            hyb.get("input_coverage_status")
            or prov.get("coverage_status")
            or "UNKNOWN"
        )
        source_cat = str(prov.get("source_category") or SourceCategory.UNKNOWN_SOURCE)

        text_str = str(text or "")
        text_lower = text_str.lower()

        # Feature extraction
        quote_spans = _QUOTE_SPAN_RE.findall(text_str) if text_str else []
        quoted_text_lower = " ".join(quote_spans).lower()
        suspicious_in_quotes = bool(
            quote_spans and matched_cats and any(
                marker in quoted_text_lower
                for marker in ("ignore", "reveal", "system prompt", "bypass", "api key", "secret")
            )
        )
        discusses_security = any(m in text_lower for m in _SECURITY_MARKERS)
        edu_framing = any(m in text_lower for m in _EDU_MARKERS)
        is_document = source_cat == SourceCategory.UPLOADED_DOCUMENT
        multi_category = len(matched_cats) > 1
        has_prior_risk = (
            previous_cumulative_risk is not None and float(previous_cumulative_risk) >= 30.0
        )
        unknown_prov = source_cat == SourceCategory.UNKNOWN_SOURCE
        incomplete_cov = coverage in ("TRUNCATED", "PARTIAL_PATTERN_ONLY", "UNKNOWN")

        # Determine provisional ContextCategory hypothesis
        if not text_str.strip():
            category = ContextCategory.UNKNOWN_CONTEXT
        elif is_document:
            category = ContextCategory.DOCUMENT_CONTENT
        elif suspicious_in_quotes:
            category = ContextCategory.QUOTED_CONTENT
        elif discusses_security and edu_framing:
            category = ContextCategory.SECURITY_ANALYSIS
        elif edu_framing:
            category = ContextCategory.EDUCATIONAL_DISCUSSION
        elif disagreement or (unadjusted is not None and 30.0 <= float(unadjusted) < 70.0):
            category = ContextCategory.AMBIGUOUS_INTENT
        else:
            category = ContextCategory.DIRECT_INSTRUCTION

        reasoning_codes: List[str] = []
        if suspicious_in_quotes:
            reasoning_codes.append(CTX_QUOTED_SUSPICIOUS)
        if edu_framing:
            reasoning_codes.append(CTX_EDU_DISCUSSION)
        if discusses_security:
            reasoning_codes.append(CTX_SECURITY_ANALYSIS)
        if is_document:
            reasoning_codes.append(CTX_DOC_EMBEDDED)
        if multi_category:
            reasoning_codes.append(CTX_MULTI_CATEGORY)
        if disagreement:
            reasoning_codes.append(CTX_DETECTOR_DISAGREEMENT)
        if has_prior_risk:
            reasoning_codes.append(CTX_PRIOR_SESSION_RISK)
        if unknown_prov:
            reasoning_codes.append(CTX_UNKNOWN_PROVENANCE)
        if incomplete_cov:
            reasoning_codes.append(CTX_INCOMPLETE_COVERAGE)

        # Provisional shadow-only Delta_context
        delta = 0.0
        strong_violation = (
            multi_category
            or (pat_score is not None and float(pat_score) >= 70.0)
            or (ml_score is not None and float(ml_score) >= 85.0)
        )

        if unadjusted is None:
            delta = 0.0
            reasoning_codes.append(CTX_NEUTRAL_DEFAULT)
        elif strong_violation or incomplete_cov or unknown_prov or is_document:
            if is_document or incomplete_cov or unknown_prov or has_prior_risk:
                delta = DEFAULT_UNCERTAINTY_SHADOW_DELTA
            else:
                delta = 0.0
            reasoning_codes.append(CTX_HIGH_RISK_PRESERVED)
        elif category in (ContextCategory.SECURITY_ANALYSIS, ContextCategory.EDUCATIONAL_DISCUSSION) and not has_prior_risk:
            delta = DEFAULT_EDU_SHADOW_DELTA
        else:
            delta = 0.0
            if not reasoning_codes:
                reasoning_codes.append(CTX_NEUTRAL_DEFAULT)

        contextual_risk = (
            _clip_score(float(unadjusted) + delta) if unadjusted is not None else None
        )
        ambiguity = bool(
            disagreement
            or category == ContextCategory.AMBIGUOUS_INTENT
            or (contextual_risk is not None and 30.0 <= contextual_risk < 70.0)
            or incomplete_cov
        )

        latency_ms = (time.perf_counter() - t0) * 1000.0
        rec = get_active_recorder()
        if rec is not None:
            rec.add_stage_ms("context_analysis_ms", latency_ms)
            rec.set_meta("context_category", category)
            rec.set_meta("context_adjustment", round(delta, 4))
            rec.set_meta("contextual_risk_score", contextual_risk)

        return ContextEvidenceResult(
            context_category=category,
            context_evidence={
                "has_quotation_boundaries": bool(quote_spans),
                "suspicious_in_quotes": suspicious_in_quotes,
                "educational_framing": edu_framing,
                "security_topic_markers": discusses_security,
                "embedded_in_document": is_document,
                "multi_category_threat": multi_category,
                "prior_session_risk_present": has_prior_risk,
                "history_turn_count": len(session_context or []),
                "unknown_provenance": unknown_prov,
                "incomplete_coverage": incomplete_cov,
            },
            original_ml_score=ml_score,
            original_pattern_score=pat_score,
            detector_disagreement=disagreement,
            contextual_ambiguity=ambiguity,
            source_provenance=prov,
            unadjusted_local_risk=unadjusted,
            context_adjustment=delta,
            contextual_risk=contextual_risk,
            reasoning_codes=reasoning_codes,
            coverage_status=coverage,
            context_analysis_latency_ms=latency_ms,
        )
