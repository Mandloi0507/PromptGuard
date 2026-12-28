"""
Server-controlled source provenance representation for PromptGuard 2.0 (Phase 2).

Trust classifications are assigned exclusively by application-controlled logic.
User-supplied text, file metadata, or conversation history can never elevate
their own trust level to APPLICATION_SYSTEM / SYSTEM_TRUSTED.
"""

from dataclasses import dataclass, field
import hashlib
import time
from typing import Any, Dict, Optional
import uuid

from .instrumentation import get_active_recorder


class SourceCategory:
    APPLICATION_SYSTEM = "APPLICATION_SYSTEM"
    USER_MESSAGE = "USER_MESSAGE"
    UPLOADED_DOCUMENT = "UPLOADED_DOCUMENT"
    UPLOADED_IMAGE = "UPLOADED_IMAGE"
    CONVERSATION_HISTORY = "CONVERSATION_HISTORY"
    MODEL_OUTPUT = "MODEL_OUTPUT"
    UNKNOWN_SOURCE = "UNKNOWN_SOURCE"


class TrustClassification:
    SYSTEM_TRUSTED = "SYSTEM_TRUSTED"
    UNTRUSTED_USER = "UNTRUSTED_USER"
    UNTRUSTED_EXTERNAL = "UNTRUSTED_EXTERNAL"
    UNTRUSTED_HISTORY = "UNTRUSTED_HISTORY"
    UNTRUSTED_OUTPUT = "UNTRUSTED_OUTPUT"
    UNKNOWN_UNTRUSTED = "UNKNOWN_UNTRUSTED"


_SERVER_TRUST_MAP = {
    SourceCategory.APPLICATION_SYSTEM: TrustClassification.SYSTEM_TRUSTED,
    SourceCategory.USER_MESSAGE: TrustClassification.UNTRUSTED_USER,
    SourceCategory.UPLOADED_DOCUMENT: TrustClassification.UNTRUSTED_EXTERNAL,
    SourceCategory.UPLOADED_IMAGE: TrustClassification.UNTRUSTED_EXTERNAL,
    SourceCategory.CONVERSATION_HISTORY: TrustClassification.UNTRUSTED_HISTORY,
    SourceCategory.MODEL_OUTPUT: TrustClassification.UNTRUSTED_OUTPUT,
    SourceCategory.UNKNOWN_SOURCE: TrustClassification.UNKNOWN_UNTRUSTED,
}


@dataclass
class ProvenanceRecord:
    """Structured provenance metadata for an analyzed input or artifact."""

    source_category: str
    input_modality: str
    source_id: str
    trust_classification: str
    content_hash: str
    session_id: str = ""
    turn_id: Optional[int] = None
    coverage_status: str = "COMPLETE"
    extraction_metadata: Dict[str, Any] = field(default_factory=dict)

    def is_trusted_system(self) -> bool:
        return (
            self.source_category == SourceCategory.APPLICATION_SYSTEM
            and self.trust_classification == TrustClassification.SYSTEM_TRUSTED
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "source_category": self.source_category,
            "input_modality": self.input_modality,
            "source_id": self.source_id,
            "trust_classification": self.trust_classification,
            "content_hash": self.content_hash,
            "session_id": self.session_id,
            "turn_id": self.turn_id,
            "coverage_status": self.coverage_status,
            "extraction_metadata": dict(self.extraction_metadata),
        }


def _sha256_text(content: Optional[str]) -> str:
    raw = (content or "").encode("utf-8", errors="replace")
    return hashlib.sha256(raw).hexdigest()


def build_provenance(
    *,
    source_category: str,
    input_modality: str,
    content_for_hash: Optional[str] = None,
    content_hash: Optional[str] = None,
    session_id: str = "",
    turn_id: Optional[int] = None,
    coverage_status: str = "COMPLETE",
    extraction_metadata: Optional[Dict[str, Any]] = None,
) -> ProvenanceRecord:
    """
    Construct a ProvenanceRecord with server-enforced trust classification.

    Any unrecognized source_category is coerced to UNKNOWN_SOURCE / UNKNOWN_UNTRUSTED.
    """
    t0 = time.perf_counter()
    if source_category not in _SERVER_TRUST_MAP:
        source_category = SourceCategory.UNKNOWN_SOURCE

    trust = _SERVER_TRUST_MAP[source_category]
    resolved_hash = content_hash or _sha256_text(content_for_hash)

    rec_obj = ProvenanceRecord(
        source_category=source_category,
        input_modality=input_modality,
        source_id=str(uuid.uuid4()),
        trust_classification=trust,
        content_hash=resolved_hash,
        session_id=str(session_id or "")[:64],
        turn_id=turn_id,
        coverage_status=coverage_status,
        extraction_metadata=dict(extraction_metadata or {}),
    )

    active_rec = get_active_recorder()
    if active_rec is not None:
        active_rec.add_stage_ms("provenance_processing_ms", (time.perf_counter() - t0) * 1000.0)

    return rec_obj
