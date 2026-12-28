from django.conf import settings
from django.db import models

class PromptLog(models.Model):
    EVENT_ANALYZE = "ANALYZE"
    EVENT_FIREWALL = "FIREWALL"
    EVENT_LLM_FORWARD = "LLM_FORWARD"
    EVENT_LLM_ERROR = "LLM_ERROR"

    EVENT_CHOICES = [
        (EVENT_ANALYZE, "Analyze only"),
        (EVENT_FIREWALL, "Firewall decision"),
        (EVENT_LLM_FORWARD, "Forwarded to LLM"),
        (EVENT_LLM_ERROR, "LLM adapter error"),
    ]

    request_id = models.CharField(max_length=36, db_index=True, blank=True)
    session_id = models.CharField(max_length=64, db_index=True, blank=True, default="")
    owner = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        null=True,
        blank=True,
        on_delete=models.SET_NULL,
        related_name="prompt_logs",
    )
    event_type = models.CharField(max_length=20, choices=EVENT_CHOICES, default=EVENT_ANALYZE)
    prompt = models.TextField()
    prompt_length = models.PositiveIntegerField(default=0)
    prompt_hash = models.CharField(max_length=64, db_index=True, blank=True)
    decision = models.CharField(max_length=10)
    threat_level = models.CharField(max_length=10)
    risk_score = models.IntegerField()
    attack_types = models.JSONField(default=list)
    reasons = models.JSONField(default=list)
    ai_reasoning = models.TextField(blank=True, default="")
    llm_used = models.CharField(max_length=50, blank=True, null=True)
    llm_response = models.TextField(blank=True, null=True)
    llm_error = models.TextField(blank=True, null=True)
    forwarded_to_llm = models.BooleanField(default=False)
    proceeded_after_warning = models.BooleanField(default=False)
    client_ip = models.GenericIPAddressField(blank=True, null=True)
    user_agent = models.TextField(blank=True)
    path = models.CharField(max_length=120, blank=True)
    processing_time_ms = models.FloatField(default=0.0)
    # Output scan fields — populated when output scanning runs on an LLM
    # response.  All nullable so existing rows and non-forwarded events
    # remain valid.
    output_decision = models.CharField(max_length=10, blank=True, default="")
    output_risk_score = models.IntegerField(blank=True, null=True)
    output_threat_level = models.CharField(max_length=10, blank=True, default="")
    output_attack_types = models.JSONField(default=list, blank=True)
    output_reasoning = models.JSONField(default=list, blank=True)
    output_fallback_used = models.BooleanField(default=False)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ['-created_at']
        indexes = [
            models.Index(fields=['event_type', '-created_at']),
            models.Index(fields=['decision', '-created_at']),
            models.Index(fields=['forwarded_to_llm', '-created_at']),
        ]

    def __str__(self):
        return f"[{self.event_type}:{self.decision}] {self.prompt[:60]}"


class SessionSecurityState(models.Model):
    """
    Per-session cumulative conversation-risk state for PromptGuard 2.0 (Phase 2/4).
    """
    session_id = models.CharField(max_length=64, unique=True, db_index=True)
    owner = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        null=True,
        blank=True,
        on_delete=models.SET_NULL,
        related_name="security_sessions",
    )
    principal = models.CharField(max_length=128, blank=True, default="")
    cumulative_risk = models.FloatField(default=0.0)
    previous_turn_risk = models.FloatField(default=0.0)
    turn_count = models.PositiveIntegerField(default=0)
    version = models.PositiveIntegerField(default=1)
    last_event_id = models.CharField(max_length=64, blank=True, default="")
    model_config_version = models.CharField(max_length=64, blank=True, default="phase4-v1")
    updated_at = models.DateTimeField(auto_now=True)
    expires_at = models.DateTimeField(db_index=True)

    class Meta:
        ordering = ['-updated_at']

    def __str__(self):
        return f"[Session:{self.session_id[:16]}] C_t={self.cumulative_risk:.1f} turns={self.turn_count}"


class ProcessedSessionEvent(models.Model):
    """Tracks processed (session_id, event_id) pairs to prevent immediate and delayed duplicates."""
    session_id = models.CharField(max_length=64, db_index=True)
    event_id = models.CharField(max_length=64)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        unique_together = (("session_id", "event_id"),)


class PromptGuardAPIToken(models.Model):
    """Hashed machine API token with revocation support (never stored in plaintext)."""
    user = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.CASCADE,
        related_name="pg_api_tokens",
    )
    name = models.CharField(max_length=64)
    token_prefix = models.CharField(max_length=12)
    token_hash = models.CharField(max_length=64, unique=True, db_index=True)
    is_active = models.BooleanField(default=True)
    created_at = models.DateTimeField(auto_now_add=True)
    revoked_at = models.DateTimeField(null=True, blank=True)

    def __str__(self):
        return f"{self.user.username}:{self.name} ({self.token_prefix}...)"


class UsedConfirmationNonce(models.Model):
    """One-time-use nonce store preventing replay of signed WARN/DEFER confirmations."""
    nonce = models.CharField(max_length=64, unique=True, db_index=True)
    user = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        null=True,
        blank=True,
        on_delete=models.SET_NULL,
    )
    expires_at = models.DateTimeField(db_index=True)
    created_at = models.DateTimeField(auto_now_add=True)
