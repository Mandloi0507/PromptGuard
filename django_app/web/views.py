import csv
import json
from collections import defaultdict
from io import StringIO

from django.conf import settings
from django.contrib.auth import login as auth_login, logout as auth_logout
from django.contrib.auth.forms import AuthenticationForm
from django.shortcuts import redirect, render
from django.http import HttpResponse, JsonResponse
from django.db.models import Avg, Count
from django.db.models.functions import TruncDate
from django.utils import timezone
from django.views.decorators.csrf import ensure_csrf_cookie
from django.views.decorators.http import require_http_methods
from api.auth import ROLE_ADMIN, authenticate_request, get_user_role
from api.models import PromptLog


def _scoped_logs_for_user(request):
    user, role, authenticated = authenticate_request(request)
    if not authenticated:
        return None, role, False
    qs = PromptLog.objects.all()
    if getattr(settings, "PROMPTGUARD_REQUIRE_AUTH", True) and role != ROLE_ADMIN and user is not None:
        qs = qs.filter(owner=user)
    return qs, role, True


@require_http_methods(["GET", "POST"])
def login_view(request):
    if request.method == "POST":
        form = AuthenticationForm(request, data=request.POST)
        if form.is_valid():
            auth_login(request, form.get_user())
            return redirect(request.GET.get("next") or "dashboard")
    else:
        form = AuthenticationForm(request)
    return HttpResponse(
        f"<html><body><h2>PromptGuard Login</h2><form method='post'>"
        f"<input type='hidden' name='csrfmiddlewaretoken' value=''>"
        f"{form.as_p()}<button type='submit'>Sign in</button></form></body></html>"
        if False else render(request, 'landing.html', {'login_form': form}).content
    )


@require_http_methods(["POST", "GET"])
def logout_view(request):
    auth_logout(request)
    return redirect("landing")


@ensure_csrf_cookie
def landing(request):
    return render(request, 'landing.html')


@ensure_csrf_cookie
def analyser(request):
    return render(request, 'analyser.html')


@ensure_csrf_cookie
def firewall(request):
    return render(request, 'firewall.html')


def dashboard(request):
    logs, role, ok = _scoped_logs_for_user(request)
    if not ok:
        return redirect(f"{settings.LOGIN_URL}?next={request.path}")
    total = logs.count()
    blocked = logs.filter(decision='BLOCK').count()
    warned = logs.filter(decision='WARN').count()
    allowed = logs.filter(decision='ALLOW').count()
    forwarded = logs.filter(forwarded_to_llm=True).count()
    overrides = logs.filter(proceeded_after_warning=True).count()
    llm_errors = logs.filter(event_type=PromptLog.EVENT_LLM_ERROR).count()
    block_pct = round((blocked / total * 100) if total else 0)
    avg_score = logs.aggregate(avg=Avg('risk_score'))['avg'] or 0

    # --- Chart data: attack types breakdown ---
    attack_type_counts = {}
    for log in logs.exclude(attack_types=[]).values_list('attack_types', flat=True):
        if isinstance(log, list):
            for at in log:
                attack_type_counts[at] = attack_type_counts.get(at, 0) + 1

    # Sort by count descending, take top 8
    sorted_attacks = sorted(attack_type_counts.items(), key=lambda x: x[1], reverse=True)[:8]
    attack_labels = [a[0].replace('_', ' ').title() for a in sorted_attacks]
    attack_values = [a[1] for a in sorted_attacks]

    # --- Chart data: decisions over recent days ---
    daily = defaultdict(lambda: {'BLOCK': 0, 'WARN': 0, 'ALLOW': 0})
    for log in logs.values('created_at', 'decision'):
        day_key = log['created_at'].strftime('%b %d')
        daily[day_key][log['decision']] += 1

    daily_labels = list(daily.keys())[-14:]  # Last 14 days
    daily_block = [daily[d]['BLOCK'] for d in daily_labels]
    daily_warn = [daily[d]['WARN'] for d in daily_labels]
    daily_allow = [daily[d]['ALLOW'] for d in daily_labels]

    # --- Chart data: risk score distribution ---
    score_buckets = {'0-19': 0, '20-39': 0, '40-59': 0, '60-79': 0, '80-100': 0}
    for score in logs.values_list('risk_score', flat=True):
        if score < 20:
            score_buckets['0-19'] += 1
        elif score < 40:
            score_buckets['20-39'] += 1
        elif score < 60:
            score_buckets['40-59'] += 1
        elif score < 80:
            score_buckets['60-79'] += 1
        else:
            score_buckets['80-100'] += 1

    context = {
        'total': total,
        'blocked': blocked,
        'warned': warned,
        'allowed': allowed,
        'forwarded': forwarded,
        'overrides': overrides,
        'llm_errors': llm_errors,
        'block_pct': block_pct,
        'avg_score': round(avg_score, 1),
        'recent': logs[:20],
        # Chart data (serialized to JSON for Chart.js)
        'chart_decisions': json.dumps([allowed, warned, blocked]),
        'chart_attack_labels': json.dumps(attack_labels),
        'chart_attack_values': json.dumps(attack_values),
        'chart_daily_labels': json.dumps(daily_labels),
        'chart_daily_block': json.dumps(daily_block),
        'chart_daily_warn': json.dumps(daily_warn),
        'chart_daily_allow': json.dumps(daily_allow),
        'chart_score_labels': json.dumps(list(score_buckets.keys())),
        'chart_score_values': json.dumps(list(score_buckets.values())),
    }
    return render(request, 'dashboard.html', context)


@require_http_methods(["GET"])
def export_logs(request):
    """Export audit logs as CSV or JSON."""
    logs, role, ok = _scoped_logs_for_user(request)
    if not ok:
        return JsonResponse({"error": "Authentication required"}, status=401)
    fmt = request.GET.get('format', 'csv').lower()
    decision_filter = request.GET.get('decision', '').upper()
    event_filter = request.GET.get('event', '').upper()
    if decision_filter in ('ALLOW', 'WARN', 'BLOCK'):
        logs = logs.filter(decision=decision_filter)
    if event_filter in ('ANALYZE', 'FIREWALL', 'LLM_FORWARD', 'LLM_ERROR'):
        logs = logs.filter(event_type=event_filter)

    fields = [
        'request_id', 'event_type', 'decision', 'risk_score', 'threat_level',
        'attack_types', 'reasons', 'ai_reasoning', 'prompt', 'prompt_length',
        'llm_used', 'forwarded_to_llm', 'proceeded_after_warning',
        'output_decision', 'output_risk_score', 'output_threat_level',
        'output_attack_types', 'output_reasoning', 'output_fallback_used',
        'client_ip', 'processing_time_ms', 'created_at',
    ]

    if fmt == 'json':
        data = []
        for log in logs.values(*fields):
            log['created_at'] = log['created_at'].isoformat() if log.get('created_at') else None
            data.append(log)
        response = HttpResponse(
            json.dumps(data, indent=2, default=str),
            content_type='application/json',
        )
        response['Content-Disposition'] = 'attachment; filename="promptguard_audit_logs.json"'
        return response

    # CSV export (default)
    output = StringIO()
    writer = csv.DictWriter(output, fieldnames=fields)
    writer.writeheader()
    for log in logs.values(*fields):
        log['created_at'] = log['created_at'].isoformat() if log.get('created_at') else ''
        log['attack_types'] = ', '.join(log.get('attack_types') or [])
        log['reasons'] = ' | '.join(log.get('reasons') or [])
        log['output_attack_types'] = ', '.join(log.get('output_attack_types') or [])
        log['output_reasoning'] = ' | '.join(log.get('output_reasoning') or [])
        writer.writerow(log)

    response = HttpResponse(output.getvalue(), content_type='text/csv')
    response['Content-Disposition'] = 'attachment; filename="promptguard_audit_logs.csv"'
    return response


@require_http_methods(["GET"])
def trend_data(request):
    """Return prompt-detection trend data grouped by date and decision.

    Query params
    ------------
    days : "7", "30", or "all" (default "30")
    decision : "ALLOW" | "WARN" | "BLOCK" (optional)
    event : "ANALYZE" | "FIREWALL" | "LLM_FORWARD" | "LLM_ERROR" (optional)
    flow : "forwarded" | "held" | "override" | "error" (optional)
    """
    from datetime import timedelta as _td

    days_param = request.GET.get('days', '30')
    decision_filter = request.GET.get('decision', '').upper()
    event_filter = request.GET.get('event', '').upper()
    flow_filter = request.GET.get('flow', '').lower()

    logs, role, ok = _scoped_logs_for_user(request)
    if not ok:
        return JsonResponse({"error": "Authentication required"}, status=401)

    # Date-range filter
    if days_param != 'all':
        try:
            num_days = int(days_param)
        except (ValueError, TypeError):
            num_days = 30
        cutoff = timezone.now() - _td(days=num_days)
        logs = logs.filter(created_at__gte=cutoff)

    # Decision filter
    if decision_filter in ('ALLOW', 'WARN', 'BLOCK'):
        logs = logs.filter(decision=decision_filter)

    # Event-type filter
    if event_filter in ('ANALYZE', 'FIREWALL', 'LLM_FORWARD', 'LLM_ERROR'):
        logs = logs.filter(event_type=event_filter)

    # Processing-flow filter
    if flow_filter == 'forwarded':
        logs = logs.filter(forwarded_to_llm=True)
    elif flow_filter == 'held':
        logs = logs.filter(forwarded_to_llm=False)
    elif flow_filter == 'override':
        logs = logs.filter(proceeded_after_warning=True)
    elif flow_filter == 'error':
        logs = logs.filter(event_type=PromptLog.EVENT_LLM_ERROR)

    # Single aggregation query: GROUP BY (date, decision)
    rows = (
        logs
        .annotate(date=TruncDate('created_at'))
        .values('date', 'decision')
        .annotate(count=Count('id'))
        .order_by('date')
    )

    # Pivot into {date_str: {ALLOW, WARN, BLOCK}}
    daily = defaultdict(lambda: {'ALLOW': 0, 'WARN': 0, 'BLOCK': 0})
    for row in rows:
        if row['date'] is None:
            continue
        day_str = row['date'].strftime('%Y-%m-%d')
        dec = row['decision']
        if dec in ('ALLOW', 'WARN', 'BLOCK'):
            daily[day_str][dec] = row['count']

    labels = sorted(daily.keys())
    return JsonResponse({
        'labels': labels,
        'allow': [daily[d]['ALLOW'] for d in labels],
        'warn': [daily[d]['WARN'] for d in labels],
        'block': [daily[d]['BLOCK'] for d in labels],
    })

