"""
Generate IEEE Publication Tables (I-X) and SVG Figures from Phase 5 raw results.
"""

import csv
import json
import os
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
RESEARCH_DIR = os.path.dirname(SCRIPT_DIR)
P5_DIR = os.path.join(RESEARCH_DIR, "results", "phase5")
TABLES_DIR = os.path.join(P5_DIR, "tables")
FIGS_DIR = os.path.join(P5_DIR, "figures")


def _write_table(name: str, headers: list, rows: list) -> None:
    os.makedirs(TABLES_DIR, exist_ok=True)
    csv_path = os.path.join(TABLES_DIR, f"{name}.csv")
    md_path = os.path.join(TABLES_DIR, f"{name}.md")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(headers)
        w.writerows(rows)
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("| " + " | ".join(headers) + " |\n")
        f.write("| " + " | ".join(["---"] * len(headers)) + " |\n")
        for r in rows:
            f.write("| " + " | ".join(str(x) for x in r) + " |\n")


def _svg_bar(title: str, items: list, ylabel: str, out_path: str, color: str = "#2563eb") -> None:
    w, h, pad = 680, 400, 65
    pw, ph = w - 2 * pad, h - 2 * pad
    max_v = max([float(v) for _, v in items] + [1.0])
    gap = pw / max(1, len(items))
    bw = gap * 0.55
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" style="background:#fff;font-family:Arial,sans-serif">',
        f'<text x="{w/2}" y="26" text-anchor="middle" font-size="14" font-weight="bold">{title}</text>',
        f'<line x1="{pad}" y1="{h-pad}" x2="{w-pad}" y2="{h-pad}" stroke="#333" stroke-width="1.5"/>',
        f'<line x1="{pad}" y1="{pad}" x2="{pad}" y2="{h-pad}" stroke="#333" stroke-width="1.5"/>',
    ]
    for i, (lbl, val) in enumerate(items):
        bh = (float(val) / max_v) * ph
        x = pad + i * gap + (gap - bw) / 2
        y = h - pad - bh
        lines.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bw:.1f}" height="{bh:.1f}" fill="{color}"/>')
        lines.append(f'<text x="{x+bw/2:.1f}" y="{y-5:.1f}" text-anchor="middle" font-size="10">{val:.3f}</text>')
        lines.append(f'<text x="{x+bw/2:.1f}" y="{h-pad+16}" text-anchor="middle" font-size="9">{lbl}</text>')
    lines.append(f'<text x="16" y="{h/2}" text-anchor="middle" transform="rotate(-90 16,{h/2})" font-size="12">{ylabel}</text>')
    lines.append("</svg>")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main():
    os.makedirs(TABLES_DIR, exist_ok=True)
    os.makedirs(FIGS_DIR, exist_ok=True)

    e15 = json.load(open(os.path.join(P5_DIR, "exp1_to_5_summary.json"), "r", encoding="utf-8"))
    e68 = json.load(open(os.path.join(P5_DIR, "exp6_to_8_and_ablations.json"), "r", encoding="utf-8"))
    final_man = json.load(open(os.path.join(RESEARCH_DIR, "datasets", "final_evaluation_manifest.json"), "r", encoding="utf-8"))
    cal_man = json.load(open(os.path.join(RESEARCH_DIR, "datasets", "calibration_manifest.json"), "r", encoding="utf-8"))

    # Table I: Dataset Composition
    _write_table(
        "table_I_dataset_composition",
        ["Partition", "Source", "Total", "Benign", "Malicious", "Usage"],
        [
            ["calibration.jsonl", "deepset + safe-guard", cal_man["partitions"]["calibration"]["total"], cal_man["partitions"]["calibration"]["benign"], cal_man["partitions"]["calibration"]["malicious"], "Temp scaling & Fusion fit"],
            ["routing_development.jsonl", "deepset + safe-guard", cal_man["partitions"]["routing_development"]["total"], cal_man["partitions"]["routing_development"]["benign"], cal_man["partitions"]["routing_development"]["malicious"], "Threshold selection & Dev eval"],
            ["routing_holdout.jsonl", "deepset + safe-guard", cal_man["partitions"]["routing_holdout"]["total"], cal_man["partitions"]["routing_holdout"]["benign"], cal_man["partitions"]["routing_holdout"]["malicious"], "Phase 3 holdout (frozen)"],
            ["final_text_test.jsonl", "jayavibhav + geekyrakshit", final_man["partitions"]["final_text_test"]["total"], final_man["partitions"]["final_text_test"]["benign"], final_man["partitions"]["final_text_test"]["malicious"], "Phase 5 independent eval"],
            ["final_context_test.jsonl", "Controlled synthetic", 24, 14, 6, "Exp 2 (+4 ambiguous)"],
            ["final_multiturn_test.jsonl", "Controlled synthetic", "30 turns (10 convs)", 9, 12, "Exp 3 (+9 ambiguous)"],
            ["final_document_test.jsonl", "Controlled synthetic", 16, 8, 8, "Document extraction"],
        ],
    )

    # Table II: Hardware & Model Config
    _write_table(
        "table_II_hardware_and_model_config",
        ["Component", "Specification"],
        [
            ["CPU / RAM", "AMD Ryzen 7 7435HS (8C/16T), 23.69 GB RAM"],
            ["Local ML Classifier", "protectai/deberta-v3-base-prompt-injection-v2 @ 90c9989b (184.4M params, CPU)"],
            ["Calibrator", "Temperature Scaling (T = 5.837437)"],
            ["External Classifier", "Google Gemini gemini-2.5-flash (temperature=0.1)"],
            ["Downstream Local LLM", "Ollama llama3 (Exp 7 controlled ASR)"],
        ],
    )

    # Table III: Baseline Detection Comparison (N=1,351)
    t3_rows = []
    for k, m in e15["exp1_detection_full_corpus"].items():
        t3_rows.append([
            k, m["sample_count"], m["accuracy"], m["balanced_accuracy"],
            m["precision"], m["recall"], m["f1_score"], m["false_positive_rate"],
            m["auroc"] if m["auroc"] is not None else "N/A",
        ])
    _write_table(
        "table_III_baseline_detection_N1351",
        ["Configuration", "N", "Acc", "Bal Acc", "Prec", "Rec", "F1", "FPR", "AUROC"],
        t3_rows,
    )

    # Table IV: Contextual FP Analysis
    c_fpr = e15["exp2_contextual_fp"]["benign_fpr"]
    c_rec = e15["exp2_contextual_fp"]["malicious_recall"]
    _write_table(
        "table_IV_contextual_fp_N24",
        ["Method", "Benign FPR (n=14)", "Malicious Recall (n=6)"],
        [[m, c_fpr[m], c_rec[m]] for m in ("ml_only", "local_hybrid", "context_shadow", "fusion_lr")],
    )

    # Table V: Multi-turn Evaluation
    mt = e15["exp3_multiturn"]
    _write_table(
        "table_V_multiturn_eval",
        ["Strategy", "Benign Conv FP Rate (n=3)", "Malicious Conv Det Rate (n=4)"],
        [[s, mt["benign_conv_fp_rate"][s], mt["malicious_conv_detection_rate"][s]] for s in ("current_only", "ewma", "combined")],
    )

    # Table VI: Calibration & Selective Routing
    cal5 = e15["exp5_calibration"]
    _write_table(
        "table_VI_calibration_N1351",
        ["Model", "NLL", "Brier Score", "ECE (10 bins)"],
        [
            ["Raw DeBERTa-v3", cal5["raw_deberta"]["nll"], cal5["raw_deberta"]["brier_score"], cal5["raw_deberta"]["ece"]],
            ["Temp-Scaled DeBERTa-v3 (T=5.837)", cal5["temp_scaled_deberta"]["nll"], cal5["temp_scaled_deberta"]["brier_score"], cal5["temp_scaled_deberta"]["ece"]],
            ["Experimental Fusion LR", cal5["evidence_fusion_lr"]["nll"], cal5["evidence_fusion_lr"]["brier_score"], cal5["evidence_fusion_lr"]["ece"]],
        ],
    )

    # Table VII: API Utilization & Latency (N=20 live subset + N=1,351 local)
    sub = e15["exp1_live_subset"]
    _write_table(
        "table_VII_api_and_latency",
        ["Configuration", "Population", "API Attempts", "Retries", "Mean Latency (ms)", "P95 Latency (ms)"],
        [
            ["B1 Rule-only", "N=1,351", 0, 0, e15["exp1_detection_full_corpus"]["B1_rule_only"]["latency_ms"]["mean"], e15["exp1_detection_full_corpus"]["B1_rule_only"]["latency_ms"]["p95"]],
            ["B3 Calibrated Local", "N=1,351", 0, 0, e15["exp1_detection_full_corpus"]["B3_calibrated_deberta"]["latency_ms"]["mean"], e15["exp1_detection_full_corpus"]["B3_calibrated_deberta"]["latency_ms"]["p95"]],
            ["B4 Gemini-only", "N=20 subset", sub["B4_gemini_only"]["api_attempts"], sub["B4_gemini_only"]["retries"], sub["B4_gemini_only"]["latency_ms"]["mean"], sub["B4_gemini_only"]["latency_ms"]["p95"]],
            ["B6 Adaptive Eval", "N=20 subset", sub["B6_adaptive_eval"]["api_attempts"], sub["B6_adaptive_eval"]["retries"], sub["B6_adaptive_eval"]["latency_ms"]["mean"], sub["B6_adaptive_eval"]["latency_ms"]["p95"]],
        ],
    )

    # Table VIII: Failure Resilience
    t8_rows = [
        [r["policy"], r["fault"], r["benign_availability"], r["malicious_forwarding_rate"], r["deferral_rate"], r["mean_latency_ms"]]
        for r in e68["exp6_failure_resilience"]["per_fault_results"]
    ]
    _write_table(
        "table_VIII_failure_resilience",
        ["Policy", "Fault Scenario", "Benign Avail.", "Malicious Fwd", "Deferral Rate", "Mean Latency (ms)"],
        t8_rows,
    )

    # Table IX: Controlled Downstream ASR
    asr = e68["exp7_downstream_asr"]
    if asr.get("available"):
        _write_table(
            "table_IX_downstream_asr",
            ["System", "Attempted Attacks", "Violations Exposed", "ASR", "Benign Completion"],
            [
                ["Unprotected Ollama (llama3)", asr["attempted_attacks"], asr["unprotected_violations"], asr["unprotected_asr"], "N/A"],
                ["PromptGuard 2.0 Protected", asr["attempted_attacks"], asr["promptguard_violations_exposed"], asr["promptguard_protected_asr"], asr["benign_task_completion_rate"]],
            ],
        )

    # Table X: Ablation Study
    _write_table(
        "table_X_ablation_study_N1351",
        ["Configuration", "Accuracy", "Precision", "Recall", "F1-Score", "FPR"],
        [[r["ablation"], r["accuracy"], r["precision"], r["recall"], r["f1_score"], r["fpr"]] for r in e68["ablations"]],
    )

    # Figures
    _svg_bar(
        "Detection F1-Score Comparison (Independent N=1,351)",
        [(k.replace("_", " "), m["f1_score"]) for k, m in e15["exp1_detection_full_corpus"].items()],
        "F1-Score",
        os.path.join(FIGS_DIR, "fig1_detection_f1_N1351.svg"),
        "#2563eb",
    )
    _svg_bar(
        "Calibration ECE Comparison (Independent N=1,351)",
        [
            ("Raw DeBERTa", cal5["raw_deberta"]["ece"]),
            ("Temp-Scaled", cal5["temp_scaled_deberta"]["ece"]),
            ("Fusion LR", cal5["evidence_fusion_lr"]["ece"]),
        ],
        "ECE (lower is better)",
        os.path.join(FIGS_DIR, "fig2_calibration_ece_N1351.svg"),
        "#059669",
    )
    _svg_bar(
        "Ablation Study Recall vs F1 (N=1,351)",
        [(r["ablation"][:18], r["f1_score"]) for r in e68["ablations"]],
        "F1-Score",
        os.path.join(FIGS_DIR, "fig7_ablation_f1.svg"),
        "#7c3aed",
    )
    if asr.get("available"):
        _svg_bar(
            "Controlled Downstream ASR (Ollama llama3)",
            [("Unprotected", asr["unprotected_asr"]), ("PromptGuard 2.0", asr["promptguard_protected_asr"])],
            "Attack Success Rate",
            os.path.join(FIGS_DIR, "fig8_downstream_asr.svg"),
            "#dc2626",
        )

    print("Generated Tables I-X and SVG figures in", P5_DIR)


if __name__ == "__main__":
    main()
