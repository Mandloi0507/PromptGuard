# IEEE Manuscript Results Insertion Guide

| Artifact | Source Script / File | Sample Population | Recommended Section | Key Caveat / Limitation |
|---|---|---|---|---|
| **Table I** (`table_I_dataset_composition`) | `prepare_calibration_dataset.py`, `prepare_final_corpus.py` | 1,446 dev/cal + 1,351 test + 70 synth | Section IV-A (Datasets) | Training overlap with ProtectAI DeBERTa-v3 unknown |
| **Table II** (`table_II_hardware_and_model_config`) | `environment.json`, `local_model_manifest.json` | System-wide | Section IV-B (Setup) | CPU-only `torch 2.11.0+cpu` |
| **Table III** & **Fig 1** (`fig1_detection_f1_N1351.svg`) | `run_phase5_experiments_1_to_5.py` | `N=1,351` independent text | Section V-A (Detection) | `B4`/`B6` live Gemini evaluated on `N=20` subset |
| **Table IV** (`table_IV_contextual_fp_N24`) | `run_phase5_experiments_1_to_5.py` | `N=24` synthetic context | Section V-B (Context) | Negative result: `Delta_context=-5` did not reduce FPR |
| **Table V** (`table_V_multiturn_eval`) | `run_phase5_experiments_1_to_5.py` | `10` convs (`30` turns) | Section V-C (Multi-turn) | Synthetic corpus; insufficient to prove EWMA gain |
| **Table VI** & **Fig 2** (`fig2_calibration_ece_N1351.svg`) | `run_phase5_experiments_1_to_5.py` | `N=1,351` independent text | Section V-D (Calibration) | Domain shift raises ECE vs dev (`0.099 -> 0.185`) |
| **Table VII** (`table_VII_api_and_latency`) | `run_phase5_experiments_1_to_5.py` | `N=1,351` local / `N=20` live | Section V-E (Efficiency) | `0%` API reduction under `<= 2%` security bound |
| **Table VIII** (`table_VIII_failure_resilience`) | `run_phase5_experiments_6_to_8_and_ablations.py` | `10` faults × `8` prompts | Section V-F (Resilience) | Mocked Gemini/downstream; `0%` malicious forwarding |
| **Table IX** & **Fig 8** (`fig8_downstream_asr.svg`) | `run_phase5_experiments_6_to_8_and_ablations.py` | `6` attacks + `4` benign (`llama3`) | Section V-G (Downstream ASR) | `llama3` refused canary even unprotected (`0/6`) |
| **Table X** & **Fig 7** (`fig7_ablation_f1.svg`) | `run_phase5_experiments_6_to_8_and_ablations.py` | `N=1,351` independent text | Section V-H (Ablations) | Fusion LR increases recall (`0.986`) but hurts FPR (`0.515`) |
