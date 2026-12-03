import json
import csv

# 1. Tabular Models
with open("models/model_metadata.json", "r", encoding="utf-8") as f:
    tab_data = json.load(f)

classes = tab_data.get("target_classes", [])
print(f"Target classes count: {len(classes)}")

comparison = tab_data.get("comparison", [])
for m in comparison:
    name = m.get("model")
    cm = m.get("confusion_matrix", [])
    cr = m.get("classification_report", {})
    total_samples = sum(sum(row) for row in cm)
    correct_samples = sum(cm[i][i] for i in range(len(cm)))
    errors = total_samples - correct_samples
    print(f"\n--- Model: {name} ---")
    print(f"  Accuracy: {m.get('accuracy'):.4f}")
    print(f"  Macro Precision: {m.get('precision_macro'):.4f}, Macro Recall: {m.get('recall_macro'):.4f}")
    print(f"  Macro F1: {m.get('f1_macro'):.4f}, Weighted F1: {m.get('f1_weighted'):.4f}")
    print(f"  CV Macro F1: {m.get('cv_f1_macro_mean'):.4f} +/- {m.get('cv_f1_macro_std'):.4f}")
    print(f"  ROC-AUC (OvR Weighted): {m.get('roc_auc_ovr_weighted'):.4f}")
    print(f"  Confusion Matrix Total: {total_samples}, Correct: {correct_samples}, Errors: {errors}")
    # Print any misclassified classes
    misclassified = []
    for i, row in enumerate(cm):
        actual_class = classes[i]
        for j, val in enumerate(row):
            if i != j and val > 0:
                pred_class = classes[j]
                misclassified.append(f"{actual_class}->{pred_class} ({val})")
    print(f"  Misclassifications ({len(misclassified)}): {', '.join(misclassified) if misclassified else 'None'}")

# 2. YOLO
with open("runs/classify/training/plant_disease-3/results.csv", "r", encoding="utf-8") as f:
    reader = csv.DictReader(f)
    yolo_rows = [{k.strip(): float(v.strip()) for k, v in r.items()} for r in reader]

print("\n--- YOLOv8n-cls Key Epoch Milestones ---")
epochs_to_show = [1, 5, 10, 20, 30, 40, 50]
for ep in epochs_to_show:
    r = next(item for item in yolo_rows if int(item["epoch"]) == ep)
    print(f"  Epoch {ep:2d}: Train Loss={r['train/loss']:.4f}, Val Loss={r['val/loss']:.4f}, Top-1={r['metrics/accuracy_top1']:.4f}, Top-5={r['metrics/accuracy_top5']:.4f}, Elapsed={r['time']:.1f}s")

# 3. CRAG Scenarios
with open("scratch/crag_scenarios_results.json", "r", encoding="utf-8") as f:
    crag_data = json.load(f)

print("\n--- CRAG Scenarios Detailed ---")
for s in crag_data:
    t = s.get("trace", [{}])[0]
    sigs = t.get("signals", {})
    print(f"Scenario: {s.get('scenario')}")
    print(f"  Query: {s.get('input_query')}")
    print(f"  Crop: {s.get('crop')}, Disease: {s.get('disease')}")
    print(f"  Status: {s.get('status')}, Was Corrected: {s.get('was_corrected')}, Rewritten Query: {s.get('rewritten_query')}")
    print(f"  Confidence Score: {s.get('confidence_score')}, Evidence Count: {s.get('evidence_count')}, Latency: {s.get('latency_ms'):.2f} ms")
    print(f"  Signals: Query Rel={sigs.get('query_relevance')}, Crop Match={sigs.get('crop_match')}, Disease Match={sigs.get('disease_match')}, Context Match={sigs.get('context_match')}, Source Qual={sigs.get('source_quality')}, Reranker Score={sigs.get('reranker_score')}")

# 4. Evidence Validation Scenarios
with open("scratch/evidence_scenarios_results.json", "r", encoding="utf-8") as f:
    ev_data = json.load(f)

print("\n--- Evidence Validation Scenarios Detailed ---")
for s in ev_data:
    print(f"Scenario: {s.get('scenario')}")
    print(f"  Validation Status: {s.get('status')}, CRAG Status: {s.get('crag_status')}, CRAG Conf: {s.get('crag_confidence')}")
    print(f"  Total Candidates: {s.get('total_candidates')}, Verified: {s.get('verified_count')}, Rejected: {s.get('rejected_count')}, Duplicates: {s.get('duplicate_count')}, Conflicts: {s.get('conflict_count')}")
    print(f"  Latency: {s.get('latency_ms'):.2f} ms")

# 5. LLM Synthesis Scenarios
with open("scratch/llm_scenario_results.json", "r", encoding="utf-8") as f:
    llm_data = json.load(f)

print("\n--- LLM Synthesis Scenarios Detailed ---")
for s in llm_data:
    resp = s.get("response", {})
    meta = resp.get("metadata", {})
    print(f"Scenario: {s.get('scenario')}")
    print(f"  Crop: {resp.get('crop')}, Predicted Disease: {resp.get('predicted_disease')}, Conf: {resp.get('confidence')}")
    print(f"  Validation Status: {resp.get('validation_status')}, Evidence Status: {meta.get('evidence_status')}")
    print(f"  Verified Count: {meta.get('verified_evidence_count')}, Conflicts Count: {meta.get('conflicts_count')}, Citations Count: {len(resp.get('evidence', []))}")
    print(f"  Treatments Count: {len(resp.get('treatment', []))}")
    print(f"  Generation Latency: {meta.get('generation_latency_ms')} ms, Total Pipeline Latency: {meta.get('total_latency_ms')} ms")
    print(f"  Uncertainty Statement: {resp.get('uncertainty')}")
