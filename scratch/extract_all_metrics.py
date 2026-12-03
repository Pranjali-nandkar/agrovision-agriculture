import json
import csv
import os

print("=== 1. TABULAR MODELS METRICS ===")
with open("models/model_metadata.json", "r", encoding="utf-8") as f:
    meta = json.load(f)

print("Dataset:", meta.get("dataset_rows"), "rows,", len(meta.get("target_classes", [])), "classes")
print("Classes:", meta.get("target_classes"))
for item in meta.get("comparison", []):
    print("\nModel:", item["model"])
    for k in ["accuracy", "precision_macro", "recall_macro", "f1_macro", "f1_weighted", 
              "precision_weighted", "recall_weighted", "cv_f1_macro_mean", "cv_f1_macro_std", "roc_auc_ovr_weighted"]:
        print(f"  {k}: {item.get(k)}")

print("\n=== 2. YOLOV8N-CLS RESULTS SUMMARY ===")
with open("runs/classify/training/plant_disease-3/results.csv", "r", encoding="utf-8") as f:
    reader = csv.DictReader(f)
    rows = list(reader)

# Clean keys (ultralytics has spaces in column headers sometimes)
cleaned_rows = []
for r in rows:
    c = {k.strip(): float(v.strip()) if v.strip() else None for k, v in r.items()}
    cleaned_rows.append(c)

print(f"Total epochs logged: {len(cleaned_rows)}")
best_top1 = max(cleaned_rows, key=lambda x: x["metrics/accuracy_top1"])
best_top5 = max(cleaned_rows, key=lambda x: x["metrics/accuracy_top5"])
min_val_loss = min(cleaned_rows, key=lambda x: x["val/loss"])
min_train_loss = min(cleaned_rows, key=lambda x: x["train/loss"])
last_epoch = cleaned_rows[-1]
first_epoch = cleaned_rows[0]

print(f"Epoch 1: Train Loss={first_epoch['train/loss']:.4f}, Val Loss={first_epoch['val/loss']:.4f}, Top-1={first_epoch['metrics/accuracy_top1']:.5f}, Top-5={first_epoch['metrics/accuracy_top5']:.5f}, Time={first_epoch['time']:.1f}s")
print(f"Final Epoch 50: Train Loss={last_epoch['train/loss']:.4f}, Val Loss={last_epoch['val/loss']:.4f}, Top-1={last_epoch['metrics/accuracy_top1']:.5f}, Top-5={last_epoch['metrics/accuracy_top5']:.5f}, Time={last_epoch['time']:.1f}s")
print(f"Best Top-1: Epoch {int(best_top1['epoch'])} with Top-1={best_top1['metrics/accuracy_top1']:.5f}, Top-5={best_top1['metrics/accuracy_top5']:.5f}, Val Loss={best_top1['val/loss']:.4f}")
print(f"Best Top-5: Epoch {int(best_top5['epoch'])} with Top-5={best_top5['metrics/accuracy_top5']:.5f}, Top-1={best_top5['metrics/accuracy_top1']:.5f}")
print(f"Min Val Loss: Epoch {int(min_val_loss['epoch'])} with Val Loss={min_val_loss['val/loss']:.4f}")
print(f"Min Train Loss: Epoch {int(min_train_loss['epoch'])} with Train Loss={min_train_loss['train/loss']:.4f}")

print("\n=== 3. CRAG SCENARIOS ===")
with open("scratch/crag_scenarios_results.json", "r", encoding="utf-8") as f:
    crag = json.load(f)
for s in crag:
    print(f"Scenario: {s.get('scenario')}")
    print(f"  Status: {s.get('status')}, Conf: {s.get('confidence_score')}, Latency: {s.get('latency_ms'):.2f} ms, Corrected: {s.get('was_corrected')}, EvCount: {s.get('evidence_count')}")

print("\n=== 4. EVIDENCE SCENARIOS ===")
with open("scratch/evidence_scenarios_results.json", "r", encoding="utf-8") as f:
    ev = json.load(f)
for s in ev:
    print(f"Scenario: {s.get('scenario')}")
    print(f"  Status: {s.get('validation_status')}, CRAG: {s.get('crag_status')}, Summary: {s.get('validation_summary')}, Latency: {s.get('latency_ms'):.2f} ms")

print("\n=== 5. LLM ADVISORY SCENARIOS ===")
with open("scratch/llm_scenario_results.json", "r", encoding="utf-8") as f:
    llm = json.load(f)
for s in llm:
    resp = s.get("response", {})
    meta = resp.get("metadata", {})
    print(f"Scenario: {s.get('scenario')}")
    print(f"  Crop: {resp.get('crop')}, Disease: {resp.get('predicted_disease')}, Conf: {resp.get('confidence')}")
    print(f"  Validation Status: {resp.get('validation_status')}, Evidence Status: {meta.get('evidence_status')}")
    print(f"  Verified Ev: {meta.get('verified_evidence_count')}, Conflicts: {meta.get('conflicts_count')}, Citations: {len(resp.get('evidence', []))}")
    print(f"  Total Latency: {meta.get('total_latency_ms')} ms, Gen Latency: {meta.get('generation_latency_ms')} ms")
    print(f"  Treatments count: {len(resp.get('treatment', []))}, Uncertainty: {resp.get('uncertainty')}")
