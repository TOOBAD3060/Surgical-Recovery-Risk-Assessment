#!/usr/bin/env python3
# =========================================================
# Model   23: Post-Surgical Recovery Risk
# Domain : Health & Medicine
# File   : post_surgical_recovery_risk.onnx
# Output : recovery_risk_score
# =========================================================
# Estimates risk of complicated post-surgical recovery from patient and procedure factors.
#
# Input features (shape [1, 5]):
#   [0] age_norm                       — Age / 80
#   [1] asa_grade_norm                 — ASA physical status / 5
#   [2] surgery_complexity             — Surgery complexity 0=minor 1=major
#   [3] comorbidities_norm             — Number of comorbidities / 5
#   [4] malnutrition_risk              — Pre-op malnutrition 0–1
#
# Score < 0.5 → LOW COMPLICATION RISK ✅
# Score ≥ 0.5 → HIGH COMPLICATION RISK ⚠️
#
# Run : py run_post_surgical_recovery_risk.py
# Need: pip install onnxruntime numpy
# =========================================================

import numpy as np
import onnxruntime as rt
import os

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "post_surgical_recovery_risk.onnx")

print(f"\nLoading post_surgical_recovery_risk.onnx ...")
session = rt.InferenceSession(MODEL_PATH)
print("Model ready!\n")

def predict(values: list) -> dict:
    """Run inference. Pass a list of 5 floats."""
    x = np.array([values], dtype=np.float32)
    score = float(session.run(None, {"features": x})[0][0][0])
    label = "HIGH COMPLICATION RISK ⚠️" if score >= 0.5 else "LOW COMPLICATION RISK ✅"
    conf  = score if score >= 0.5 else 1 - score
    bar   = "█" * int(conf * 20) + "░" * (20 - int(conf * 20))
    return {"score": score, "label": label, "confidence": conf, "bar": bar}

def show(result, values, label=""):
    if label: print(f"  Scenario   : {label}")
    print(f"  Input      : {values}")
    print(f"  Result     : {result['label']}")
    print(f"  Confidence : [{result['bar']}] {result['confidence']*100:.1f}%")
    print(f"  Raw score  : {result['score']:.4f}")
    print()

# ── Demo ──────────────────────────────────────────────────
print("=" * 58)
print(f"  Post-Surgical Recovery Risk — Demo")
print("=" * 58 + "\n")

samples = [
    {"label": "Young healthy minor surgery", "values": [0.2, 0.2, 0.1, 0.0, 0.0], "expected": "LOW RISK"},
    {"label": "Elderly complex surgery", "values": [0.9, 0.8, 0.9, 0.6, 0.7], "expected": "HIGH RISK"},
    {"label": "Middle-aged moderate", "values": [0.4, 0.4, 0.5, 0.3, 0.2], "expected": "HIGH RISK"},
]
for s in samples:
    show(predict(s["values"]), s["values"], s["label"])

# ── Interactive ───────────────────────────────────────────
print("✏️  Type 5 comma-separated values (or 'quit'):")
print(f"   Features: age_norm, asa_grade_norm, surgery_complexity, comorbidities_norm, malnutrition_risk\n")
while True:
    raw = input("   > ").strip()
    if raw.lower() in ("quit","exit","q"): break
    if not raw: continue
    try:
        vals = [float(x) for x in raw.split(",")]
        if len(vals) != 5: print(f"   Need exactly 5 values\n"); continue
        show(predict(vals), vals)
    except ValueError:
        print("   Numbers only, please\n")
