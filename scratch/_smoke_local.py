"""Offline smoke test for the local advisory engine (no network, no API keys)."""
from __future__ import annotations

import json
import socket
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

warnings.filterwarnings("ignore")

# Hard-block any outbound network access to prove zero external calls.
class _NoNetwork(socket.socket):
    def __init__(self, *a, **k):
        raise AssertionError("Outbound network access attempted during offline mode!")

socket.socket = _NoNetwork  # type: ignore[misc]

from llm.generator import generate_agricultural_advisory
from llm.provider import get_llm_provider, MockLLMProvider
from llm.local_advisory_engine import LocalAdvisoryProvider, LocalAdvisoryEngine

VERIFIED = {
    "status": "verified",
    "verified_evidence": [
        {
            "candidate_id": "cand_1",
            "source": "pop-vegetable.pdf",
            "document_id": "doc_69b1fe431995422c",
            "page": 33,
            "content": "Tomato Early Blight is caused by Alternaria solani. Spray Mancozeb 75 WP at 2.5 g/L.",
            "source_type": ["vector", "bm25"],
            "potential_conflict": False,
        },
        {
            "candidate_id": "cand_2",
            "source": "pop-vegetable.pdf",
            "document_id": "doc_69b1fe431995422c",
            "page": 34,
            "content": "Symptoms include dark brown spots with concentric target-like rings on foliage. High humidity favours disease development.",
            "source_type": ["graph"],
            "potential_conflict": False,
        },
        {
            "candidate_id": "cand_3",
            "source": "soil-handbook.pdf",
            "document_id": "doc_aabbccddeeff0011",
            "page": 12,
            "content": "Tomato grows best at a soil pH between 6.0 and 6.8. Maintain adequate soil moisture and apply nitrogen in split doses.",
            "source_type": ["vector"],
            "potential_conflict": False,
        },
    ],
    "rejected_evidence": [],
    "conflicts": [],
    "validation_summary": {
        "total_candidates": 3, "verified_count": 3, "rejected_count": 0, "conflict_count": 0,
    },
}

INSUFFICIENT = {
    "status": "insufficient_evidence",
    "verified_evidence": [],
    "rejected_evidence": [],
    "conflicts": [],
    "validation_summary": {"total_candidates": 0, "verified_count": 0, "rejected_count": 0, "conflict_count": 0},
}

ML = {
    "crop": "Tomato",
    "predicted_disease": "Early Blight",
    "confidence": 0.88,
    "alternative_predictions": [{"disease": "Late Blight", "confidence": 0.10}],
    "farm_context": {"soil": "Clay Loam", "weather": "Humid"},
}

QUERIES = [
    "What is the disease on this leaf and what is its cause?",
    "What are the symptoms of early blight?",
    "How do I treat and manage early blight?",
    "How can I prevent this disease?",
    "What is the ideal soil pH for tomato?",
    "How much nitrogen and potassium does the crop need?",
    "How should I irrigate this crop?",
    "What fertilizer should I apply?",
    "How do I cultivate tomatoes?",
    "What does the weather mean for my crop?",
    "Tell me about agriculture in general.",
    "What is the capital of France?",
]

failures: list[str] = []


def check(label: str, condition: bool, detail: str = "") -> None:
    status = "PASS" if condition else "FAIL"
    print(f"[{status}] {label}" + (f" -- {detail}" if detail else ""))
    if not condition:
        failures.append(label)


# 1. Factory routing -------------------------------------------------------
prov = get_llm_provider(provider_name="local")
check("factory returns LocalAdvisoryProvider for 'local'", isinstance(prov, LocalAdvisoryProvider), type(prov).__name__)
check("LocalAdvisoryProvider is not a MockLLMProvider", not isinstance(prov, MockLLMProvider))
check("provider advertises single_shot", getattr(prov, "single_shot", False) is True)
check("factory (graph_extraction) does not return a generative provider",
      isinstance(get_llm_provider(provider_name="local", purpose="graph_extraction"), MockLLMProvider))

# 2. Per-intent responses ---------------------------------------------------
print("\n--- per-intent synthesis ---")
outputs = {}
for q in QUERIES:
    raw_resp = generate_agricultural_advisory(user_query=q, ml_prediction=ML, verified_context=VERIFIED)
    resp = raw_resp.to_dict() if hasattr(raw_resp, "to_dict") else dict(raw_resp)
    outputs[q] = resp
    check(f"'{q[:45]}' grounded", resp.get("validation_status") == "grounded", str(resp.get("validation_status")))

# 3. Anti-repetition --------------------------------------------------------
uniq = {json.dumps({k: v for k, v in r.items() if k not in ("metadata",)}, sort_keys=True, default=str) for r in outputs.values()}
check("distinct responses for distinct questions", len(uniq) >= 9, f"{len(uniq)} unique of {len(QUERIES)}")

# 4. Grounded content -------------------------------------------------------
soil = outputs["What is the ideal soil pH for tomato?"]
check("soil answer cites pH evidence", any("ph" in str(x).lower() for x in soil.get("crop_management", [])),
      str(soil.get("crop_management"))[:120])

treat = outputs["How do I treat and manage early blight?"]
chems = [t.get("chemical") for t in treat.get("treatment", [])]
check("treatment cites documented chemical Mancozeb", any(c and "mancozeb" in c.lower() for c in chems), str(chems))
dosages = [t.get("dosage") for t in treat.get("treatment", [])]
check("dosage only from evidence (2.5 g/L present)", any("2.5" in str(d) for d in dosages), str(dosages))

# 5. No fabrication on unsupported question --------------------------------
unsupported = outputs["What is the capital of France?"]
check("off-topic question -> unsupported/no fabrication",
      not unsupported.get("treatment") and not unsupported.get("symptoms"), "ok")

# 6. Insufficient evidence --------------------------------------------------
ins_raw = generate_agricultural_advisory(user_query="How do I treat early blight?", ml_prediction=ML, verified_context=INSUFFICIENT)
ins = ins_raw.to_dict() if hasattr(ins_raw, "to_dict") else dict(ins_raw)
check("insufficient evidence -> validation_status fallback/grounded",
      ins.get("validation_status") in ("grounded", "fallback"), str(ins.get("validation_status")))
check("insufficient evidence -> no treatment invented", not ins.get("treatment"), str(ins.get("treatment")))
check("insufficient evidence -> no cause invented", not ins.get("cause"), str(ins.get("cause")))
check("insufficient evidence -> explicit uncertainty", "insufficient" in str(ins.get("uncertainty", "")).lower())

# 7. No fabricated confidence ----------------------------------------------
missing_conf_raw = generate_agricultural_advisory(
    user_query="What are the symptoms?",
    ml_prediction={"crop": "Tomato", "predicted_disease": "Early Blight"},
    verified_context=VERIFIED,
)
missing_conf = missing_conf_raw.to_dict() if hasattr(missing_conf_raw, "to_dict") else dict(missing_conf_raw)
check("missing model confidence stays null (not fabricated)", missing_conf.get("confidence") is None, str(missing_conf.get("confidence")))

print("\n=== SUMMARY ===")
print(f"failures: {len(failures)}")
for f in failures:
    print("  -", f)
sys.exit(1 if failures else 0)
