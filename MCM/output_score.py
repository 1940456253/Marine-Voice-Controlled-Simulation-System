import json
from pathlib import Path

from mcm import (
    text_similarity,
    phonetic_similarity,
    structural_score,
    coverage_score,
)

# ============================================================
# Test Input
# 只需要修改这里
# ============================================================

ASR_RESULT = "half a stone"
CORRECT_COMMAND = "Half astern"

# ============================================================
# Path
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

COMMAND_FILE = (
        ROOT
        / "Command text data"
        / "command_structure.json"
)

# ============================================================
# Load command structure
# ============================================================

with open(COMMAND_FILE, "r", encoding="utf-8") as f:
    command_structure = json.load(f)


# ============================================================
# Helper
# 只负责从现有函数的返回值中取 score
# 不进行任何新的评分计算
# ============================================================

def get_score(result):
    """
    Existing functions may return:

        float
        or
        (score, details)

    This function only extracts the numeric score.
    """

    if isinstance(result, tuple):
        return float(result[0])

    return float(result)


# ============================================================
# Existing MCM functions
# ============================================================

T_result = text_similarity(
    ASR_RESULT,
    CORRECT_COMMAND
)

P_result = phonetic_similarity(
    ASR_RESULT,
    CORRECT_COMMAND
)

S_result = structural_score(
    ASR_RESULT,
    CORRECT_COMMAND,
    command_structure
)

C_result = coverage_score(
    ASR_RESULT,
    CORRECT_COMMAND,
    command_structure
)

# ============================================================
# Extract scores
# ============================================================

T = get_score(T_result)
P = get_score(P_result)
S = get_score(S_result)
C = get_score(C_result)

# ============================================================
# TP
# ============================================================

TP = (
        0.5 * T
        + 0.5 * P
)

# ============================================================
# TPS
# ============================================================

TPS = (
        (1 / 3) * T
        + (1 / 3) * P
        + (1 / 3) * S
)

# ============================================================
# MCM
# ============================================================

MCM = (
        0.25 * T
        + 0.25 * P
        + 0.25 * S
        + 0.25 * C
)

# ============================================================
# Output
# ============================================================

print()
print("=" * 65)
print("MCM SCORE ANALYSIS")
print("=" * 65)

print(f"ASR Result      : {ASR_RESULT}")
print(f"Correct Command : {CORRECT_COMMAND}")

print()
print("-" * 65)
print("Individual Scores")
print("-" * 65)

print(f"T   - Text Similarity       : {T:.4f}")
print(f"P   - Phonetic Similarity   : {P:.4f}")
print(f"S   - Structural Score      : {S:.4f}")
print(f"C   - Coverage Score        : {C:.4f}")

print()
print("-" * 65)
print("Combined Scores")
print("-" * 65)

print(
    f"TP  : {TP:.4f}"
    f"    = 0.50*T + 0.50*P"
)

print(
    f"TPS : {TPS:.4f}"
    f"    = 0.33*T + 0.33*P + 0.33*S"
)

print(
    f"MCM : {MCM:.4f}"
    f"    = 0.25*T + 0.25*P + 0.25*S + 0.25*C"
)

# ============================================================
# Existing function details
# ============================================================

print()
print("-" * 65)
print("Original Function Outputs")
print("-" * 65)

print("Text       :", T_result)
print("Phonetic   :", P_result)
print("Structural :", S_result)
print("Coverage   :", C_result)

print("=" * 65)
