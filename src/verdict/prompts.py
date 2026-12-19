"""Shared prompts and JSON parsing for LLM verdict generation.

Exports:
  SYSTEM_PROMPT, FEW_SHOT, VALID_VERDICTS
  make_messages(claim, passages) -> list[dict]
  build_messages  # alias for backwards compatibility
  parse_json(text) -> dict | None
  normalize(parsed, top_k=5) -> dict
"""

import json, re

SYSTEM_PROMPT = """You are a careful fact-checking assistant. Given a CLAIM and numbered EVIDENCE passages, decide whether the claim is SUPPORTED, REFUTED, or NEI (Not Enough Info), using ONLY the passages.

Rules:
1. SUPPORTED: the evidence directly supports the claim.
2. REFUTED: the evidence directly contradicts the claim.
3. NEI: the evidence does not clearly support or refute the claim.
4. Cite passage numbers (1-5) in evidence_ids that justify your verdict. For NEI, cite the passages you considered (may be empty).
5. Be skeptical when evidence is weak, ambiguous, or absent — choose NEI.
6. Do NOT use outside knowledge. Reason only over the given passages.
7. Return ONLY valid JSON. No markdown, no extra text.

Output schema:
{"verdict": "SUPPORTED" | "REFUTED" | "NEI", "confidence": 0.0-1.0, "evidence_ids": [int, ...], "explanation": "one or two sentences"}"""

FEW_SHOT = [
    {"claim": "The Eiffel Tower is located in Paris.",
     "passages": ["The Eiffel Tower is a wrought-iron lattice tower on the Champ de Mars in Paris, France.",
                  "Paris is the capital and largest city of France.",
                  "The Louvre is the world's largest art museum and a historic monument in Paris.",
                  "Gustave Eiffel's company designed and built the tower.",
                  "The tower is 330 metres tall."],
     "expected": '{"verdict": "SUPPORTED", "confidence": 0.95, "evidence_ids": [1], "explanation": "Passage 1 states the Eiffel Tower is in Paris, France."}'},
    {"claim": "The Eiffel Tower is located in London.",
     "passages": ["The Eiffel Tower is a wrought-iron lattice tower on the Champ de Mars in Paris, France.",
                  "London is the capital and largest city of England and the United Kingdom.",
                  "The Louvre is the world's largest art museum and a historic monument in Paris.",
                  "Gustave Eiffel's company designed and built the tower.",
                  "The tower is 330 metres tall."],
     "expected": '{"verdict": "REFUTED", "confidence": 0.95, "evidence_ids": [1], "explanation": "Passage 1 places the tower in Paris, contradicting the claim that it is in London."}'},
    {"claim": "The Eiffel Tower is the tallest structure in Europe.",
     "passages": ["The Eiffel Tower is a wrought-iron lattice tower on the Champ de Mars in Paris, France.",
                  "The tower is 330 metres tall.",
                  "It was named after the engineer Gustave Eiffel.",
                  "The tower is the most-visited paid monument in the world.",
                  "The tower has three levels for visitors."],
     "expected": '{"verdict": "NEI", "confidence": 0.4, "evidence_ids": [2], "explanation": "Passage 2 gives the height but does not compare to other European structures."}'},
]

VALID_VERDICTS = {"SUPPORTED", "REFUTED", "NEI"}


def make_messages(claim: str, passages: list) -> list:
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}]
    for ex in FEW_SHOT:
        p_txt = "\n".join(f"[{i+1}] {p}" for i, p in enumerate(ex["passages"]))
        msgs.append({"role": "user", "content": f"CLAIM:\n{ex['claim']}\n\nEVIDENCE:\n{p_txt}\n\nOutput JSON only."})
        msgs.append({"role": "assistant", "content": ex["expected"]})
    p_txt = "\n".join(f"[{i+1}] {p}" for i, p in enumerate(passages))
    msgs.append({"role": "user", "content": f"CLAIM:\n{claim}\n\nEVIDENCE:\n{p_txt}\n\nOutput JSON only."})
    return msgs


# backwards-compatible alias (the original 08 script used this name)
build_messages = make_messages


def parse_json(text):
    if text is None:
        return None
    t = text.strip()
    if t.startswith("```"):
        t = re.sub(r"^```(?:json)?\s*", "", t)
        t = re.sub(r"\s*```\s*$", "", t)
    try:
        return json.loads(t)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", t, re.DOTALL)
        if m:
            try:
                return json.loads(m.group(0))
            except json.JSONDecodeError:
                return None
    return None


def normalize(parsed, top_k: int = 5) -> dict:
    v = str(parsed.get("verdict", "")).upper().strip()
    v = (v.replace("NOT ENOUGH INFO", "NEI")
          .replace("NOT_ENOUGH_INFO", "NEI")
          .replace("NOT ENOUGH INFORMATION", "NEI"))
    if v not in VALID_VERDICTS:
        v = "NEI"
    c = parsed.get("confidence", 0.5)
    try:
        c = float(c)
    except (TypeError, ValueError):
        c = 0.5
    c = max(0.0, min(1.0, c))
    ev = parsed.get("evidence_ids", [])
    if not isinstance(ev, list):
        ev = []
    clean = []
    for x in ev:
        try:
            n = int(x)
            if 1 <= n <= top_k:
                clean.append(n)
        except (TypeError, ValueError):
            pass
    return {"verdict": v, "confidence": c, "evidence_ids": clean,
            "explanation": str(parsed.get("explanation", ""))[:500]}