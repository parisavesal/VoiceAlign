"""Offline audit of the published VoiceAlign checkpoint (standard library only)."""
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "docs" / "live-results"
KEYS = ("scenario", "condition", "repeat", "strategy")

def key(row):
    return tuple(int(row[k]) if k == "repeat" else row[k] for k in KEYS)

def sign_flip(values):
    observed = abs(mean(values))
    count = sum(abs(mean(s * v for s, v in zip(signs, values))) >= observed - 1e-10
                for signs in itertools.product((-1, 1), repeat=len(values)))
    return count / (2 ** len(values))

def main():
    final = json.loads((DATA / "results.json").read_text(encoding="utf-8"))
    original = json.loads((DATA / "results.original.json").read_text(encoding="utf-8"))
    rows = final["runs"]
    indexed = {key(r): r for r in rows}
    old = {key(r): r for r in original["runs"]}
    assert len(rows) == len(indexed) == len(old) == 48
    assert set(indexed) == set(old)
    assert all(r["status"] == "ok" for r in rows)
    assert hashlib.sha256((ROOT / "data/scenarios.json").read_bytes()).hexdigest() == final["metadata"]["scenario_sha256"]
    successes = [r for r in old.values() if r["status"] == "ok"]
    assert len(successes) == 21 and all(indexed[key(r)] == r for r in successes)
    assert len(final["metadata"]["resume_attempts"]) == 27
    with (DATA / "runs.csv").open(encoding="utf-8", newline="") as f:
        csv_rows = list(csv.DictReader(f))
    assert len(csv_rows) == 48 and {key(r) for r in csv_rows} == set(indexed)
    for r in csv_rows:
        for col in ("score", "wer", "total_ms", "stt_ms", "llm_ms", "tts_ms", "input_tokens", "output_tokens"):
            assert math.isclose(float(r[col]), indexed[key(r)][col], abs_tol=1e-10)
    pairs = [(r, indexed[(*key(r)[:3], "constraint_aware")]) for r in rows if r["strategy"] == "baseline"]
    assert len(pairs) == 24 and all(a["audio_sha256"] == b["audio_sha256"] and a["transcript"] == b["transcript"] for a,b in pairs)
    print("48 unique completed slots; 21 original successes unchanged; 27 recovered; CSV/JSON match.")
    for metric in ("score", "total_ms", "wer"):
        by_scenario = {}
        for a,b in pairs:
            by_scenario.setdefault(a["scenario"], []).append(b[metric] - a[metric])
        values = [mean(v) for v in by_scenario.values()]
        print(f"{metric}: mean paired delta = {mean(values):.8f}; exact scenario sign-flip p = {sign_flip(values):.8f}")
    print("No API calls were made.")

if __name__ == "__main__":
    main()
