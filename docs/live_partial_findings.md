# Initial live benchmark: 2 December 2026

> Historical partial checkpoint. Superseded for final metrics by [the completed analysis](live_findings.md).

The initial Groq experiment used Whisper Large V3 Turbo, GPT-OSS 20B and local eSpeak NG. It planned 48 turns (12 scenarios × 2 acoustic conditions × 2 prompt strategies, one repeat). 21 completed and 27 returned `ProviderError`; the original logger did not retain status codes, so rate limiting is suspected but unconfirmed. This is a partial, synthetic-audio experiment, not a user study.

| Completed-turn metric | Baseline | Constraint-aware |
|---|---:|---:|
| Completed / planned | 10/24 | 11/24 |
| Mean lexical rubric | 76.7% | 84.8% |
| All checks passed | 60.0% | 81.8% |
| Median server pipeline latency | 652.3 ms | 543.7 ms |

Across 10 complete strategy pairs in seven scenario clusters, the scenario-weighted rubric difference was +4.8 percentage points (exploratory cluster bootstrap 95% interval: 0.0 to +14.3 points). Matched WER difference was 0.0 points; the different unpaired mean WERs reflect unequal coverage, not an observed transcription improvement caused by prompting. Matched latency difference was −72.2 ms (interval −155.2 to +10.5 ms).

Only three matched clean/noisy pairs per strategy were available. In these pairs noise increased mean WER by 15.8 points and reduced mean rubric score by 33.3 points for both strategies. The `format` scenario went from 100% in clean audio to 0% in noisy audio for both strategies (WER 0% to 41.2%); the corrupted transcript altered the requested words and order. The clean German scenario also suffered transcription errors, consistent with limitations of fixed English synthetic speech for multilingual testing. Conversely, both clean and noisy summarization scenarios retained the original "tests passed" detail under constraint-aware prompting, which baseline omitted.

These are preliminary descriptive results, not statistically conclusive evidence of prompt superiority. The paired score interval includes zero, sample coverage is incomplete, the rubric is lexical rather than a full semantic/human evaluation, and latency measures backend processing only. Preserve the original checkpoint, complete missing slots, and rerun matched analyses. Keep any later benchmark results separate from this dated initial snapshot.
