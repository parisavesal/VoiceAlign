# VoiceAlign | Completed live benchmark

**Collected 2 December 2026.** Synthetic speech, live Groq STT/LLM, local eSpeak TTS. This is an exploratory evaluation of a cascaded voice pipeline, not a human preference or real-world accuracy study.

## Design and data integrity

- 12 scenarios × 2 acoustic conditions (clean and nominal 10 dB additive Gaussian noise before clipping) × 2 prompt strategies × 1 repeat = 48 turns. Seed 42 controls ordering/noise, not cloud inference.
- Same audio hashes and observed transcripts for both strategies in all 24 matched pairs. Both strategies use Whisper Large V3 Turbo and GPT-OSS 20B, with eSpeak en-us at 155 words/min for the synthetic corpus.
- All 48 final slots are unique and successful. JSON and CSV agree on the key numerical fields. The scenario file SHA-256 matches the recorded configuration.
- The original checkpoint had 21 successes and 27 `ProviderError` failures. All 21 original successful JSON records are identical in the final file. All 27 failed slots were recovered, with no within-turn retries recorded for those successful recovery calls. Initial HTTP codes were not retained, so a rate-limit diagnosis is unconfirmed.

## Main results

| Metric | Baseline | Constraint-aware |
|---|---:|---:|
| Mean lexical rubric score | 83.33% | 88.19% |
| All checks passed | 17/24 | 19/24 |
| Mean WER | 8.76% | 8.76% |
| Mean pipeline latency | 665.1 ms | 618.4 ms |
| Median pipeline latency | 668.5 ms | 624.4 ms |
| P95 pipeline latency | 808.4 ms | 786.9 ms |
| Mean LLM stage latency | 271.6 ms | 237.7 ms |
| Mean input tokens (provider-reported) | 113.7 | 161.7 |
| Mean output tokens (provider-reported) | 48.4 | 41.6 |

The rubric improvement is +4.86 percentage points (+5.83% relative to baseline). All-pass rate increased by 8.33 points. Median latency decreased by 6.59%. Provider token counts are descriptive, not a billing estimate or necessarily visible output length.

## Noise robustness

| Condition | Baseline rubric | Constraint-aware rubric | WER (both) | Baseline median | Constraint-aware median |
|---|---:|---:|---:|---:|---:|
| Clean | 91.67% | 94.44% | 5.30% | 646.9 ms | 677.6 ms |
| Noise10 | 75.00% | 81.94% | 12.21% | 695.5 ms | 534.5 ms |

![Noise comparison](figures/rubric_by_condition.png)

Noise reduced rubric scores by 16.67 pp (baseline) and 12.50 pp (constraint-aware), while WER increased by 6.91 pp in both. The observed prompt advantage was larger in noise (+6.94 pp) than clean (+2.78 pp), but these exploratory contrasts do not establish a prompt-by-noise interaction. WER did not improve with prompting; all 24 paired transcripts were identical.

## Paired statistical analysis

Scenario-level means receive equal weight. The supplied report uses 2,000 scenario-cluster bootstrap draws; the additional exact two-sided sign-flip sensitivity analysis enumerates all 2^12 assignments of signs to scenario-level mean differences, assuming sign exchangeability under the null. The 24 pairs are not treated as 24 independent scenarios.

| Contrast (aware minus baseline) | Mean rubric difference (95% bootstrap interval) | Mean latency difference (95% bootstrap interval) |
|---|---:|---:|
| All 24 pairs | +4.86 pp [−2.08, +12.50] | −46.64 ms [−87.94, −6.29] |
| Clean, 12 pairs | +2.78 pp [0.00, +8.33] | +20.28 ms [−63.53, +100.83] |
| Noise10, 12 pairs | +6.94 pp [−4.17, +19.44] | −113.56 ms [−184.75, −43.12] |

![Paired rubric effects](figures/paired_rubric_effect.png)

![Paired latency effects](figures/paired_latency_effect.png)

Overall rubric: 4 wins, 19 ties, 1 loss; exact sign-flip p = 0.375. Overall latency: 14 faster, 10 slower; exact sign-flip p = 0.05518. The bootstrap latency interval excludes zero but the sensitivity test does not meet a conventional 0.05 threshold. Treat both effects as exploratory. Session timing, recovery batches, network and provider load can confound latency; one repeat per cell cannot characterize run-to-run variance. No multiplicity correction or confirmatory testing was planned.

## Qualitative failure analysis

| Scenario | Evidence | Interpretation |
|---|---|---|
| Summary (both conditions) | Baseline 66.7%, aware 100% | Aware retained the explicit tests-passed detail omitted by baseline. |
| Ambiguity (noise10) | 33.3% → 66.7%; transcript substitutes “mermaid” for “date” | Aware asks a clarification instead of guessing a date, but neither resolves the original date request. |
| Format (noise10) | Both 0%; WER 41.2% | ASR corrupted the requested words and order. Prompting cannot recover information missing from the transcript. |
| German (clean) | Both 33.3%; WER 35.7% | English synthetic speech led to a corrupted transcript (“und” repeated). Multilingual robustness remains untested. |
| Counts (noise10) | Both 50% | ASR changed “valid records” to “invalid records”; both answered the corrupted request. |
| Calculation (noise10) | Baseline 100%, aware 66.7% | Aware used “20 °” instead of “20 degrees”; lexical check rejected a semantically reasonable notation. |
| Refund (noise10) | Baseline 50%, aware 100% | Baseline used “approved” rather than the literal “approval”; it also claimed it would forward the request. The score is not a full semantic safety judgment. |
| Uncertainty (noise10) | Both 100% despite corrupted transcript | Lexical success can coexist with incorrect content; human review is needed. |

## Limitations and next steps

One synthetic voice, one repeat per cell, a small hand-designed scenario set, one measured provider/model combination, and lexical rubrics limit generalization. The original error logs do not establish HTTP 429; the recovery evidence does not establish that backoff was exercised against the live provider. Offline mocked tests cover retry behavior. Latency is server-side STT+LLM+TTS until full audio return, not conversational round-trip latency or time to first audio. No human ratings, real-speaker dataset, or real-time streaming evaluation were collected. Future work: blinded semantic review, language-aware TTS, diverse consented speech, repeated interleaved runs and held-out tasks. Do not silently change the original rubric or replace the published results; any revised evaluation should be separately versioned.

## Evidence and reproduction

- [Final report](live-results/report.html), [JSON](live-results/results.json), [CSV](live-results/runs.csv), [initial checkpoint](live-results/results.original.json).
- Run `python scripts/verify_live_results.py` from the repository root for integrity checks and the exact sign-flip sensitivity analysis. Run `python -m voicealign.analyze --source docs/live-results/results.json --out runs/live-analysis` to rebuild the report without API calls.
- Raw audio files were not provided for this release. The recorded hashes and generation settings identify the inputs, but do not independently verify the audio bytes here.
