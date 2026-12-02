# Experimental protocol

## Research question and hypothesis

Does an instruction-fidelity-oriented system prompt improve performance on explicit, objectively checkable spoken user constraints, compared with a general-purpose voice assistant prompt? Hypothesis: the constraint-aware variant improves rubric pass rate, with an unknown latency cost. This is a hypothesis, not a reported live finding.

## Design

- Two system prompts (`baseline`, `constraint_aware`) share the same configured transcription, text generation and synthesis models. No reference answer or rubric is sent to the live LLM.
- Twelve original English-language instructions span numerical reasoning, extraction, scheduling, format compliance, policy adherence, clarification, summarization and a German-language output constraint.
- Generate one eSpeak synthetic recording per task, plus an optional reproducible noisy version (nominal 10 dB additive Gaussian noise before clipping). No real speaker diversity is represented.
- Run both strategies on the same WAV bytes (SHA-256 recorded), independently transcribing each time to measure the whole cascade. This includes ASR variability; to isolate the LLM prompt effect completely, a future text-only experiment could freeze the transcript.
- Randomize task and strategy order with seed 42. Record repeats, acoustic condition, provider model identifiers, exact prompts and the scenario file hash. Repeated cloud outputs may differ; the seed controls order/noise, not provider sampling.
- Do not tune prompts on this evaluation set and then treat results as unbiased. Use a separate held-out set before making generalization claims.

## Metrics

| Metric | Definition / interpretation |
|---|---|
| WER | Levenshtein edits on case-folded word tokens / reference word count. Punctuation normalization is limited; equivalent number spellings can count as errors. WER may exceed 100%. |
| Rubric score | Fraction of scenario-specific deterministic lexical, formatting, question-count and word-count checks satisfied. Each check has equal weight within a task. |
| All-pass rate | Proportion of successful turns meeting every check. |
| Stage time | `perf_counter` elapsed wall time for each complete provider call or local synthesis. Includes network/API wait in live mode. |
| Pipeline latency | Elapsed time from before STT through receipt of complete output audio; excludes mic recording, browser-to-server transfer, playback, and report evaluation. Not time-to-first-token/audio. |
| Failure rate | Failed attempts divided by attempted turns. Failed turns are excluded from quality and latency means but shown separately. |
| Paired effect | Constraint-aware minus baseline rubric score for completed matched task/condition/repeat pairs; average within scenario then across scenario clusters. Exploratory percentile bootstrap (2,000 resamples of clusters). |

Report quality and latency together. Do not compare cloud and local latency without stating the TTS provider. Inspect errors and check whether missing pairs could bias the paired effect. With only 12 designed tasks, the bootstrap interval is descriptive, not a population-wide confidence claim.

## Human review extension

The rule checks can miss semantically wrong answers, false claims, awkward speech and paraphrases. Collect consented independent ratings from two or more reviewers. Blind them to strategy, randomize response order, and record semantic correctness, instruction fidelity, usefulness and synthesized voice naturalness on a five-point anchored scale (1 = unusable, 3 = adequate, 5 = excellent). Use `human-evaluation.csv` as a starting template. Report reviewer agreement and disagreements; do not pretend ratings were collected until they are. A German-language response may sound unnatural when rendered with the default English local voice.

## Current evidence and limitations

The included replay run is a deterministic fixture exercise: its input audio is synthesized, STT simply returns the reference text and the LLM returns hand-written examples. Its apparent quality advantage and zero WER are by construction; its timings do not characterize cloud performance. Only local eSpeak actually synthesizes audio during replay. The API contract is tested using mock HTTP responses, not live API calls. A completed 48-turn live Groq benchmark is now available in [live-results](live-results/report.html); see [final findings](live_findings.md). The replay and live measurements are separate. Real recordings, semantic judging, streaming, security hardening, cost tracking, model snapshots and a larger held-out corpus are future work.
