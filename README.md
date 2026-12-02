# VoiceAlign[README (1).md](https://github.com/user-attachments/files/35716793/README.1.md)
# VoiceAlign

**An instrumented voice-AI interaction and alignment research prototype.**

VoiceAlign connects speech recognition, an LLM API, and speech synthesis in a modular, turn-based pipeline. Its research question: *does a constraint-aware system prompt improve instruction fidelity on spoken tasks relative to a general assistant prompt, and what is the associated processing-latency trade-off?*

Designed as a portfolio project for applied AI research, human–AI interaction, and experimental evaluation. The system includes an interactive browser studio, two response strategies, a versioned test corpus, reproducible benchmarking, and machine-readable reports.

## Live benchmark | 2 December 2026

**48/48 completed turns** · 12 scenarios · 2 prompt strategies · 2 acoustic conditions · one repetition.

The published run used Groq Whisper Large V3 Turbo for STT, GPT-OSS 20B for text generation, and local eSpeak for TTS. Both strategies used the same audio and model configuration. This is measured live API behavior on synthetic speech, not a user study.

| Metric | Baseline | Constraint-aware |
|---|---:|---:|
| Mean lexical rubric score | 83.33% | 88.19% |
| All checks passed | 17/24 (70.83%) | 19/24 (79.17%) |
| Median server pipeline latency | 668.5 ms | 624.4 ms |
| P95 server pipeline latency | 808.4 ms | 786.9 ms |
| Mean WER | 8.76% | 8.76% |
| Completed turns | 24/24 | 24/24 |

![Rubric scores by acoustic condition](docs/figures/rubric_by_condition.png)

- **Quality:** +4.86 percentage points across 24 matched pairs; exploratory 95% scenario-cluster bootstrap interval −2.08 to +12.50 pp. The interval includes zero, so a reliable improvement has not been established.
- **Latency:** 6.6% lower observed median; paired mean difference −46.6 ms (exploratory interval −87.9 to −6.3 ms). The exact scenario sign-flip sensitivity test gives p = 0.0552; latency is session- and network-dependent.
- **Recovery:** the initial run completed 21/48 slots. Checkpoint/resume recovered the other 27 while preserving the original 21 successful records exactly. The original error type was `ProviderError`; HTTP status was not recorded. No automatic within-turn retry was logged in the recovered turns.

[Full live report](docs/live-results/report.html) · [Research findings and error analysis](docs/live_findings.md) · [Raw JSON](docs/live-results/results.json) · [CSV](docs/live-results/runs.csv) · [Initial checkpoint](docs/live-results/results.original.json)

Reproduce the published numerical analysis locally, without credentials or new API calls:

```bash
python scripts/verify_live_results.py
python -m voicealign.analyze --source docs/live-results/results.json --out runs/live-analysis
```

The raw WAV files are not included in this archive; their SHA-256 hashes and generation configuration are recorded. The bundled results can be reanalyzed offline, but exact cloud responses and latency cannot be reproduced on demand.

## Architecture

```mermaid
flowchart LR
    A[Microphone or audio file] --> B[FastAPI]
    B --> C[Groq or OpenAI transcription]
    C --> D[Groq or OpenAI LLM API]
    D --> E[ElevenLabs or local eSpeak]
    E --> F[Audio playback]
    C --> G[Metrics and evaluation]
    D --> G
    E --> G
    G --> H[JSON CSV HTML report]
```

| Stage | Implementation | Observability |
|---|---|---|
| Speech-to-text | Groq `whisper-large-v3-turbo` or OpenAI `gpt-transcribe` | Transcript, normalized word error rate, elapsed time |
| LLM | Groq Chat Completions (`openai/gpt-oss-20b`) or OpenAI Responses (`gpt-4.1-mini`) | Response text, input/output token counts, elapsed time |
| Text-to-speech | ElevenLabs Flash v2.5 (optional), or eSpeak local synthesis | Playable MP3/WAV, elapsed time |
| Interaction | FastAPI + accessible HTML/CSS/JavaScript, microphone recording, file upload | Side-by-side-in-sequence comparison, optional human usefulness rating, JSON export |
| Benchmark | Python, original synthetic speech corpus, paired prompt strategies | Per-turn results, rubric scores, WER, failure rate, p50/p95 latency, exploratory paired bootstrap |

**Important distinction:** this is a turn-based cascaded voice prototype, not a streaming or full-duplex real-time system. It studies instruction fidelity rather than claiming to solve general AI alignment. The offline replay substitutes scripted transcripts and responses for STT and LLM; local synthesis is real. Only live mode calls the external AI APIs.

## Quick start (Python 3.11–3.13)

Install [eSpeak NG](https://github.com/espeak-ng/espeak-ng) for local audio and the synthetic benchmark corpus. On Ubuntu/Debian/WSL:

```bash
sudo apt-get update && sudo apt-get install -y espeak-ng
```

On macOS, `brew install espeak` is an alternative. On Windows, install eSpeak NG and put its executable on PATH, or use WSL/Docker. Use a current Chrome, Firefox or Safari on localhost; microphone permissions are needed only for recording.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m uvicorn voicealign.app:app --host 127.0.0.1 --port 8000
```

Open <http://127.0.0.1:8000>. Choose **Offline fixture replay**, choose a task and click **Compare both strategies**. Listen to the synthetic input and output, inspect the rubric and stage timings, and export a turn. No account or API key is required for replay.

### Enable actual voice AI

1. Copy `.env.example` to `.env` (`cp .env.example .env`, or PowerShell `Copy-Item .env.example .env`).
2. **Free-tier route:** set `VOICEALIGN_PROVIDER=groq`, `GROQ_API_KEY` from <https://console.groq.com/keys>, and `VOICEALIGN_TTS=local`. Keep the account on the Free plan; requests are subject to quotas and regional/account availability. Alternatively set `VOICEALIGN_PROVIDER=openai` and `OPENAI_API_KEY` for the separately billed OpenAI API.
3. For natural cloud TTS, optionally set `ELEVENLABS_API_KEY` and `VOICEALIGN_TTS=elevenlabs`. With no ElevenLabs key, `VOICEALIGN_TTS=auto` uses local eSpeak. The default ElevenLabs voice ID is a stock voice from the official quickstart; use an available stock voice if that ID is unavailable.
4. Restart the server. Select **Live AI**, confirm consent and record a voice prompt or upload audio. Run the interaction to get an actual transcription, LLM response and synthesized reply.

Credentials are read server-side from environment variables, never passed to the browser. The app does not intentionally persist interactive recordings or transcripts. Audio and/or text are sent to the configured external providers in live mode; review their data policies. The browser's explicit JSON export contains the transcript and response. Use only non-sensitive or consented recordings. Provider charges may apply to each call; a compare operation makes two complete pipeline calls.

### Docker alternative

```bash
docker build -t voicealign .
docker run --rm -p 127.0.0.1:8000:8000 voicealign
# Live mode, after creating .env:
docker run --rm -p 127.0.0.1:8000:8000 --env-file .env voicealign
```

This is a local research app, not an authenticated public service. Do not expose it on the public internet without access control, rate limiting, request-size controls, HTTPS and a deployment/privacy review.

## Reproducible research experiment

```bash
# Free pipeline and report smoke test (not a model-quality experiment)
python -m voicealign.benchmark --mode replay --out runs/replay

# Small live smoke test: two complete API turns (charges may apply)
python -m voicealign.benchmark --mode live --confirm-paid --limit 1 --conditions clean --out runs/live-smoke

# Same design as the published run: 12 × 2 × 2 × 1 = 48 planned turns
# Choose a NEW output directory; this starts real API requests.
python -m voicealign.benchmark --mode live --confirm-paid --repeats 1 --out runs/new-live-study
# The first batch may exit incomplete; resume the same checkpoint until done.
python -m voicealign.resume --out runs/new-live-study --max-new 8 --delay 7 --confirm-paid
```

Each output directory contains generated WAV inputs, `runs.csv`, `results.json`, and an automatically generated `report.html`. All attempted turns, including errors, are recorded. Open the HTML report locally. The completed live result is bundled under `docs/live-results/`; credentials and quota are required only for new live collection. The included [replay report](docs/demo-report.html) is explicitly a software smoke test with scripted answers.

See [experimental protocol](docs/experiment.md) for metrics, design, interpretation and limitations. The [human evaluation sheet](docs/human-evaluation.csv) provides a template for an optional blinded review.

## Project layout

```text
voicealign/
  app.py            # local API and interactive application
  core.py           # provider adapters and instrumented speech pipeline
  evaluation.py     # WER, rubric checks and paired analysis
  benchmark.py      # synthetic corpus, randomized experiments and reports
  reliability.py    # bounded HTTP retries and safe diagnostics
  resume.py         # checkpoint recovery
  analyze.py        # offline report regeneration
  static/           # browser interface
data/scenarios.json # original reference transcripts and task rubrics
docs/               # protocol, replay outputs, live evidence and figures
scripts/            # offline result integrity checks and sensitivity analysis
tests/              # offline unit, HTTP-contract and integration tests
.github/workflows/  # offline CI on pushes and pull requests
```

## Testing

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

Tests cover word error rate, rubric evaluation, WAV synthesis, deterministic noise, audio validation, API adapter request contracts using mocked HTTP responses, error handling, API routes and report generation. CI does not need or use API credentials. Real model availability, cloud audio quality and network latency must be verified with a live smoke test.

## Roadmap

- Blinded human ratings of semantic correctness, usefulness and voice naturalness.
- Consent-based real-speaker dataset spanning diverse accents, languages and environments.
- Streaming and interruption handling (barge-in), time-to-first-audio and turn-taking latency.
- Broader evaluation sets and comparison of alternative model/provider configurations.

## API references

- [Groq speech recognition](https://console.groq.com/docs/speech-to-text)
- [Groq chat API](https://console.groq.com/docs/text-chat)
- [Groq rate limits](https://console.groq.com/docs/rate-limits)
- [OpenAI file transcription](https://developers.openai.com/api/docs/guides/speech-to-text)
- [OpenAI Responses API](https://developers.openai.com/api/reference/resources/responses/methods/create)
- [ElevenLabs text-to-speech](https://elevenlabs.io/docs/api-reference/text-to-speech/convert)
- [eSpeak NG](https://github.com/espeak-ng/espeak-ng)

All benchmark tasks are original fictional examples. No personal customer data or proprietary company data is included. This project is not affiliated with SAP, TUM, OpenAI or ElevenLabs.

## Resilient benchmark runner

For an existing run, keep `runs/live-full/` (including `audio/` and `results.json`).
Do not regenerate the original audio, change prompts or change models while resuming.
From the repository root in Windows PowerShell:

```powershell
.\.venv\Scripts\python.exe -m voicealign.resume --out runs/live-full --max-new 8 --delay 7 --confirm-paid
```

This processes at most eight unfinished slots per invocation, preserving successful records exactly.
It checks model configuration, prompt definitions, scenario file hash and WAV hashes, backs up the
original results as `results.original.json`, and writes a checkpoint after each attempted turn.
HTTP 429 and selected transient 5xx errors trigger up to two bounded exponential-backoff retries
at the failing HTTP stage, honoring Retry-After (including HTTP dates). Long waits exceeding the
65-second per-retry budget, known exhausted billing quotas, permanent HTTP errors and exhausted
retries stop the batch. Provider response bodies, headers containing credentials and secrets are
not saved. Safe error status/stage and retry timing are recorded when available.
Use `--retries 0` for no automatic retries; `--max-wait 65` controls the per-retry wait budget.
The seven-second pacing is a conservative starting point, not a guarantee of free-tier availability.
The `--confirm-paid` flag acknowledges real API calls; it does not purchase credits or ensure that
requests are free. Use the Groq free tier if you want to avoid charges.

Fresh live benchmarks create all planned slots before the first API call and run the first batch
of eight. Continue via `voicealign.resume` until complete. Do not run two processes against one
checkpoint. A process interrupted mid-request may repeat that unfinished request, but previously
committed successful turns are not replayed. A report regenerated without API calls is available via:

```powershell
.\.venv\Scripts\python.exe -m voicealign.analyze --source runs/live-full/results.json --out runs/live-analysis
```

### Research analysis

The report includes completion counts, results separated by acoustic condition, paired clean/noisy
contrasts within each strategy, and paired strategy contrasts within each condition. All contrasts
match scenario and repetition; strategy comparisons also match acoustic condition. Effects use
scenario-level means with equal scenario weights and exploratory 2,000-draw cluster-bootstrap
intervals. Missing results are never imputed. Report incomplete coverage and possible selection bias.
Retry wait is included in new turn latency and recorded separately; between-turn pacing is not.
Results collected across sessions may have time-dependent latency differences. Do not treat retries
as independent replicates or interpret an interval containing zero as proof of improvement.
The fixed synthetic English voice, limited scenarios and lexical rubrics are not evidence of
real-world speech accuracy or human preference. See [final findings](docs/live_findings.md) and [initial partial findings](docs/live_partial_findings.md) for the dated recovery history.
