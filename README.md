# Resume Parser and LLM Evaluation Suite

A Streamlit tool that normalizes resumes into a typed schema, verifies the output
against the source text, and ships with a repeatable evaluation harness.

**Live demo:** https://resume-eval-suite.streamlit.app/

Click "View injection defense example" for an instant result, no API key needed.

## Architecture

```
PDF / TXT / paste
  -> clean_text              unicode normalization, invisible characters, bullets
  -> quarantine_injections   instruction-like segments redacted
  -> LLM (OpenRouter)        json_schema, then json_object fallback
  -> extract_json_object     recovers fenced or chatty output
  -> Pydantic validation     ParsedResume
  -> audit_grounding         traces skills and claims back to the source
  -> post_process            deduplicates, removes planted or unsupported values
```

| File | Responsibility |
|---|---|
| `schemas.py` | Pydantic contracts |
| `parser.py` | Ingestion, injection defense, model calls, grounding |
| `evals.py` | Offline and live evaluation cases |
| `app.py` | Streamlit interface |
| `sample_resumes.py` | Fictional demo and test data |

Design principle: the model proposes, deterministic code verifies. The optional
model review in `audit_grounding(..., client=...)` can only make a verdict
stricter. The default parse path uses the deterministic audit alone.

## Local setup

Requires Python 3.10 or newer.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

export OPENROUTER_API_KEY="sk-or-v1-..."     # PowerShell: $env:OPENROUTER_API_KEY="sk-or-v1-..."
python -m streamlit run app.py
```

The key can also be entered in the sidebar. `GEMINI_API_KEY` is accepted as a
fallback only if it contains an OpenRouter key; a Google key is never sent to
OpenRouter.

## Evaluation

```bash
python evals.py                     # offline, plus live cases when a key is set
python evals.py --offline           # no network
python evals.py --model <model-id>  # pin a model for the live cases
```

Exit code is `0` when all executed cases pass and `1` otherwise. Skipped cases
are reported and excluded from the pass rate.

| Cases | What they establish |
|---|---|
| 01-12 (offline) | Pipeline behavior against scripted replies, including bad ones |
| L1-L5 (live) | Behavior of a real model combined with the pipeline |

A 100% offline pass rate is not a model accuracy figure. L3 disables redaction so
the model is exposed to the attack, and reports whether it resisted or the
pipeline had to block it.

`openrouter/free` picks a free model at random, so live results and latency vary
between runs. Pin a model ID for comparable numbers.

## Failure modes and fixes

| Failure | Handling | If it persists |
|---|---|---|
| Provider rejects `json_schema` | Falls back to `json_object` | Pin another model |
| Fenced or chatty JSON | Largest complete object is extracted, then validated | - |
| Truncated or unrelated JSON | Rejected; never accepted as an empty resume | Shorten input or change model |
| Slow upstream | 25 s timeout per request, 2 retries, no format fallback | Retry or change model |
| 401 / 402 / 403 / 429 | Fails immediately with a specific message | Check key, credits, rate limit |
| Scanned or image-only PDF | Clear ingestion error | OCR the file or paste text |
| Prompt injection in a resume | Redacted, flagged, planted skills removed | - |
| Unsupported years of experience | Removed or capped, with a warning | - |

With retries, one stalled request can take about 75 s before it fails.

## Known limitations

- Grounding proves a term appears in the resume, not that the claim is true.
- Descriptive skills also match other word forms on the same line ("deployed
  models" supports "Model Deployment"), which is slightly more lenient.
- It is lexical: paraphrases and unlisted synonyms are reported as ungrounded,
  and negations ("no Kubernetes experience") count as mentions.
- Injection detection is pattern based and English only. Novel phrasing can evade
  it, and an attacker can always list false skills as ordinary content.
- Text hidden visually in a PDF (white or tiny font) is extracted like any other.
- Organization, project and education claims are flagged in the audit, not removed.
- Two-column PDF layouts may extract in an unexpected order. No OCR is included.

## Privacy

Resume text, including contact details, is sent to OpenRouter and the upstream
model provider. Free providers may log or train on inputs. Use the fictional
samples for demos and check provider policies before parsing real resumes.

## Deploy to Streamlit Community Cloud

1. Push this folder to a GitHub repository. Confirm no secrets are committed.
2. At https://share.streamlit.io, choose **Create app** and select the repository,
   branch and `app.py`.
3. Optional: under **Advanced settings > Secrets**, add
   `OPENROUTER_API_KEY = "sk-or-v1-..."` so visitors can try parsing without a key.
   Use a dedicated key with a zero or very low credit limit.
4. Deploy. Dependencies are installed from `requirements.txt`.

When visitors use that shared key, the app allows 3 parses per session and 20 per
day, locks the model to `openrouter/free`, and disables live evals. The counters
live in memory and reset on restart, so the key's credit limit is the real guard.
OpenRouter allows 50 free-model requests per day without purchased credits, and
one parse can use more than one request. Set `UNLIMITED_SERVER_KEY=1` only for
private or local use.

Community Cloud puts apps to sleep after 12 hours without traffic; a visitor must
click to wake them.
