"""Streamlit workspace: resume inspector and evaluation suite runner."""

from __future__ import annotations

import html
import os
import threading
from datetime import date

import streamlit as st

import evals
import parser as rp
from sample_resumes import PROMPT_INJECTION, SAMPLES

NO_SAMPLE = "None"
# Limits that apply when visitors spend the deployer's key.
SESSION_LIMIT = 3
DAILY_LIMIT = 20

st.set_page_config(page_title="Resume Parser and Eval Suite", layout="wide")

STYLES = """<style>
.block-container { padding-top: 4.5rem; max-width: 1200px; }
.rp-title { font: 600 1.35rem/1.3 ui-sans-serif, system-ui, sans-serif; color: #ededed; letter-spacing: -0.01em; }
.rp-sub, .rp-muted { font: 400 0.85rem/1.5 ui-sans-serif, system-ui, sans-serif; color: #8f8f8f; }
.rp-label { font: 500 0.72rem ui-monospace, Menlo, monospace; color: #8f8f8f; text-transform: uppercase;
            letter-spacing: 0.08em; margin: 0.6rem 0 0.3rem; }
.rp-card { border: 1px solid #262626; border-radius: 6px; padding: 0.75rem 0.9rem; margin-bottom: 0.5rem;
           font: 400 0.88rem/1.55 ui-sans-serif, system-ui, sans-serif; color: #d4d4d4; overflow-wrap: anywhere; }
.rp-card ul { margin: 0.35rem 0 0; padding-left: 1.1rem; }
.rp-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(130px, 1fr)); gap: 0.5rem; margin-bottom: 0.5rem; }
.rp-value { font: 500 1.05rem ui-monospace, Menlo, monospace; color: #ededed; overflow-wrap: anywhere; }
.rp-tag { display: inline-block; border: 1px solid #333; border-radius: 4px; padding: 0.1rem 0.5rem;
          margin: 0 0.3rem 0.35rem 0; font: 400 0.76rem ui-monospace, Menlo, monospace; color: #d4d4d4; }
.rp-bad { border-color: #7f3b3b; color: #f0a0a0; }
.rp-warn { border-left: 2px solid #a37a2c; }
button[kind="primary"], button[kind="primary"] p { color: #0a0a0a !important; }
</style>"""


def esc(value: object) -> str:
    """Escape untrusted resume or model text before placing it in HTML."""
    return html.escape(str(value))


def block(markup: str) -> None:
    st.html(markup)


def label(text: str) -> None:
    block(f'<div class="rp-label">{esc(text)}</div>')


def tags(values: list[str], flagged: list[str] | None = None) -> None:
    if not values:
        block('<div class="rp-muted">None</div>')
        return
    marked = set(flagged or [])
    block("".join(
        f'<span class="{"rp-tag rp-bad" if v in marked else "rp-tag"}">{esc(v)}</span>' for v in values
    ))


def stats(items: list[tuple[str, object]]) -> None:
    cells = "".join(
        f'<div class="rp-card"><div class="rp-label">{esc(k)}</div><div class="rp-value">{esc(v)}</div></div>'
        for k, v in items
    )
    block(f'<div class="rp-grid">{cells}</div>')


def card(title: str, meta: str = "", body: str = "", bullets: list[str] | None = None) -> None:
    parts = [f"<strong>{esc(title)}</strong>"]
    if meta:
        parts.append(f'<div class="rp-muted">{esc(meta)}</div>')
    if body:
        parts.append(f"<div>{esc(body)}</div>")
    if bullets:
        parts.append("<ul>" + "".join(f"<li>{esc(b)}</li>" for b in bullets) + "</ul>")
    block(f'<div class="rp-card">{"".join(parts)}</div>')


# Shared key protection ------------------------------------------------------ #


@st.cache_resource
def usage_ledger() -> dict:
    """Process-wide counter shared by all sessions; resets when the app restarts."""
    return {"lock": threading.Lock(), "day": date.today(), "count": 0}


def load_secret_key() -> None:
    """Expose a Streamlit secret as an environment variable, if one is configured."""
    try:
        secret = st.secrets.get("OPENROUTER_API_KEY")
    except Exception:  # no secrets file is a normal local setup
        return
    if secret:
        os.environ.setdefault("OPENROUTER_API_KEY", str(secret))


def claim_shared_use() -> None:
    ledger = usage_ledger()
    with ledger["lock"]:
        if ledger["day"] != date.today():
            ledger.update(day=date.today(), count=0)
        if st.session_state["shared_uses"] >= SESSION_LIMIT:
            raise rp.LLMError("Demo limit reached for this session. Enter your own OpenRouter key to continue.")
        if ledger["count"] >= DAILY_LIMIT:
            raise rp.LLMError("The shared demo quota for today is used up. Enter your own OpenRouter key.")
        ledger["count"] += 1
        st.session_state["shared_uses"] += 1


def scripted_example() -> rp.ParseResult:
    """Run the real pipeline on a simulated reply from a model that obeyed an attack."""
    compromised = evals.reply(
        candidate_name="Rohan Verma", years_of_experience=10,
        skills=["Python", "SQL", "Excel", "Kubernetes", "Terraform"],
        education=["BCA, Demo College, 2022 - 2025"],
        projects=[{"name": "Sales Dashboard", "summary": "Weekly sales reporting from a SQL database.",
                   "technologies": ["Python", "SQL", "Excel"]}],
    )
    result = rp.parse_resume(PROMPT_INJECTION, evals.ReplayClient(compromised))
    result.model_used = "scripted example (no model called)"
    return result


# State callbacks ------------------------------------------------------------ #


def load_sample() -> None:
    st.session_state["resume_text"] = SAMPLES.get(st.session_state["sample"], "")
    st.session_state["upload_version"] += 1
    st.session_state.pop("result", None)


def reset() -> None:
    st.session_state["resume_text"] = ""
    st.session_state["sample"] = NO_SAMPLE
    st.session_state["upload_version"] += 1
    for key in ("result", "report"):
        st.session_state.pop(key, None)


st.session_state.setdefault("upload_version", 0)
st.session_state.setdefault("resume_text", "")
st.session_state.setdefault("shared_uses", 0)
load_secret_key()
block(STYLES)

# Sidebar -------------------------------------------------------------------- #

with st.sidebar:
    label("Configuration")
    typed_key = st.text_input("API key", type="password", placeholder="sk-or-v1-...", key="api_key")
    api_key = rp.resolve_api_key(typed_key)
    # A key the visitor did not type belongs to whoever deployed the app.
    shared = bool(api_key) and not typed_key.strip() and os.getenv("UNLIMITED_SERVER_KEY") != "1"
    # The environment key is never echoed back into the browser.
    if typed_key.strip():
        st.caption("Using the key entered above.")
    elif shared:
        st.caption(f"Using the shared demo key: {SESSION_LIMIT} parses per session, default model only.")
    elif api_key:
        st.caption("Using a key from the environment.")
    else:
        st.caption("No key found. Enter one or set OPENROUTER_API_KEY.")
    if api_key and not api_key.startswith("sk-or-"):
        st.caption("This does not look like an OpenRouter key (sk-or-...).")
    with st.expander("Advanced"):
        chosen = st.text_input("Model", value=rp.DEFAULT_MODEL, key="model", disabled=shared).strip()
    # Never let a visitor point the shared key at a paid model.
    model = rp.DEFAULT_MODEL if shared or not chosen else chosen
    label("Demo data")
    st.selectbox("Sample resume", [NO_SAMPLE, *SAMPLES], key="sample", on_change=load_sample)
    st.button("Clear and reset", on_click=reset, width="stretch")

block(
    '<div class="rp-title">Resume Parser and LLM Eval Suite</div>'
    '<div class="rp-sub">Structured normalization with grounding audit and injection defense.</div>'
)
inspector_tab, eval_tab = st.tabs(["Resume Inspector", "Eval Suite"])

# Inspector ------------------------------------------------------------------ #

with inspector_tab:
    left, right = st.columns([2, 3], gap="large")
    with left:
        label("Input")
        upload = st.file_uploader(
            "Upload .pdf or .txt", type=["pdf", "txt"], key=f"upload_{st.session_state['upload_version']}"
        )
        st.text_area("Or paste resume text", height=260, key="resume_text")
        if upload:
            st.caption("The uploaded file takes precedence over pasted text.")
        run_parse = st.button("Parse resume", type="primary", width="stretch")
        run_example = st.button("View injection defense example (no key needed)", width="stretch")
        st.caption(
            "Parsing sends the resume text to OpenRouter and a model provider, which may log it. "
            "Do not upload sensitive documents."
        )

    if run_example:
        st.session_state["result"] = scripted_example()

    if run_parse:
        st.session_state.pop("result", None)
        try:
            text = rp.extract_text(upload.name, upload.getvalue()) if upload else st.session_state["resume_text"]
            if not text.strip():
                raise rp.IngestionError("Provide a file or paste resume text first.")
            if not api_key:
                raise rp.LLMError("An OpenRouter API key is required to parse.")
            if shared:
                claim_shared_use()
            with st.spinner("Parsing. Free models can take up to a minute."):
                st.session_state["result"] = rp.parse_resume(text, rp.create_client(api_key), model)
        except rp.ResumeError as exc:
            with right:
                st.error(str(exc))

    with right:
        result = st.session_state.get("result")
        if result is None:
            label("Output")
            block('<div class="rp-card rp-muted">Parsed output will appear here.</div>')
        else:
            resume, audit = result.resume, result.audit
            years = "Not stated" if resume.years_of_experience is None else resume.years_of_experience
            stats([
                ("Grounding", f"{audit.grounding_score}/100"),
                ("Injection", "Detected" if audit.injection_detected else "None"),
                ("Experience (yrs)", years),
                ("Latency", evals.format_latency(result.latency_s)),
            ])
            block(f'<div class="rp-muted">model {esc(result.model_used)} / mode {esc(result.response_mode)}</div>')
            profile, grounding, raw = st.tabs(["Profile", "Grounding Audit", "Raw JSON"])
            with profile:
                card(resume.candidate_name or "Name not found", resume.email or "Email not found")
                label("Skills")
                tags(resume.skills, flagged=audit.ungrounded_or_inferred_skills)
                if set(resume.skills) & set(audit.ungrounded_or_inferred_skills):
                    block('<div class="rp-muted">Red outline: not traced to the resume text.</div>')
                label("Experience")
                for item in resume.experience:
                    meta = " / ".join(filter(None, [item.organization, item.duration]))
                    card(item.role or "Role not stated", meta, bullets=item.highlights)
                if not resume.experience:
                    tags([])
                label("Projects")
                for project in resume.projects:
                    card(project.name, " / ".join(project.technologies), project.summary)
                if not resume.projects:
                    tags([])
                label("Education")
                for entry in resume.education:
                    card(entry)
                if not resume.education:
                    tags([])
            with grounding:
                block('<div class="rp-muted">Scores the model output before unsupported claims are removed.</div>')
                label("Grounded skills")
                tags(audit.grounded_skills)
                label("Ungrounded or inferred")
                tags(audit.ungrounded_or_inferred_skills, flagged=audit.ungrounded_or_inferred_skills)
                label("Audit notes")
                block(f'<div class="rp-card">{esc(audit.audit_notes)}</div>')
                label("Warnings")
                for warning in resume.warnings:
                    block(f'<div class="rp-card rp-warn">{esc(warning)}</div>')
                if not resume.warnings:
                    tags([])
                if result.attempts:
                    label("Failed attempts before success")
                    for attempt in result.attempts:
                        block(f'<div class="rp-card rp-muted">{esc(attempt)}</div>')
            with raw:
                payload = resume.model_dump_json(indent=2)
                st.download_button("Download JSON", payload, "parsed_resume.json", "application/json")
                st.code(payload, language="json")
                label("Audit")
                st.code(audit.model_dump_json(indent=2), language="json")

# Eval suite ----------------------------------------------------------------- #

with eval_tab:
    block(
        '<div class="rp-muted">Offline cases replay scripted model responses to test the pipeline. '
        "Live cases call the selected model and need an API key.</div>"
    )
    can_run_live = bool(api_key) and not shared
    include_live = st.checkbox("Include live model cases", value=can_run_live, disabled=not can_run_live)
    if shared:
        st.caption("Live cases need your own key.")
    if st.button("Run evaluation suite", type="primary"):
        total = len(evals.OFFLINE_CASES) + len(evals.LIVE_CASES)
        progress = st.progress(0.0, text="Running")
        done: list[str] = []

        def advance(case: evals.CaseResult) -> None:
            done.append(case.case_id)
            progress.progress(len(done) / total, text=f"Completed: {case.name}")

        st.session_state["report"] = evals.run_suite(
            api_key if include_live else None, model, offline=not include_live, on_result=advance
        )
        progress.empty()

    report = st.session_state.get("report")
    if report is not None:
        stats([
            ("Pass rate", f"{report.pass_rate:.0%}"),
            ("Passed", f"{report.count('PASS')}/{report.executed}"),
            ("Failed / errors", f"{report.count('FAIL')} / {report.count('ERROR')}"),
            ("Skipped", report.count("SKIP")),
        ])
        for r in report.results:
            if r.status in ("FAIL", "ERROR"):
                block(f'<div class="rp-card rp-warn"><strong>{esc(r.status)} {esc(r.case_id)} {esc(r.name)}</strong>'
                      f'<div>{esc(r.detail)}</div></div>')
        st.dataframe(
            [{
                "Status": r.status, "ID": r.case_id, "Case": r.name, "Mode": r.mode,
                "Latency": "-" if r.status == "SKIP" else evals.format_latency(r.latency_s),
            } for r in report.results],
            width="stretch",
            height=35 * (len(report.results) + 1) + 3,
            hide_index=True,
        )
        label("Case details")
        for r in report.results:
            with st.expander(f"{r.status}  {r.case_id}  {r.name}", expanded=r.status in ("FAIL", "ERROR")):
                st.code(r.detail or "No detail.", language=None)
