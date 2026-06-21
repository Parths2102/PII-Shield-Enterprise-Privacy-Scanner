"""
app.py  —  PII Shield  (enterprise edition v3)
===============================================
Engines
-------
  regex_engine  →  structured PII (Aadhaar, PAN, IP, Order ID, …)
  ai_engine     →  NER PII (names, orgs, addresses, jobs, relationships,
                            nationality / religion / ethnicity)

UI tabs
-------
  🔍  Scan          single text / file scan with full result breakdown
  📂  Batch scan    multi-file upload, summary table, CSV/JSON export
  ⚖️  Compare       two-document side-by-side PII diff
  📜  History       session scan log with risk trend chart
  🔑  Token vault   inspect reversible tokenisation vault
"""

from __future__ import annotations
import datetime
import io
import json
import re

import pandas as pd
import streamlit as st
from PyPDF2 import PdfReader
from docx import Document

from ai_engine import (
    NERHit,
    mask_ner_text,
    scan_with_ai,
    scan_with_ai_metadata,
)
from regex_engine import (
    ScanHit,
    get_all_patterns,
    get_confidence,
    get_token_vault,
    mask_full_text,
    scan_with_metadata,
    scan_with_regex,
)

RISK_WEIGHTS: dict[str, int] = {

    # Regex-detected
    "Aadhaar Number":      40,
    "PAN Card":            40,
    "Bank Account Number": 40,
    "Passport Number":     40,
    "Credit Card":         40,
    "Voter ID":            35,
    "GST Number":          30,
    "Driving Licence":     30,
    "VPA / UPI ID":        20,
    "Mobile Number":       15,
    "Email Address":       15,
    "Date of Birth":       15,
    "Age":                 10,
    "IP Address":           5,
    "IPv6 Address":         5,
    "Order ID":             5,
    "Employee ID":          5,
    "PIN Code":             5,
    "Vehicle Number":       5,

    # NER-detected
    "Person Name":         10,
    "Organization":        10,
    "Location":             5,
    "Address":             20,
    "Job Title":            5,
    "Nationality / Ethnicity / Religion": 25,
    "Relationship":        10,
}

CONFIDENCE_ICON = {"HIGH": "🔴", "MEDIUM": "🟡", "LOW": "🟢"}

DPDPA_CHECKLIST = [
    ("Aadhaar / PAN / Passport detected",           "Mark as Sensitive Personal Data; restrict access to DPO"),
    ("Mobile / Email detected",                     "Obtain explicit, purpose-specific consent before processing"),
    ("Bank Account / Credit Card detected",         "Apply tokenisation; PCI-DSS controls"),
    ("Address detected",                            "Classify as sensitive; limit cross-team sharing"),
    ("IP / Device identifiers detected",            "Log under technical identifiers; apply 30-day retention cap"),
    ("Date of Birth / Age detected",                "Check for minors (<18); apply parental-consent gate (Rule 10)"),
    ("Nationality / Religion / Ethnicity detected", "Sensitive category — requires explicit consent + DPO sign-off"),
    ("Scan result stored in session",               "Purge scan outputs per retention policy (default 30 days)"),
    ("Risk score ≥ 70 (Critical)",                  "Notify DPO; initiate DPIA within 72 hrs of any breach"),
    ("Cross-border data transfer possible",         "Log under DPDPA § 16; confirm adequacy decision"),
]

def detect_input_type(text: str) -> str:
    low = text.lower()
    if text.strip().startswith("{") or ("{" in text and "}" in text):
        return "api_payload"
    if any(x in low for x in ["dear", "regards", "subject:", "hello,"]):
        return "email"
    if any(x in low for x in ["order", "refund", "complaint", "delivery"]):
        return "chat_transcript"
    return "general"


def calculate_risk(regex_results: dict, ai_results: dict) -> int:
    score = sum(RISK_WEIGHTS.get(k, 0) for k in regex_results if regex_results[k])
    score += sum(RISK_WEIGHTS.get(k, 0) for k, v in ai_results.items() if v)
    return min(score, 100)


def get_risk_label(score: int) -> str:
    if score >= 70:  return "🚨 CRITICAL RISK"
    if score >= 30:  return "⚠️ MEDIUM RISK"
    return "✅ LOW RISK"


def build_audit_log(
    input_type: str,
    file_name: str,
    regex_results: dict,
    ai_results: dict,
    regex_hits: list[ScanHit],
    ner_hits: list[NERHit],
    score: int,
    mode: str,
) -> dict:
    risk_reason = [
        f"{k} detected (+{RISK_WEIGHTS.get(k, 0)})"
        for k in {**regex_results, **ai_results}
        if {**regex_results, **ai_results}.get(k)
        and RISK_WEIGHTS.get(k, 0) > 0
    ]
    return {
        "timestamp":      str(datetime.datetime.now()),
        "file":           file_name,
        "input_type":     input_type,
        "redaction_mode": mode,
        "regex_results":  {k: v for k, v in regex_results.items() if v},
        "ner_results":    {k: v for k, v in ai_results.items() if v},
        "regex_count":    sum(len(v) for v in regex_results.values()),
        "ner_count":      sum(len(v) for v in ai_results.values()),
        "total_hits":     len(regex_hits) + len(ner_hits),
        "risk_score":     score,
        "risk_level":     get_risk_label(score),
        "risk_reason":    risk_reason,
        "confidence_breakdown": {
            "HIGH":   sum(1 for h in regex_hits if h.confidence == "HIGH")
                    + sum(1 for h in ner_hits   if h.confidence == "HIGH"),
            "MEDIUM": sum(1 for h in regex_hits if h.confidence == "MEDIUM")
                    + sum(1 for h in ner_hits   if h.confidence == "MEDIUM"),
            "LOW":    sum(1 for h in regex_hits if h.confidence == "LOW")
                    + sum(1 for h in ner_hits   if h.confidence == "LOW"),
        },
    }


def dpdpa_compliance(regex_results: dict, ai_results: dict, score: int):
    checks = []
    all_found = {**regex_results, **ai_results}

    triggers = {
        0: any(all_found.get(k) for k in ("Aadhaar Number", "PAN Card", "Passport Number")),
        1: any(all_found.get(k) for k in ("Mobile Number", "Email Address")),
        2: any(all_found.get(k) for k in ("Bank Account Number", "Credit Card")),
        3: bool(all_found.get("Address")),
        4: any(all_found.get(k) for k in ("IP Address", "IPv6 Address")),
        5: any(all_found.get(k) for k in ("Date of Birth", "Age")),
        6: bool(all_found.get("Nationality / Ethnicity / Religion")),
        7: True,   # always — scan result is stored in session
        8: score >= 70,
        9: False,  # manual check — cannot be auto-detected
    }
    for i, (item, action) in enumerate(DPDPA_CHECKLIST):
        checks.append((item, action, triggers.get(i, False)))
    gap = int(sum(1 for _, _, t in checks if t) / len(checks) * 100)
    return gap, checks


def extract_text(uploaded_file) -> str:
    ext = uploaded_file.name.rsplit(".", 1)[-1].lower()
    if ext == "txt":
        return uploaded_file.read().decode("utf-8", errors="replace")
    if ext == "pdf":
        pdf = PdfReader(uploaded_file)
        return "".join(p.extract_text() or "" for p in pdf.pages)
    if ext == "docx":
        doc = Document(uploaded_file)
        return "\n".join(p.text for p in doc.paragraphs)
    if ext == "csv":
        return uploaded_file.read().decode("utf-8", errors="replace")
    if ext == "json":
        raw = uploaded_file.read().decode("utf-8", errors="replace")
        try:
            return json.dumps(json.loads(raw), indent=2)
        except Exception:
            return raw
    return ""


def highlight_diff(original: str, masked: str) -> str:
    orig_tokens = re.split(r'(\s+)', original)
    mask_tokens = re.split(r'(\s+)', masked)
    orig_html, mask_html = [], []
    for o, m in zip(orig_tokens, mask_tokens):
        o_e = o.replace("&", "&amp;").replace("<", "&lt;")
        m_e = m.replace("&", "&amp;").replace("<", "&lt;")
        if o == m:
            orig_html.append(o_e)
            mask_html.append(m_e)
        else:
            orig_html.append(f'<span style="background:#ffe0e0;border-radius:3px;padding:0 2px">{o_e}</span>')
            mask_html.append(f'<mark style="background:#d4f7d4;border-radius:3px;padding:0 2px">{m_e}</mark>')
    orig_out = "".join(orig_html).replace("\n", "<br>")
    mask_out = "".join(mask_html).replace("\n", "<br>")
    return f"""
    <div style="display:grid;grid-template-columns:1fr 1fr;gap:1rem;
                font-family:monospace;font-size:0.83rem">
      <div>
        <div style="font-weight:600;margin-bottom:6px;color:#c0392b">🔴 Original</div>
        <div style="background:#fff5f5;padding:10px;border-radius:6px;
                    border:1px solid #f5c6c6;white-space:pre-wrap;
                    word-break:break-word">{orig_out}</div>
      </div>
      <div>
        <div style="font-weight:600;margin-bottom:6px;color:#27ae60">🟢 Redacted</div>
        <div style="background:#f5fff5;padding:10px;border-radius:6px;
                    border:1px solid #c6f0c6;white-space:pre-wrap;
                    word-break:break-word">{mask_out}</div>
      </div>
    </div>"""


def _render_hits(hits, show_context: bool) -> None:
    """Shared renderer for both ScanHit and NERHit lists grouped by type."""
    by_type: dict[str, list] = {}
    for h in hits:
        by_type.setdefault(h.pii_type, []).append(h)

    for pii_type, type_hits in by_type.items():
        conf  = type_hits[0].confidence
        icon  = CONFIDENCE_ICON[conf]
        label = f"{icon} **{pii_type}** — {len(type_hits)} hit(s) · {conf}"
        with st.expander(label, expanded=(conf == "HIGH")):
            for h in type_hits:
                cols = st.columns([2, 2, 3] if show_context else [2, 2])
                cols[0].code(h.raw_value, language=None)
                cols[1].code(h.masked,    language=None)
                if show_context and len(cols) > 2 and h.context:
                    cols[2].caption(f"`{h.context}`")


if "scan_history" not in st.session_state:
    st.session_state.scan_history: list[dict] = []

st.set_page_config(
    page_title="PII Shield — Enterprise",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("🛡️ PII Shield — Enterprise Privacy Scanner")
st.caption(
"Advanced dual-engine detection using RegEx and AI-powered NER to identify and protect sensitive data. "
"Supports structured and unstructured PII, risk scoring, tokenization, and DPDPA 2023 compliance."
)

with st.sidebar:
    st.header("⚙️ Scanner settings")

    redaction_mode = st.radio(
        "Redaction mode",
        ["mask", "tokenise", "remove"],
        help=(
            "**mask** — replace with pattern (XXXX1234)\n\n"
            "**tokenise** — reversible token [TKN-…] stored in vault\n\n"
            "**remove** — replace with [REDACTED]"
        ),
    )

    st.markdown("---")

    all_pii_types = list(get_all_patterns().keys())
    selected_types = st.multiselect(
        "RegEx PII types to scan",
        options=all_pii_types,
        default=all_pii_types,
    )

    ner_types_all = [
        "Person Name", "Organization", "Location", "Address",
        "Job Title", "Nationality / Ethnicity / Religion", "Relationship",
    ]
    selected_ner_types = st.multiselect(
        "NER entity types to scan",
        options=ner_types_all,
        default=ner_types_all,
    )

    min_confidence = st.selectbox(
        "Minimum confidence to display",
        ["LOW", "MEDIUM", "HIGH"],
        index=0,
    )
    _conf_rank = {"LOW": 0, "MEDIUM": 1, "HIGH": 2}

    st.markdown("---")
    show_diff    = st.toggle("Side-by-side diff",     value=True)
    show_context = st.toggle("Context snippets",      value=True)
    show_chart   = st.toggle("PII breakdown chart",   value=True)
    mask_ner     = st.toggle("Apply NER masking to redacted doc", value=True,
                              help="Also replaces Person Names, Addresses, and Sensitive categories found by NER in the redacted document.")

    st.markdown("---")
    st.caption("RegEx values are masked before NER to prevent leakage to the NLP model.")


#  MAIN TABS

tab_scan, tab_batch, tab_compare, tab_history, tab_vault = st.tabs([
    "🔍 Scan",
    "📂 Batch scan",
    "⚖️ Compare",
    "📜 History",
    "🔑 Token vault",
])

#  TAB 1  —  SINGLE SCAN

with tab_scan:
    col_in, col_file = st.columns([2, 1])
    with col_in:
        user_input = st.text_area("Paste text / JSON / log:", height=200, key="t1_input")
    with col_file:
        uploaded  = st.file_uploader(
            "Or upload file",
            type=["txt", "pdf", "docx", "csv", "json"],
            key="t1_file",
        )
        file_text = ""
        if uploaded:
            file_text = extract_text(uploaded)
            st.success(f"✅ `{uploaded.name}` — {len(file_text):,} chars")

    if st.button("🔍 Scan", type="primary", key="t1_btn"):
        final_text  = user_input.strip() or file_text.strip()
        source_name = uploaded.name if uploaded else "pasted text"

        if not final_text:
            st.warning("Enter text or upload a file first.")
            st.stop()

        with st.spinner("Running RegEx + NER scan…"):
            # 1. RegEx pass
            input_type   = detect_input_type(final_text)
            regex_hits   = scan_with_metadata(final_text, allowed_types=selected_types, mode=redaction_mode)
            regex_results = scan_with_regex(final_text,    allowed_types=selected_types, mode=redaction_mode)

            # 2. Mask regex hits before sending to NER (privacy firewall)
            pre_ner_text = final_text
            for h in reversed(regex_hits):
                pre_ner_text = pre_ner_text[:h.start] + h.masked + pre_ner_text[h.end:]

            # 3. NER pass on pre-masked text
            ner_hits_raw = scan_with_ai_metadata(pre_ner_text)
            # Filter to selected NER types
            ner_hits     = [h for h in ner_hits_raw if h.pii_type in selected_ner_types]
            ai_results   = scan_with_ai(pre_ner_text)
            ai_results   = {k: v for k, v in ai_results.items() if k in selected_ner_types}

            # 4. Scores + log
            score        = calculate_risk(regex_results, ai_results)
            label        = get_risk_label(score)
            log          = build_audit_log(
                               input_type, source_name,
                               regex_results, ai_results,
                               regex_hits, ner_hits, score, redaction_mode)

            # 5. Produce masked document
            masked_text = mask_full_text(final_text, allowed_types=selected_types, mode=redaction_mode)
            if mask_ner:
                masked_text = mask_ner_text(masked_text)

        # ── Save to history ──────────────────────────────────────────────────
        st.session_state.scan_history.append({
            "time":  log["timestamp"],
            "file":  source_name,
            "score": score,
            "level": label,
            "hits":  log["total_hits"],
            "mode":  redaction_mode,
            "log":   log,
        })

        # ── Summary metrics ──────────────────────────────────────────────────
        c1, c2, c3, c4, c5, c6 = st.columns(6)
        c1.metric("Risk score",     f"{score}/100")
        c2.metric("RegEx hits",     log["regex_count"])
        c3.metric("NER hits",       log["ner_count"])
        c4.metric("High conf.",     log["confidence_breakdown"]["HIGH"])
        c5.metric("Sensitive cat.", len(ai_results.get("Nationality / Ethnicity / Religion", [])))
        c6.metric("Input type",     input_type.replace("_", " ").title())

        if "CRITICAL" in label:   st.error(label)
        elif "MEDIUM" in label:   st.warning(label)
        else:                     st.success(label)

        # ── Result inner tabs ────────────────────────────────────────────────
        rt1, rt2, rt3, rt4, rt5, rt6 = st.tabs([
            "🔎 RegEx findings",
            "🤖 NER findings",
            "📝 Redacted doc",
            "📊 Chart",
            "✅ DPDPA checklist",
            "📋 Full report",
        ])

        # RegEx findings ──────────────────────────────────────────────────────
        with rt1:
            visible_regex = [
                h for h in regex_hits
                if _conf_rank[h.confidence] >= _conf_rank[min_confidence]
            ]
            if visible_regex:
                _render_hits(visible_regex, show_context)
            else:
                st.info("No RegEx findings at or above the selected confidence level.")

        # NER findings ────────────────────────────────────────────────────────
        with rt2:
            visible_ner = [
                h for h in ner_hits
                if _conf_rank[h.confidence] >= _conf_rank[min_confidence]
            ]
            if visible_ner:
                _render_hits(visible_ner, show_context)
            else:
                st.info("No NER findings at or above the selected confidence level.")

        # Redacted doc ────────────────────────────────────────────────────────
        with rt3:
            if show_diff:
                st.markdown(highlight_diff(final_text, masked_text), unsafe_allow_html=True)
            else:
                st.text_area("Redacted output", masked_text, height=320)

            safe = masked_text.replace("`", "\\`").replace("\\", "\\\\")
            st.components.v1.html(f"""
            <button onclick="navigator.clipboard.writeText(`{safe}`)
                             .then(()=>this.textContent='✅ Copied!')
                             .catch(()=>this.textContent='❌ Failed')"
              style="padding:6px 14px;border:1px solid #6366f1;border-radius:6px;
                     background:#6366f1;color:#fff;cursor:pointer;font-size:13px">
              📋 Copy redacted text
            </button>""", height=48)

            st.download_button(
                "📥 Download redacted text",
                masked_text,
                file_name=f"redacted_{source_name}.txt",
                mime="text/plain",
            )

        # Chart ───────────────────────────────────────────────────────────────
        with rt4:
            if show_chart:
                all_findings = {**regex_results}
                for k, v in ai_results.items():
                    if v:
                        all_findings[k] = v
                if all_findings:
                    chart_df = pd.DataFrame({
                        "PII type": list(all_findings.keys()),
                        "Count":    [len(v) for v in all_findings.values()],
                        "Risk weight": [RISK_WEIGHTS.get(k, 0) for k in all_findings],
                    }).sort_values("Count", ascending=False)
                    st.subheader("Findings by type")
                    st.bar_chart(chart_df.set_index("PII type")["Count"])
                    st.subheader("Risk contribution by type")
                    st.bar_chart(chart_df.set_index("PII type")["Risk weight"])
                    st.dataframe(chart_df, use_container_width=True)
                else:
                    st.info("No findings to chart.")
            else:
                st.info("Chart toggled off in sidebar.")

        # DPDPA checklist ─────────────────────────────────────────────────────
        with rt5:
            gap, checks = dpdpa_compliance(regex_results, ai_results, score)
            st.metric("DPDPA obligation coverage", f"{gap}%")
            st.progress(gap / 100)
            st.markdown("---")
            for item, action, triggered in checks:
                icon = "🔴" if triggered else "⬜"
                st.markdown(f"{icon} **{item}**")
                if triggered:
                    st.caption(f"   ➜ {action}")

        # Full report ─────────────────────────────────────────────────────────
        with rt6:
            st.json(log)
            report_md = f"""# PII Scan Report
Generated  : {log['timestamp']}
File       : {source_name}
Input type : {input_type}
Mode       : {redaction_mode}

## Risk
Score : **{score}/100**
Level : **{label}**

## Reasons
{chr(10).join(f'- {r}' for r in log['risk_reason'])}

## Counts
- RegEx hits : {log['regex_count']}
- NER hits   : {log['ner_count']}
- Total      : {log['total_hits']}

## Confidence breakdown
- HIGH   : {log['confidence_breakdown']['HIGH']}
- MEDIUM : {log['confidence_breakdown']['MEDIUM']}
- LOW    : {log['confidence_breakdown']['LOW']}
"""
            dl1, dl2 = st.columns(2)
            dl1.download_button("📥 Report (Markdown)", report_md,
                                 file_name="PII_Report.md",  mime="text/markdown")
            dl2.download_button("📥 Report (JSON)",     json.dumps(log, indent=2),
                                 file_name="PII_Report.json", mime="application/json")


#  TAB 2  —  BATCH SCAN

with tab_batch:
    st.subheader("📂 Batch file scanner")
    batch_files = st.file_uploader(
        "Upload files (multiple allowed)",
        type=["txt", "pdf", "docx", "csv", "json"],
        accept_multiple_files=True,
        key="t2_files",
    )

    if st.button("🔍 Scan all", key="t2_btn") and batch_files:
        rows, logs = [], []
        prog = st.progress(0.0, text="Scanning…")
        for i, f in enumerate(batch_files):
            txt = extract_text(f)
            if not txt.strip():
                continue
            b_rhits   = scan_with_metadata(txt, allowed_types=selected_types,   mode=redaction_mode)
            b_rresult = scan_with_regex(txt,    allowed_types=selected_types,   mode=redaction_mode)
            b_pre     = txt
            for h in reversed(b_rhits):
                b_pre = b_pre[:h.start] + h.masked + b_pre[h.end:]
            b_nhits_raw = scan_with_ai_metadata(b_pre)
            b_nhits     = [h for h in b_nhits_raw if h.pii_type in selected_ner_types]
            b_ai        = scan_with_ai(b_pre)
            b_ai        = {k: v for k, v in b_ai.items() if k in selected_ner_types}
            b_score     = calculate_risk(b_rresult, b_ai)
            b_label     = get_risk_label(b_score)
            b_log       = build_audit_log(detect_input_type(txt), f.name,
                                          b_rresult, b_ai, b_rhits, b_nhits,
                                          b_score, redaction_mode)
            st.session_state.scan_history.append({
                "time": b_log["timestamp"], "file": f.name,
                "score": b_score, "level": b_label,
                "hits": b_log["total_hits"], "mode": redaction_mode, "log": b_log,
            })
            rows.append({"File": f.name, "Risk score": b_score, "Level": b_label,
                         "RegEx": b_log["regex_count"], "NER": b_log["ner_count"],
                         "Total": b_log["total_hits"]})
            logs.append(b_log)
            prog.progress((i + 1) / len(batch_files), text=f"Scanned {f.name}")

        prog.empty()
        if rows:
            df = pd.DataFrame(rows)
            st.dataframe(df, use_container_width=True)
            col_j, col_c = st.columns(2)
            col_j.download_button("📥 JSON report",    json.dumps(logs, indent=2),
                                   "batch_report.json",  "application/json")
            col_c.download_button("📥 CSV summary",    df.to_csv(index=False),
                                   "batch_summary.csv",  "text/csv")


#  TAB 3  —  COMPARE

with tab_compare:
    st.subheader("⚖️ Side-by-side PII comparison")
    ca, cb = st.columns(2)
    with ca:
        text_a = st.text_area("Document A", height=200, key="t3_a")
    with cb:
        text_b = st.text_area("Document B", height=200, key="t3_b")

    if st.button("⚖️ Compare", key="t3_btn") and (text_a or text_b):
        def _quick(t):
            rh = scan_with_metadata(t, allowed_types=selected_types, mode="mask")
            rr = scan_with_regex(t,    allowed_types=selected_types, mode="mask")
            pre = t
            for h in reversed(rh):
                pre = pre[:h.start] + h.masked + pre[h.end:]
            ai = scan_with_ai(pre)
            return rr, ai, calculate_risk(rr, ai)

        rr_a, ai_a, sc_a = _quick(text_a)
        rr_b, ai_b, sc_b = _quick(text_b)

        da, db = st.columns(2)
        with da:
            st.metric("Doc A — risk",  f"{sc_a}/100")
            st.metric("Doc A — regex hits", sum(len(v) for v in rr_a.values()))
            for k, v in rr_a.items():
                st.markdown(f"**{k}** ({len(v)}): " + ", ".join(f"`{x}`" for x in v))
            for k, v in ai_a.items():
                if v: st.markdown(f"**{k}** ({len(v)}): " + ", ".join(f"`{x}`" for x in v))
        with db:
            st.metric("Doc B — risk",  f"{sc_b}/100")
            st.metric("Doc B — regex hits", sum(len(v) for v in rr_b.values()))
            for k, v in rr_b.items():
                st.markdown(f"**{k}** ({len(v)}): " + ", ".join(f"`{x}`" for x in v))
            for k, v in ai_b.items():
                if v: st.markdown(f"**{k}** ({len(v)}): " + ", ".join(f"`{x}`" for x in v))

        only_a = set({**rr_a, **{k: v for k, v in ai_a.items() if v}}) \
               - set({**rr_b, **{k: v for k, v in ai_b.items() if v}})
        only_b = set({**rr_b, **{k: v for k, v in ai_b.items() if v}}) \
               - set({**rr_a, **{k: v for k, v in ai_a.items() if v}})
        if only_a: st.warning(f"PII only in Doc A: {', '.join(only_a)}")
        if only_b: st.warning(f"PII only in Doc B: {', '.join(only_b)}")
        if not only_a and not only_b:
            st.success("Both documents expose the same PII types.")


#  TAB 4  —  HISTORY

with tab_history:
    st.subheader("📜 Session scan history")
    if not st.session_state.scan_history:
        st.info("No scans yet.")
    else:
        if st.button("🗑 Clear history"):
            st.session_state.scan_history = []
            st.rerun()
        rows = [{"Time": h["time"][:19], "File": h["file"],
                 "Score": h["score"],    "Level": h["level"],
                 "Hits":  h["hits"],     "Mode":  h["mode"]}
                for h in st.session_state.scan_history]
        st.dataframe(pd.DataFrame(rows), use_container_width=True)
        if len(rows) > 1:
            trend = pd.DataFrame({
                "Scan": [f"{r['Time'][-8:]} {r['File'][:12]}" for r in rows],
                "Risk score": [r["Score"] for r in rows],
            })
            st.line_chart(trend.set_index("Scan")["Risk score"])
        st.download_button(
            "📥 Export all logs (JSON)",
            json.dumps([h["log"] for h in st.session_state.scan_history], indent=2),
            "all_scan_logs.json", "application/json",
        )


#  TAB 5  —  TOKEN VAULT

with tab_vault:
    st.subheader("🔑 Token vault")
    st.caption(
        "Populated when redaction mode is **tokenise**. "
        "In production, replace with HashiCorp Vault / AWS KMS / Azure Key Vault."
    )
    vault = get_token_vault()
    if not vault:
        st.info("Vault is empty. Run a scan in **tokenise** mode to populate it.")
    else:
        df_v = pd.DataFrame([{"Token": k, "Original value": v} for k, v in vault.items()])
        st.dataframe(df_v, use_container_width=True)
        st.download_button("📥 Export vault (CSV)", df_v.to_csv(index=False),
                           "token_vault.csv", "text/csv")
        st.warning("⚠️ In-memory only — lost on page reload. Integrate a persistent encrypted store for production.")
