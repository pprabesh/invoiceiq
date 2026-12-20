"""Ask questions across all invoices (step 6). Opens as the 'ask' page of `make app`."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from invoiceiq import store  # noqa: E402
from invoiceiq.qa import ask, build_index  # noqa: E402

DB_PATH = Path(os.environ.get("INVOICEIQ_DB", store.DEFAULT_DB))

EXAMPLES = [
    "What is the combined total of all USD invoices?",
    "Which vendor billed us the most in EUR?",
    "Which invoices are due in June 2026?",
    "Are there any duplicate invoices?",
    "What are the payment terms on the invoice from the largest vendor?",
]


@st.cache_resource
def get_index(path: str):
    return build_index(store.connect(path))


st.title("Ask about your invoices")
st.caption("Claude answers using SQL over the extracted data and search over the invoice pages.")

model = st.radio("Model", ["haiku", "sonnet"], horizontal=True, key="qa_model")
example = st.selectbox("Examples", [""] + EXAMPLES, key="qa_example")
question = st.text_input("Question", value=example, key="qa_question")

if st.button("Ask", type="primary", disabled=not question.strip()):
    with st.spinner("Thinking..."):
        try:
            ans = ask(question, DB_PATH, model=model, index=get_index(str(DB_PATH)))
        except Exception as e:  # show API errors (no key, no credit) in the page
            st.error(f"{type(e).__name__}: {e}")
            st.stop()
    st.markdown(ans.text)
    with st.expander(
        f"How Claude got there ({len(ans.tool_calls)} tool calls, ${ans.cost_usd:.4f})"
    ):
        for name, inp in ans.tool_calls:
            st.markdown(f"**{name}**")
            st.code(inp.get("sql") or json.dumps(inp), language="sql" if "sql" in inp else "json")
