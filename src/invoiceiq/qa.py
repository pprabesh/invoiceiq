"""Ask questions across all invoices.

    uv run python -m invoiceiq.qa "How much did we spend with each vendor in EUR?"

Claude gets three tools and decides which to use (a small agent):
- query_invoices: read-only SQL over the extracted data. Used for anything with numbers,
  because adding up totals is exact in SQL and unreliable for a language model.
- search_pages: keyword search (BM25) over the invoice pages. Used for wording, such as
  payment terms or what an item was. This is the retrieval part of RAG.
- find_duplicates: flags invoices that look like the same bill entered twice.

The SDK's tool runner handles the loop: Claude asks for a tool, our Python function runs
locally against invoiceiq.db, the result goes back, and Claude writes the final answer
with sources like [inv_003 p.2].
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sqlite3
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import anthropic
from anthropic import beta_tool
from dotenv import load_dotenv

from invoiceiq import store
from invoiceiq.extract import MODEL, MODELS, PRICES, ROOT, Usage
from invoiceiq.parse import read_pages

MAX_ROWS = 50
MAX_ITERATIONS = 8

SYSTEM_PROMPT = """\
You answer questions from an accounts-payable team about the invoices in their database.

Use the tools; do not answer from memory.
- For anything with numbers (totals, counts, sums, dates, "which vendor", "how many"), use
  query_invoices with SQL. Never add up numbers yourself.
- For wording on the documents (payment terms, what an item was, notes), use search_pages.
- To check for double billing, use find_duplicates.
- Amounts are in different currencies. Never add EUR, USD and GBP together; group by currency.
- Cite the invoices you used, e.g. [inv_003] or [inv_003 p.2].
- If the data does not answer the question, say so plainly.
Keep answers short: the answer first, then at most a few lines of supporting detail.
"""

TABLES_DOC = """\
Tables (SQLite):
  invoices(doc_id, status, invoice_number, vendor_name, bill_to_name, invoice_date,
           due_date, po_number, currency, subtotal, discount, shipping, tax, total, model,
           cost_usd)
    - dates are ISO text 'YYYY-MM-DD'; status is needs_review | auto_approved | approved
  line_items(doc_id, idx, description, quantity, unit_price, amount)
    - join on doc_id"""


# ---------------------------------------------------------------------------
# Search index (BM25)
# ---------------------------------------------------------------------------

_WORD = re.compile(r"[a-z0-9]+")


def _tokens(text: str) -> list[str]:
    return _WORD.findall(text.casefold())


@dataclass
class Page:
    doc_id: str
    page: int
    text: str


@dataclass
class SearchIndex:
    """Okapi BM25: scores pages by how often the query words appear, giving rare words
    more weight and not over-rewarding long pages."""

    pages: list[Page]
    k1: float = 1.5
    b: float = 0.75
    _tf: list[Counter] = field(init=False, repr=False)
    _df: Counter = field(init=False, repr=False)
    _avg_len: float = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._tf = [Counter(_tokens(p.text)) for p in self.pages]
        self._df = Counter(w for tf in self._tf for w in tf)
        self._avg_len = sum(sum(tf.values()) for tf in self._tf) / max(1, len(self._tf))

    def search(self, query: str, k: int = 5) -> list[tuple[float, Page]]:
        n = len(self.pages)
        scored = []
        for page, tf in zip(self.pages, self._tf, strict=True):
            length = sum(tf.values())
            score = 0.0
            for w in set(_tokens(query)):
                if w not in tf:
                    continue
                idf = math.log(1 + (n - self._df[w] + 0.5) / (self._df[w] + 0.5))
                f = tf[w]
                score += (
                    idf
                    * f
                    * (self.k1 + 1)
                    / (f + self.k1 * (1 - self.b + self.b * length / self._avg_len))
                )
            if score > 0:
                scored.append((score, page))
        return sorted(scored, key=lambda s: -s[0])[:k]


def build_index(conn: sqlite3.Connection, pdf_dir: Path = ROOT / "data" / "pdfs") -> SearchIndex:
    """Index each page's text layer. Scanned pages have none, so for those we index the
    fields Claude extracted instead (rendered as text)."""
    pages: list[Page] = []
    for row in store.list_invoices(conn):
        doc_id = row["doc_id"]
        pdf = pdf_dir / f"{doc_id}.pdf"
        readable = [p for p in read_pages(pdf) if not p.is_scanned] if pdf.exists() else []
        if readable:
            pages += [Page(doc_id, p.number, p.text) for p in readable]
        else:
            inv = json.loads(row["invoice_json"])
            items = "\n".join(f"{li['description']} {li['quantity']} x {li['unit_price']}"
                              for li in inv.pop("line_items"))  # fmt: skip
            text = "\n".join(f"{k}: {v}" for k, v in inv.items() if v is not None)
            pages.append(Page(doc_id, 1, f"{text}\n{items}"))
    return SearchIndex(pages)


# ---------------------------------------------------------------------------
# Tools (plain functions, so they can be tested without the API)
# ---------------------------------------------------------------------------


class UnsafeSQL(ValueError):
    pass


def run_sql(db_path: Path, sql: str) -> str:
    sql = sql.strip().rstrip(";").strip()
    if ";" in sql:
        raise UnsafeSQL("Only one statement is allowed.")
    if not re.match(r"(?is)^(select|with)\b", sql):
        raise UnsafeSQL("Only SELECT queries are allowed.")
    # mode=ro: the database itself refuses writes, whatever the query says.
    with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as conn:
        cur = conn.execute(sql)
        cols = [d[0] for d in cur.description]
        rows = cur.fetchmany(MAX_ROWS + 1)
    more = len(rows) > MAX_ROWS
    out = {"columns": cols, "rows": [list(r) for r in rows[:MAX_ROWS]]}
    if more:
        out["note"] = f"Showing the first {MAX_ROWS} rows; aggregate in SQL instead."
    return json.dumps(out, default=str)


def search(index: SearchIndex, query: str, k: int = 5) -> str:
    hits = index.search(query, k=max(1, min(k, 10)))
    if not hits:
        return "No matching pages."
    return "\n\n".join(f"[{p.doc_id} p.{p.page}] (score {s:.1f})\n{p.text[:1200]}" for s, p in hits)


def duplicates(db_path: Path) -> str:
    sql = """
        SELECT a.doc_id AS first, b.doc_id AS second, a.vendor_name, a.invoice_number,
               a.invoice_date, a.currency, a.total,
               CASE WHEN lower(a.invoice_number) = lower(b.invoice_number)
                    THEN 'same vendor and invoice number'
                    ELSE 'same vendor, date and total' END AS reason
        FROM invoices a JOIN invoices b ON a.doc_id < b.doc_id
         AND lower(a.vendor_name) = lower(b.vendor_name)
         AND (lower(a.invoice_number) = lower(b.invoice_number)
              OR (a.invoice_date = b.invoice_date AND abs(a.total - b.total) < 0.01))"""
    result = json.loads(run_sql(db_path, sql))
    return json.dumps(result) if result["rows"] else "No likely duplicates found."


def make_tools(db_path: Path, index: SearchIndex) -> list:
    @beta_tool
    def query_invoices(sql: str) -> str:
        """Run one read-only SQL SELECT query over the extracted invoice data and return
        the rows as JSON. Use for totals, counts, sums, dates and filters.

        Args:
            sql: A single SQLite SELECT statement. Tables:
                invoices(doc_id, status, invoice_number, vendor_name, bill_to_name,
                invoice_date, due_date, po_number, currency, subtotal, discount, shipping,
                tax, total, model, cost_usd) and line_items(doc_id, idx, description,
                quantity, unit_price, amount). Dates are 'YYYY-MM-DD' text.
        """
        try:
            return run_sql(db_path, sql)
        except (UnsafeSQL, sqlite3.Error) as e:
            return f"SQL error: {e}"

    @beta_tool
    def search_pages(query: str, k: int = 5) -> str:
        """Keyword search over the text of every invoice page. Returns the best matching
        pages with their invoice id and page number. Use for wording, not for sums.

        Args:
            query: Words to look for, e.g. "payment terms net 30" or "security audit".
            k: How many pages to return (1-10).
        """
        return search(index, query, k)

    @beta_tool
    def find_duplicates() -> str:
        """List pairs of invoices that look like the same bill entered twice: same vendor
        and invoice number, or same vendor, date and total."""
        return duplicates(db_path)

    return [query_invoices, search_pages, find_duplicates]


# ---------------------------------------------------------------------------
# Asking
# ---------------------------------------------------------------------------


@dataclass
class Answer:
    text: str
    tool_calls: list[tuple[str, dict]]
    model: str
    usage: Usage

    @property
    def cost_usd(self) -> float:
        return self.usage.cost_usd(self.model)


def ask(
    question: str,
    db_path: Path = store.DEFAULT_DB,
    client: anthropic.Anthropic | None = None,
    model: str = MODEL,
    index: SearchIndex | None = None,
) -> Answer:
    model = MODELS.get(model, model)
    client = client or anthropic.Anthropic()
    if index is None:
        index = build_index(store.connect(db_path))
    runner = client.beta.messages.tool_runner(
        model=model,
        max_tokens=4000,
        max_iterations=MAX_ITERATIONS,
        system=[{"type": "text", "text": SYSTEM_PROMPT, "cache_control": {"type": "ephemeral"}}],
        output_config={"effort": "low"},
        tools=make_tools(db_path, index),
        messages=[{"role": "user", "content": question}],
    )
    usage, calls, final = Usage(), [], None
    for message in runner:
        u = message.usage
        usage.input_tokens += u.input_tokens or 0
        usage.output_tokens += u.output_tokens or 0
        usage.cache_read_tokens += getattr(u, "cache_read_input_tokens", 0) or 0
        usage.cache_write_tokens += getattr(u, "cache_creation_input_tokens", 0) or 0
        calls += [(b.name, b.input) for b in message.content if b.type == "tool_use"]
        final = message
    text = "".join(b.text for b in final.content if b.type == "text") if final else ""
    if final is not None and final.stop_reason == "refusal":
        text = "The request was declined."
    return Answer(text=text.strip(), tool_calls=calls, model=model, usage=usage)


def main(argv: list[str] | None = None) -> None:
    load_dotenv(ROOT / ".env")
    parser = argparse.ArgumentParser(description="Ask a question across all invoices")
    parser.add_argument("question")
    parser.add_argument("--model", default="haiku")
    parser.add_argument("--db", type=Path, default=store.DEFAULT_DB)
    args = parser.parse_args(argv)
    ans = ask(args.question, args.db, model=args.model)
    print(ans.text)
    print()
    for name, inp in ans.tool_calls:
        print(f"  tool: {name} {json.dumps(inp)[:160]}")
    print(f"  ({ans.model}, ${ans.cost_usd:.4f})")


assert set(PRICES) >= set(MODELS.values())

if __name__ == "__main__":
    main()
