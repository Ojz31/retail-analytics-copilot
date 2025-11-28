# agent/graph_hybrid.py
"""
Hybrid LangGraph-style orchestrator for the RetailCopilot assignment.

Key points:
- Configure dspy LM before importing DSPy modules/signatures.
- Use fresh NLtoSQLModule() instances (do NOT load pickled DSPy modules).
- Safe citation handling (avoid sets with dicts).
"""

import json
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# -------------------------
# IMPORTANT: configure DSPy LM BEFORE importing modules that create dspy.Predict
# -------------------------
import dspy

# Change this model name if your local model has a different tag
# (this must match the model you pulled in Ollama)
try:
    dspy.configure(lm=dspy.LM("ollama/phi35mini"))
except Exception as e:
    # If configure fails, still allow imports to proceed; errors will appear later when calling .predict
    print("Warning: dspy.configure(...) failed or already configured:", e)

# Now import your module classes (they use dspy.Predict inside)
from agent.dspy_signatures import (
    RouterModule,
    PlannerModule,
    NLtoSQLModule,
    SynthesizerModule,
)

# Retriever + SQL tool
from agent.rag.retrieval import build_and_index, retrieve, RetrieverIndex
from agent.tools.sqlite_tool import SQLiteTool


# -------------------------
# Utilities
# -------------------------
def extract_table_names_from_sql(sql: str, known_tables: List[str]) -> List[str]:
    """Heuristic: find occurrences of known table names in SQL text."""
    if not sql:
        return []
    sql_lower = re.sub(r'["`]', '', sql.lower())
    found: List[str] = []
    for tbl in known_tables:
        if re.search(r'\b' + re.escape(tbl.lower()) + r'\b', sql_lower):
            found.append(tbl)
    return found


def validate_format(final_answer: Any, format_hint: str) -> Tuple[bool, str]:
    """
    Basic format validator.
    Accepts: int, float, object (dict), list[...] patterns.
    Returns (ok, message).
    """
    fmt = (format_hint or "").strip().lower()
    try:
        if fmt == "int":
            if isinstance(final_answer, int):
                return True, "ok"
            if isinstance(final_answer, (float, str)):
                # allow numeric strings that are whole numbers
                if float(final_answer).is_integer():
                    return True, "ok"
            return False, "expected int"

        if fmt == "float":
            if isinstance(final_answer, (int, float)):
                return True, "ok"
            if isinstance(final_answer, str):
                float(final_answer)
                return True, "ok"
            return False, "expected float"

        if fmt.startswith("{") and fmt.endswith("}"):
            if isinstance(final_answer, dict):
                return True, "ok"
            return False, "expected object/dict"

        if fmt.startswith("list"):
            if isinstance(final_answer, list):
                return True, "ok"
            return False, "expected list"

    except Exception as e:
        return False, f"validation exception: {e}"

    # fallback: accept
    return True, "ok"


# -------------------------
# Orchestrator Agent
# -------------------------
class RetailCopilot:
    def __init__(
        self,
        docs_dir: str = "docs",
        db_path: str = "data/northwind.sqlite",
        persist_index_dir: Optional[str] = None,
        trace_log: Optional[str] = None,
    ):
        # DSPy modules: instantiate fresh modules (do NOT load pickles)
        self.router = RouterModule()
        self.planner = PlannerModule()
        # IMPORTANT: use a fresh module instance (pickled DSPy objects break .predict)
        self.nl_to_sql = NLtoSQLModule()
        self.synthesizer = SynthesizerModule()

        # Retriever index: build (or reuse) TF-IDF index
        try:
            if persist_index_dir:
                self.index: RetrieverIndex = build_and_index(docs_dir, persist_index_dir)
            else:
                self.index: RetrieverIndex = build_and_index(docs_dir)
        except Exception as e:
            print("Warning: failed to build index:", e)
            # Still create a placeholder to avoid crashes; retrieve() may fail later
            self.index = None  # type: ignore

        # SQL tool
        self.sqltool = SQLiteTool(db_path)

        # trace log
        self.trace_log = trace_log
        if trace_log:
            Path(trace_log).parent.mkdir(parents=True, exist_ok=True)

        # known tables for citation extraction
        try:
            self.known_tables = self.sqltool.list_tables()
        except Exception:
            self.known_tables = []

    def _trace(self, entry: Dict[str, Any]):
        entry["ts"] = time.time()
        if self.trace_log:
            with open(self.trace_log, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry, default=str) + "\n")
        else:
            print(json.dumps(entry, default=str))

    # Node: Router
    def node_router(self, question: str) -> str:
        try:
            route = self.router(question)
            # ensure it's a sane route
            if isinstance(route, str) and route.strip().lower() in ("rag", "sql", "hybrid"):
                self._trace({"node": "router", "route": route})
                return route.strip().lower()
            # fallback default
            self._trace({"node": "router", "route": "hybrid (fallback)"})
            return "hybrid"
        except Exception as e:
            self._trace({"node": "router", "error": str(e)})
            return "hybrid"

    # Node: Retriever
    def node_retriever(self, question: str, k: int = 6) -> List[Dict[str, Any]]:
        if not self.index:
            return []
        try:
            results = retrieve(self.index, question, k=k)
            self._trace({"node": "retriever", "query": question, "hits": [(r.get("chunk_id"), r.get("score")) for r in results]})
            return results
        except Exception as e:
            self._trace({"node": "retriever", "error": str(e)})
            return []

    # Node: Planner
    def node_planner(self, question: str, retrieved_docs: List[Dict[str, Any]]) -> Dict[str, Any]:
        try:
            constraints = self.planner(question=question, retrieved_docs=retrieved_docs)
            # ensure dict
            if not isinstance(constraints, dict):
                constraints = {}
            self._trace({"node": "planner", "constraints": constraints})
            return constraints
        except Exception as e:
            self._trace({"node": "planner", "error": str(e)})
            return {}

    # Node: NL -> SQL
    def node_nl_to_sql(self, question: str, constraints: Dict[str, Any]) -> str:
        try:
            schema = self.sqltool.get_schema()
        except Exception:
            schema = {}
        try:
            sql_text = self.nl_to_sql(question=question, constraints=constraints, schema=schema)
            if sql_text is None:
                sql_text = ""
            sql_text = str(sql_text).strip()
            self._trace({"node": "nl_to_sql", "sql": (sql_text[:200] + "..." if len(sql_text) > 200 else sql_text)})
            return sql_text
        except Exception as e:
            self._trace({"node": "nl_to_sql", "error": str(e)})
            return ""

    # Node: Executor
    def node_executor(self, sql: str) -> Dict[str, Any]:
        if not sql:
            return {"columns": [], "rows": [], "error": None}
        try:
            out = self.sqltool.execute_sql(sql)
            self._trace({"node": "executor", "sql": (sql[:200] + "..." if len(sql) > 200 else sql), "error": out.get("error"), "rows": len(out.get("rows", []))})
            return out
        except Exception as e:
            self._trace({"node": "executor", "error": str(e)})
            return {"columns": [], "rows": [], "error": str(e)}

    # Node: Synthesizer
    def node_synthesizer(self, question: str, retrieved_docs: List[Dict[str, Any]], sql_output: Dict[str, Any], format_hint: str):
        try:
            final_answer, citations = self.synthesizer(question=question, retrieved_docs=retrieved_docs, sql_output=sql_output, format_hint=format_hint)
            # if synthesizer returns a single object (not tuple), handle gracefully
            if isinstance(final_answer, tuple) and citations is None:
                # weird case: model returned (answer, citations) as one value
                final_answer = final_answer[0]
                citations = list(final_answer[1:]) if len(final_answer) > 1 else []
            # ensure types
            if citations is None:
                citations = []
            # normalize citations into list of strings only (safe)
            safe_citations: List[str] = []
            if isinstance(citations, list):
                for c in citations:
                    if isinstance(c, str):
                        safe_citations.append(c)
                    else:
                        # try to stringify simple items (ids)
                        try:
                            safe_citations.append(str(c))
                        except Exception:
                            continue
            else:
                # single citation scalar
                try:
                    safe_citations = [str(citations)]
                except Exception:
                    safe_citations = []
            self._trace({"node": "synthesizer", "final_answer_preview": str(final_answer)[:200], "citations_count": len(safe_citations)})
            return final_answer, safe_citations
        except Exception as e:
            self._trace({"node": "synthesizer", "error": str(e)})
            # fallback: provide RAG-only summary if available
            summary = None
            try:
                # fallback simple merge of retrieved_docs titles or first chunks
                if retrieved_docs:
                    summary = retrieved_docs[0].get("content", "")[:500]
            except Exception:
                summary = "No answer"
            return summary, []

    # Node: Validator
    def node_validator(self, final_answer: Any, format_hint: str, sql_output: Dict[str, Any], retrieved_docs: List[Dict[str, Any]], sql_text: str) -> Tuple[bool, str]:
        ok, msg = validate_format(final_answer, format_hint)
        self._trace({"node": "validator", "ok": ok, "msg": msg})
        return ok, msg

    # High-level question answering with repair loop
    def answer_question(self, question: str, format_hint: str, max_retries: int = 2) -> Dict[str, Any]:
        trace_id = int(time.time() * 1000)
        self._trace({"event": "start_question", "id": trace_id, "question": question, "format_hint": format_hint})

        route = self.node_router(question)

        # initial
        retrieved_docs: List[Dict[str, Any]] = []
        if route in ("rag", "hybrid"):
            retrieved_docs = self.node_retriever(question, k=6)

        sql_text = ""
        sql_output: Dict[str, Any] = {"columns": [], "rows": [], "error": None}
        final_answer: Any = None
        citations: List[str] = []
        confidence = 0.0
        explanation = ""

        attempts = 0
        while True:
            attempts += 1
            try:
                if route in ("sql", "hybrid"):
                    constraints = self.node_planner(question, retrieved_docs)
                    sql_text = self.node_nl_to_sql(question, constraints)
                    if sql_text:
                        sql_output = self.node_executor(sql_text)
                    else:
                        sql_output = {"columns": [], "rows": [], "error": None}

                    if sql_output.get("error"):
                        raise RuntimeError(sql_output.get("error"))

                # synthesizer
                final_answer, synth_citations = self.node_synthesizer(question, retrieved_docs, sql_output, format_hint)

                # Build safe citations (strings only) and include used tables + chunk ids
                used_tables = extract_table_names_from_sql(sql_text or "", self.known_tables) if sql_text else []
                chunk_ids = [d.get("chunk_id") for d in retrieved_docs if isinstance(d, dict) and "chunk_id" in d]

                clean: List[str] = []
                for x in synth_citations or []:
                    if isinstance(x, str):
                        clean.append(x)
                    else:
                        # if x is dict or list, skip or stringify if safe
                        try:
                            clean.append(str(x))
                        except Exception:
                            continue
                for t in used_tables:
                    if isinstance(t, str):
                        clean.append(t)
                for c in chunk_ids:
                    if isinstance(c, str):
                        clean.append(c)

                # remove duplicates while preserving order
                seen = set()
                citations = []
                for c in clean:
                    if c not in seen:
                        seen.add(c)
                        citations.append(c)

                # validate format
                valid, msg = self.node_validator(final_answer, format_hint, sql_output, retrieved_docs, sql_text)
                if valid:
                    confidence = 0.9 if attempts == 1 else 0.6
                    explanation = "Generated successfully." if attempts == 1 else f"Repaired after {attempts-1} attempt(s)."
                    break
                else:
                    self._trace({"event": "validation_failed", "msg": msg, "attempt": attempts})
                    if attempts > max_retries:
                        explanation = f"Validation failed after {attempts} attempts: {msg}"
                        final_answer = final_answer or sql_output.get("rows", [])
                        confidence = 0.0
                        break
                    # repair strategy: regenerate only NL->SQL (or re-run planner)
                    continue

            except Exception as e:
                self._trace({"event": "exception", "error": str(e), "attempt": attempts})
                if attempts > max_retries:
                    explanation = f"Failed after {attempts} attempts: {e}"
                    final_answer = {"error": str(e)}
                    confidence = 0.0
                    break
                else:
                    # retry
                    continue

        out = {
            "final_answer": final_answer,
            "sql": sql_text or "",
            "confidence": float(confidence),
            "explanation": explanation,
            "citations": citations,
        }
        self._trace({"event": "end_question", "id": trace_id, "output_summary": {"sql_len": len(sql_text or ""), "rows": len(sql_output.get("rows", []))}})
        return out


# ---------------------------
# Batch runner compatible with the CLI script
# ---------------------------
def run_batch(batch_path: str, out_path: str, docs_dir: str = "docs", db_path: str = "data/northwind.sqlite", trace_log: Optional[str] = None):
    # load batch jsonl
    batch: List[Dict[str, Any]] = []
    with open(batch_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                batch.append(json.loads(line))

    agent = RetailCopilot(docs_dir=docs_dir, db_path=db_path, trace_log=trace_log)

    outputs: List[Dict[str, Any]] = []
    for item in batch:
        qid = item.get("id")
        question = item.get("question")
        format_hint = item.get("format_hint", "")
        print(f"Processing {qid} ...")
        out = agent.answer_question(question, format_hint, max_retries=2)
        out_record = {"id": qid, **out}
        outputs.append(out_record)

    with open(out_path, "w", encoding="utf-8") as f:
        for rec in outputs:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"Wrote {len(outputs)} outputs to {out_path}")


# If run directly, do a small smoke test (uses default filenames)
if __name__ == "__main__":
    SAMPLE_IN = "sample_questions_hybrid_eval.jsonl"
    SAMPLE_OUT = "outputs_hybrid.jsonl"
    LOG = "trace.log"
    if not Path(SAMPLE_IN).exists():
        print(f"{SAMPLE_IN} not found in cwd. Create per assignment.")
    else:
        run_batch(SAMPLE_IN, SAMPLE_OUT, docs_dir="docs", db_path="data/northwind.sqlite", trace_log=LOG)
