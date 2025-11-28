
# 📘 RetailCopilot – Hybrid RAG + NL2SQL Agent (DSPy)

This project implements a **Hybrid Retail Analytics Copilot** using:

- **DSPy** (Router, Planner, NL→SQL, Synthesizer)  
- **Local LLM via Ollama (phi3.5-mini)**  
- **TF-IDF Retriever for RAG**  
- **SQLite (Northwind) for SQL execution**  
- **LangGraph-style orchestration** (without requiring LangGraph installed)

The system answers questions that require:

- **RAG-only** (documents)  
- **SQL-only** (database)  
- **Hybrid** (documents + SQL + reasoning)

The agent follows a node-based pipeline with validation + repair loop.

---

# 📂 Project Structure

```
RAG_retail/
│   README.md
│   requirements.txt
│   run_agent_hybrid.py
│   fine_tune_dspy.py
│   test_ret.py
│   test_sql.py
│   test_dspy.py
│   outputs_hybrid.jsonl
│   sample_questions_hybrid_eval.jsonl
│
├── agent/
│   ├── graph_hybrid.py
│   ├── dspy_signatures.py
│   ├── __init__.py
│   │
│   ├── rag/
│   │   ├── retrieval.py
│   │   └── __init__.py
│   │
│   ├── tools/
│   │   ├── sqlite_tool.py
│   │   └── __init__.py
│
├── docs/
│       catalog.md
│       kpi_definitions.md
│       marketing_calendar.md
│       product_policy.md
│
└── data/
        northwind.sqlite
```

---

# ⚙️ System Architecture (LangGraph-Style)

## ✔ Node Pipeline

```
                ┌────────────────┐
                │   Router       │
                └───────┬────────┘
                        │ (rag/sql/hybrid)
                ┌───────┴────────┐
  ┌────────────▶│   Retriever    │───────────────┐
  │             └───────┬────────┘               │RAG docs
  │                     ▼                        │
  │             ┌──────────────┐                 │
  │             │   Planner     │                 │
  │             └───────┬──────┘                 │
  │                     ▼                        │
  │             ┌──────────────┐     SQL         │
  │             │  NL → SQL     │─────────────┐  │
  │             └───────┬──────┘             ▼  │
  │                     ▼              ┌──────────────┐
  │             ┌──────────────┐      │   Executor    │
  │             │  Synthesizer │◀─────┤  (SQLite)     │
  │             └───────┬──────┘      └──────────────┘
  │                     ▼
  │             ┌──────────────┐
  └─────────────│  Validator   │
                └──────────────┘
                     ▲
                     │ repair loop
```

---

# 🧠 DSPy Modules Used

| Module               | Purpose |
|----------------------|---------|
| **RouterModule**     | Route query to rag/sql/hybrid |
| **PlannerModule**    | Create constraints for SQL generation |
| **NLtoSQLModule**    | Convert NL → SQL using DSPy teleprompting |
| **SynthesizerModule**| Merge SQL/RAG |
| **BootstrapFewShot** | Fine-tune NL→SQL |
| **Validator**        | Check format_hint |

---

# 🎯 Training (NL → SQL)

Trained using DSPy BootstrapFewShot:

```
python fine_tune_dspy.py
```

This produces:

```
trained_nl2sql.pkl
```

Loaded in the hybrid agent:

```python
with open("trained_nl2sql.pkl", "rb") as f:
    self.nl_to_sql = pickle.load(f)
```

Fallback: untrained module.

---

# 📘 RAG Documents

Included in `/docs`:

- `product_policy.md`
- `marketing_calendar.md`
- `kpi_definitions.md`
- `catalog.md`

Indexed using a TF-IDF vectorizer.

---

# 🗄️ Database

SQLite DB:

```
data/northwind.sqlite
```

Executed via:

```
SQLiteTool
```

---

# 📝 Evaluation File (Required)

`sample_questions_hybrid_eval.jsonl` includes 6 required hybrid/SQL/RAG tasks.

Cost-of-goods assumption:

```
COGS ≈ 0.7 * UnitPrice
```

---

# ▶️ Running the Hybrid Agent

```
python run_agent_hybrid.py 
```

Outputs written to:

```
outputs_hybrid.jsonl
```

Each output includes:

```json
{
  "id": "...",
  "final_answer": ...,
  "sql": "...",
  "confidence": 0.9,
  "explanation": "...",
  "citations": [...]
}
```

---

# 🧹 Notes

- All runs are 100% local.
- DSPy teleprompting improves SQL generation.
- Repair loop handles bad SQL.
- RAG retrieval uses TF-IDF.
