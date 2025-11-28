# agent/dspy_signatures.py

import dspy


# ============================================================
# ROUTER SIGNATURE + MODULE
# ============================================================

class RouteSignature(dspy.Signature):
    """Return which pipeline to use: rag | sql | hybrid"""
    question = dspy.InputField()
    route = dspy.OutputField(desc="One of: rag, sql, hybrid")


class RouterModule(dspy.Module):
    def __init__(self):
        super().__init__()
        self.predict = dspy.Predict(RouteSignature)

    def forward(self, question):
        pred = self.predict(question=question)
        route = pred.route.strip().lower()

        # Hard safety constraint
        if route not in ["rag", "sql", "hybrid"]:
            route = "hybrid"

        return route


# ============================================================
# PLANNER SIGNATURE + MODULE
# ============================================================

class PlannerSignature(dspy.Signature):
    """Planner extracts any useful constraints from RAG chunks."""
    question = dspy.InputField()
    retrieved_docs = dspy.InputField()
    constraints = dspy.OutputField(desc="dictionary of extraction constraints")


class PlannerModule(dspy.Module):
    def __init__(self):
        super().__init__()
        self.predict = dspy.Predict(PlannerSignature)

    def forward(self, question, retrieved_docs):
        pred = self.predict(question=question, retrieved_docs=retrieved_docs)

        # Ensure constraints is a dict
        if not isinstance(pred.constraints, dict):
            return {}
        return pred.constraints


# ============================================================
# NL → SQL SIGNATURE + MODULE
# ============================================================

class NLtoSQLSignature(dspy.Signature):
    question = dspy.InputField()
    constraints = dspy.InputField()
    schema = dspy.InputField()
    sql = dspy.OutputField(desc="A valid SQL query string")


class NLtoSQLModule(dspy.Module):
    def __init__(self):
        super().__init__()
        self.predict = dspy.Predict(NLtoSQLSignature)

    def forward(self, question, constraints, schema):
        pred = self.predict(question=question, constraints=constraints, schema=schema)

        sql = pred.sql if isinstance(pred.sql, str) else ""

        # Safety cleanup
        sql = sql.replace("```sql", "").replace("```", "").strip()

        return sql


# ============================================================
# SYNTHESIZER SIGNATURE + MODULE
# ============================================================

class SynthSignature(dspy.Signature):
    """Combine RAG + SQL results into a final JSON answer."""
    question = dspy.InputField()
    retrieved_docs = dspy.InputField()
    sql_output = dspy.InputField()
    format_hint = dspy.InputField()

    final_answer = dspy.OutputField()
    citations = dspy.OutputField()


class SynthesizerModule(dspy.Module):
    def __init__(self):
        super().__init__()
        self.predict = dspy.Predict(SynthSignature)

    def forward(self, question, retrieved_docs, sql_output, format_hint):
        pred = self.predict(
            question=question,
            retrieved_docs=retrieved_docs,
            sql_output=sql_output,
            format_hint=format_hint
        )

        # Guarantee final_answer exists
        final = pred.final_answer
        cits = pred.citations

        # Ensure citations is a list
        if not isinstance(cits, list):
            cits = []

        return final, cits
