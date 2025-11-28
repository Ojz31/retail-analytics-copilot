import json
import dspy
import pickle
from agent.dspy_signatures import NLtoSQLModule


dspy.configure(lm=dspy.LM("ollama/phi35mini"))


examples = []
with open("train_data.jsonl", "r", encoding="utf-8") as f:
    for line in f:
        if line.strip():
            ex = json.loads(line)

            example = dspy.Example(
                question=ex["question"],
                constraints=ex.get("constraints", {}),
                schema=ex.get("schema", {}),
                sql=ex["sql"]
            ).with_inputs("question", "constraints", "schema")

            examples.append(example)


trainer = dspy.BootstrapFewShot(examples)


trainer.metric = lambda example, prediction, trace=None: True


print("Training NL→SQL using BootstrapFewShot...")


trained_module = trainer.compile(
    NLtoSQLModule(),
    trainset=examples
)


with open("trained_nl2sql.pkl", "wb") as f:
    pickle.dump(trained_module, f)

print("Training complete! Saved -> trained_nl2sql.pkl")
