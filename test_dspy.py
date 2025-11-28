import dspy
from agent.dspy_signatures import RouterModule

dspy.configure(lm=dspy.LM("ollama/phi35mini"))

router = RouterModule()
print(router("What is the return window for unopened beverages?"))
