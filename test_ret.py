from agent.rag.retrieval import build_and_index, retrieve

idx = build_and_index("docs")
results = retrieve(idx, "return window for unopened beverages", k=3)
print(results)
