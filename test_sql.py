from agent.tools.sqlite_tool import SQLiteTool

tool = SQLiteTool("data/northwind.sqlite")

print("Tables:", tool.list_tables())

print("Orders schema:", tool.table_info("Orders"))

res = tool.execute_sql("SELECT OrderID, CustomerID, OrderDate FROM Orders LIMIT 3;")
print(res)
