import sqlite3
from typing import Dict, Any, List, Optional


class SQLiteTool:
    """
    Simple wrapper around sqlite3 providing:
      - execute_sql(query)  -> {columns, rows, error}
      - get_schema()        -> list of table -> columns
      - table_info(table)   -> list of column metadata
    """

    def __init__(self, db_path: str = "data/northwind.sqlite"):
        self.db_path = db_path

    def _connect(self):
        """Return a new sqlite3 connection with row factory."""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def execute_sql(self, query: str) -> Dict[str, Any]:
        """
        Execute SQL query and return:
            {
                "columns": [...],
                "rows": [...],   # list of dicts
                "error": None or str
            }
        """
        try:
            conn = self._connect()
            cur = conn.cursor()
            cur.execute(query)
            rows_raw = cur.fetchall()
            columns = [desc[0] for desc in cur.description] if cur.description else []


            rows = [dict(row) for row in rows_raw]

            conn.close()
            return {"columns": columns, "rows": rows, "error": None}

        except Exception as e:
            return {"columns": [], "rows": [], "error": str(e)}

    def table_info(self, table_name: str) -> List[Dict[str, Any]]:
        """
        Return PRAGMA table_info results for a table.
        Each row has: cid, name, type, notnull, dflt_value, pk
        """
        q = f'PRAGMA table_info("{table_name}");'
        res = self.execute_sql(q)
        return res["rows"]

    def list_tables(self) -> List[str]:
        """Return list of table names in the DB."""
        q = "SELECT name FROM sqlite_master WHERE type='table';"
        res = self.execute_sql(q)
        return [r["name"] for r in res["rows"]]

    def get_schema(self) -> Dict[str, List[Dict[str, Any]]]:
        """
        Return a dict of:
        {
           "Orders": [...columns...],
           "Order Details": [...],
           ...
        }
        """
        schema = {}
        tables = self.list_tables()
        for t in tables:
            schema[t] = self.table_info(t)
        return schema



if __name__ == "__main__":
    tool = SQLiteTool("data/northwind.sqlite")

    print("Tables:")
    print(tool.list_tables())

    print("\nOrders table info:")
    print(tool.table_info("Orders"))

    print("\nTest SQL:")
    out = tool.execute_sql("SELECT OrderID, CustomerID FROM Orders LIMIT 5;")
    print(out)
