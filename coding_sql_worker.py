"""Restricted read-only SQLite worker launched in a separate Python process."""

import json
import re
import sqlite3
import sys
import time
from typing import Any

_IDENTIFIER = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,39}$")
_SQL_FUNCTIONS = {
    "abs",
    "avg",
    "coalesce",
    "count",
    "date",
    "datetime",
    "group_concat",
    "ifnull",
    "instr",
    "julianday",
    "length",
    "lower",
    "ltrim",
    "max",
    "min",
    "nullif",
    "round",
    "rtrim",
    "strftime",
    "substr",
    "sum",
    "time",
    "total",
    "trim",
    "typeof",
    "unicode",
    "upper",
}
_COLUMN_TYPES = {"INTEGER", "REAL", "TEXT", "NUMERIC"}
_MAX_RESULT_ROWS = 200
_QUERY_TIMEOUT_SECONDS = 0.4


class UnsafeQueryError(ValueError):
    """Raised when a submitted query is outside the read-only SQL subset."""


def _set_resource_limits(connection: sqlite3.Connection) -> bool:
    limit_values = (
        ("SQLITE_LIMIT_LENGTH", 300_000),
        ("SQLITE_LIMIT_SQL_LENGTH", 5_000),
        ("SQLITE_LIMIT_COLUMN", 32),
        ("SQLITE_LIMIT_EXPR_DEPTH", 32),
        ("SQLITE_LIMIT_COMPOUND_SELECT", 8),
        ("SQLITE_LIMIT_VDBE_OP", 200_000),
        ("SQLITE_LIMIT_FUNCTION_ARG", 32),
        ("SQLITE_LIMIT_ATTACHED", 0),
        ("SQLITE_LIMIT_TRIGGER_DEPTH", 0),
        ("SQLITE_LIMIT_VARIABLE_NUMBER", 100),
    )
    if not callable(getattr(connection, "setlimit", None)) or any(
        not hasattr(sqlite3, name) for name, _ in limit_values
    ):
        return False
    for name, value in limit_values:
        limit = getattr(sqlite3, name, None)
        if limit is not None:
            connection.setlimit(limit, value)
    return True


def _prepare_query(query: Any) -> str:
    if not isinstance(query, str) or not query.strip() or len(query) > 5_000:
        raise UnsafeQueryError("Enter a non-empty SQL query of at most 5,000 characters.")
    statement = query.strip()
    if statement.endswith(";"):
        statement = statement[:-1].rstrip()
    if ";" in statement:
        raise UnsafeQueryError("Run one SQL statement at a time.")
    if not re.match(r"^(SELECT|WITH)\b", statement, flags=re.IGNORECASE):
        raise UnsafeQueryError("Only read-only SELECT queries are allowed.")
    return statement


def _quote_identifier(value: Any) -> str:
    if not isinstance(value, str) or not _IDENTIFIER.fullmatch(value):
        raise UnsafeQueryError("The SQL problem contains an invalid identifier.")
    return f'"{value}"'


def _authorize(action: int, arg1: str | None, arg2: str | None, *_: Any) -> int:
    allowed = {
        getattr(sqlite3, "SQLITE_SELECT", -1),
        getattr(sqlite3, "SQLITE_READ", -2),
        getattr(sqlite3, "SQLITE_RECURSIVE", -3),
    }
    if action in allowed:
        if action == getattr(sqlite3, "SQLITE_READ", -2):
            if isinstance(arg1, str) and arg1.casefold().startswith("sqlite_"):
                return sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_OK
    if action == getattr(sqlite3, "SQLITE_FUNCTION", -4):
        function_name = (arg2 or arg1 or "").casefold()
        return (
            sqlite3.SQLITE_OK
            if function_name in _SQL_FUNCTIONS
            else sqlite3.SQLITE_DENY
        )
    return sqlite3.SQLITE_DENY


def _execute_case(
    query: str,
    tables: list[dict[str, Any]],
    case_data: dict[str, Any],
) -> dict[str, Any]:
    connection = sqlite3.connect(":memory:", isolation_level=None)
    try:
        if not _set_resource_limits(connection):
            raise UnsafeQueryError(
                "This Python/SQLite runtime lacks required query resource limits."
            )
        connection.enable_load_extension(False)
        connection.execute("PRAGMA trusted_schema = OFF")
        for table in tables:
            name = _quote_identifier(table.get("name"))
            columns = table.get("columns")
            if not isinstance(columns, list) or not columns:
                raise UnsafeQueryError("A SQL table has no valid columns.")
            definitions = []
            column_names = set()
            for column in columns:
                if not isinstance(column, dict):
                    raise UnsafeQueryError("A SQL table contains an invalid column.")
                column_name = column.get("name")
                column_type = column.get("type")
                if (
                    not isinstance(column_type, str)
                    or column_type not in _COLUMN_TYPES
                ):
                    raise UnsafeQueryError("A SQL table contains an invalid column type.")
                quoted_column = _quote_identifier(column_name)
                if column_name.casefold() in column_names:
                    raise UnsafeQueryError("A SQL table contains duplicate columns.")
                column_names.add(column_name.casefold())
                definitions.append(f"{quoted_column} {column_type}")
            connection.execute(
                f"CREATE TABLE {name} ({', '.join(definitions)})"
            )
            rows = case_data.get(table["name"])
            if not isinstance(rows, list) or len(rows) > 200:
                raise UnsafeQueryError("The SQL test data is invalid.")
            placeholder = ", ".join("?" for _ in columns)
            insert = f"INSERT INTO {name} VALUES ({placeholder})"
            for row in rows:
                if (
                    not isinstance(row, list)
                    or len(row) != len(columns)
                    or any(
                        not (
                            value is None
                            or isinstance(value, (str, int, float, bool))
                        )
                        for value in row
                    )
                ):
                    raise UnsafeQueryError("A SQL test-data row is invalid.")
                connection.execute(insert, row)

        connection.execute("PRAGMA query_only = ON")
        connection.set_authorizer(_authorize)
        deadline = time.monotonic() + _QUERY_TIMEOUT_SECONDS
        connection.set_progress_handler(
            lambda: int(time.monotonic() >= deadline), 500
        )
        cursor = connection.execute(query)
        rows = []
        output_size = 0
        while len(rows) <= _MAX_RESULT_ROWS:
            row = cursor.fetchone()
            if row is None:
                break
            row_values = list(row)
            output_size += sum(
                len(value.encode("utf-8"))
                if isinstance(value, str)
                else len(value)
                if isinstance(value, bytes)
                else 8
                for value in row_values
            )
            if output_size > 250_000:
                raise UnsafeQueryError("Query output exceeded the 250 KB size limit.")
            rows.append(row_values)
        if len(rows) > _MAX_RESULT_ROWS:
            raise UnsafeQueryError(
                f"Query output exceeded the {_MAX_RESULT_ROWS}-row limit."
            )
        return {
            "columns": [column[0] for column in cursor.description or []],
            "rows": rows,
        }
    except sqlite3.Error as exc:
        return {"error": str(exc)[:500]}
    except UnsafeQueryError as exc:
        return {"error": str(exc)[:500]}
    finally:
        connection.close()


def run(payload: dict[str, Any]) -> dict[str, Any]:
    if not callable(getattr(sqlite3.Connection, "setlimit", None)):
        raise UnsafeQueryError(
            "This Python/SQLite runtime lacks required query resource limits."
        )
    query = _prepare_query(payload.get("query"))
    tables = payload.get("sql_tables")
    test_cases = payload.get("test_cases")
    if (
        not isinstance(tables, list)
        or not 1 <= len(tables) <= 4
        or not isinstance(test_cases, list)
        or not 1 <= len(test_cases) <= 5
    ):
        raise UnsafeQueryError("The generated SQL test data is invalid.")
    results = []
    for test_case in test_cases:
        if not isinstance(test_case, dict) or not isinstance(test_case.get("data"), dict):
            raise UnsafeQueryError("A SQL test case is invalid.")
        results.append(_execute_case(query, tables, test_case["data"]))
    return {"results": results}


def main() -> None:
    try:
        raw_payload = sys.stdin.read(400_001)
        if len(raw_payload) > 400_000:
            raise UnsafeQueryError("The SQL test data exceeded the runner size limit.")
        payload = json.loads(raw_payload)
        if not isinstance(payload, dict):
            raise UnsafeQueryError("The SQL execution request is invalid.")
        result = run(payload)
    except (json.JSONDecodeError, UnsafeQueryError, TypeError) as exc:
        result = {"error": str(exc)[:500]}
    sys.stdout.write(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
