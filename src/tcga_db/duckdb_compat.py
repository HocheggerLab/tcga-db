"""Helpers for DuckDB 2.0 result semantics.

DuckDB 2.0 streams the result of ``execute()``: until a result has been
read to its end (or ``complete()``/``abort()`` is called), the
connection refuses any other work. ``fetchone()`` alone never reaches
the end, so every single-row read goes through :func:`fetch_one`.
"""

from typing import TYPE_CHECKING, Any

import duckdb

if TYPE_CHECKING:
    import pandas as pd


def fetch_one(result: duckdb.DuckDBPyConnection) -> tuple[Any, ...] | None:
    """Fetch the first row of an ``execute()`` result and release it.

    Args:
        result: The connection returned by ``execute()``.

    Returns:
        The first row, or ``None`` if the result is empty.
    """
    row = result.fetchone()
    if row is not None:
        result.complete()
    return row


def fetch_row(result: duckdb.DuckDBPyConnection) -> tuple[Any, ...]:
    """Fetch exactly one row (test helper that also narrows the type).

    Args:
        result: The connection returned by ``execute()``.

    Returns:
        The first row of the result.
    """
    row = fetch_one(result)
    assert row is not None, "query returned no rows"
    return row


def query_pandas(
    con: duckdb.DuckDBPyConnection,
    sql: str,
    params: list[Any] | dict[str, Any] | None = None,
) -> "pd.DataFrame":
    """Run a query and return a pandas DataFrame via Arrow.

    ``con.execute(sql).df()`` segfaults intermittently (about 2 runs in 3)
    when converting multi-million-row results with VARCHAR columns under
    pandas 3.0, on both DuckDB 1.5.x and 2.0.1. Going through Arrow, so
    that pyarrow builds the DataFrame, was clean in every trial.

    Args:
        con: Open DuckDB connection.
        sql: Query to run.
        params: Optional positional or named parameters.

    Returns:
        The full result as a DataFrame.
    """
    relation = con.sql(sql, params=params) if params else con.sql(sql)
    arrow = relation.arrow()
    # 2.0 returns a RecordBatchReader, 1.x a Table.
    table = arrow.read_all() if hasattr(arrow, "read_all") else arrow
    return table.to_pandas()
