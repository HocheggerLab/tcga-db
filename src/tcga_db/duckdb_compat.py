"""Helpers for DuckDB 2.0 result semantics.

DuckDB 2.0 streams the result of ``execute()``: until a result has been
read to its end (or ``complete()``/``abort()`` is called), the
connection refuses any other work. ``fetchone()`` alone never reaches
the end, so every single-row read goes through :func:`fetch_one`.
"""

from typing import Any

import duckdb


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
