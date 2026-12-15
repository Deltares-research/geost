import re
from functools import cache
from importlib.resources import files
from pathlib import Path

import geopandas as gpd
import pandas as pd
from pyogrio.errors import DataLayerError

_NAME_MARKER = re.compile(r"^--\s*name:\s*(\w+)\s*$", re.MULTILINE)


def parse_queries(text: str) -> dict[str, str]:
    """
    Parse SQL text with ``-- name: <query_name>`` markers into a dict of named queries.

    Parameters
    ----------
    text : str
        SQL text containing one or more ``-- name: <query_name>`` markers.

    Returns
    -------
    dict[str, str]
        Mapping from query name to the SQL of that query.

    Raises
    ------
    ValueError
        If no markers are found or if a query name occurs more than once.

    """
    matches = list(_NAME_MARKER.finditer(text))
    if not matches:
        raise ValueError("No '-- name: <query_name>' markers found in SQL text.")

    queries = {}
    for i, match in enumerate(matches):
        name = match.group(1)
        if name in queries:
            raise ValueError(f"Duplicate query name '{name}'.")
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        queries[name] = text[match.end() : end].strip()
    return queries


@cache
def load_queries(name: str) -> dict[str, str]:
    """
    Load the named queries from the packaged ``<name>.sql`` file (e.g. "bhrg") that lives
    next to this module.

    Parameters
    ----------
    name : str
        Name of the SQL file without extension (e.g. "bhrg").

    Returns
    -------
    dict[str, str]
        Mapping from query name to the SQL of that query.

    """
    resource = files("geost.io.pdok_geopackage.sql") / f"{name}.sql"
    return parse_queries(resource.read_text(encoding="utf-8"))


def get_query(file_name: str, query_name: str, sql_filter: str | None = None) -> str:
    """
    Get a named query from the packaged ``<file_name>.sql`` file, optionally extended
    with a filter.

    Parameters
    ----------
    file_name : str
        Name of the SQL file without extension (e.g. "bhrg").
    query_name : str
        Name of the query in the SQL file.
    sql_filter : str, optional
        SQL condition appended to the query, with or without the leading "WHERE". The
        default is None.

    Returns
    -------
    str
        The SQL query.

    Raises
    ------
    KeyError
        If `query_name` is not found in the SQL file.

    """
    queries = load_queries(file_name)
    try:
        sql = queries[query_name]
    except KeyError:
        raise KeyError(
            f"Query '{query_name}' not found in '{file_name}.sql'. "
            f"Available queries: {sorted(queries)}"
        ) from None

    if sql_filter:
        sql_filter = sql_filter.strip()
        if not sql_filter.upper().startswith("WHERE"):
            sql_filter = f"WHERE {sql_filter}"
        sql = f"{sql}\n{sql_filter}"

    return sql


def run_query(
    gpkg: str | Path,
    file_name: str,
    query_name: str,
    sql_filter: str | None = None,
    **gpd_kwargs,
) -> gpd.GeoDataFrame | pd.DataFrame:
    """
    Run a named query from ``<file_name>.sql`` on a geopackage and return a DataFrame.

    Parameters
    ----------
    gpkg : str | Path
        Path to the geopackage.
    file_name : str
        Name of the SQL file without extension (e.g. "bhrg").
    query_name : str
        Name of the query in the SQL file.
    sql_filter : str, optional
        Literal SQL condition appended to the query, with or without the leading
        "WHERE" (e.g. ``"br.bro_id IN ('BHR1', 'BHR2')"``). It is not escaped, so only
        use trusted input. The default is None.
    **gpd_kwargs
        Keyword arguments passed to :func:`geopandas.read_file`.

    Returns
    -------
    gpd.GeoDataFrame | pd.DataFrame
        Result of the query. An empty DataFrame if the query returns no rows.

    """
    gpd_kwargs.setdefault("use_arrow", True)
    sql = get_query(file_name, query_name, sql_filter=sql_filter)
    try:
        return gpd.read_file(gpkg, sql=sql, **gpd_kwargs)
    except DataLayerError as e:
        if str(e.__context__) == "NULL pointer error":
            return pd.DataFrame()  # GDAL returns no layer for empty results
        raise
