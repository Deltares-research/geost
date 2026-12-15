from pathlib import Path

import geopandas as gpd
import pandas as pd
import pyogrio
from pyproj import CRS, Transformer


def finalize_result(
    result: gpd.GeoDataFrame | pd.DataFrame,
    read_geometry: bool = True,
    drop_all_missing: bool = False,
) -> gpd.GeoDataFrame | pd.DataFrame:
    """
    Optionally drop all-missing columns and the geometry column from a query result.

    Parameters
    ----------
    result : gpd.GeoDataFrame | pd.DataFrame
        Query result.
    read_geometry : bool, optional
        If False, drop the geometry column. The default is True.
    drop_all_missing : bool, optional
        If True, drop columns that only contain missing values. The default is False.

    Returns
    -------
    gpd.GeoDataFrame | pd.DataFrame
        The processed result.

    """
    if drop_all_missing:
        result = result.dropna(axis="columns", how="all")
    if not read_geometry:
        result = result.drop(columns="geometry", errors="ignore")
    return result


def cast_numeric(
    result: gpd.GeoDataFrame | pd.DataFrame, columns: list[str]
) -> gpd.GeoDataFrame | pd.DataFrame:
    """
    Cast columns of a query result to numeric. Columns computed in SQL (e.g. with
    COALESCE) get their type from the first row when read, so they can end up as strings
    if that row is NULL.

    Parameters
    ----------
    result : gpd.GeoDataFrame | pd.DataFrame
        Query result.
    columns : list[str]
        Columns to cast. Columns that are not in the result are ignored.

    Returns
    -------
    gpd.GeoDataFrame | pd.DataFrame
        The result with the columns cast to numeric (unparsable values become NaN).

    """
    present = [col for col in columns if col in result.columns]
    result[present] = result[present].apply(pd.to_numeric, errors="coerce")
    return result


def suffix_bro_id(
    result: gpd.GeoDataFrame | pd.DataFrame,
) -> gpd.GeoDataFrame | pd.DataFrame:
    """
    Make the "bro_id" unique per descriptive log. A borehole can have several
    descriptive logs, each with its own layers. For boreholes with more than one log the
    "description_location" and "log_pk" are appended to the "bro_id" (e.g.
    "BHR1_veld_5"). Boreholes with one log keep their "bro_id". The columns "log_pk" and
    "description_location" are dropped afterwards.

    The result must contain all logs of a borehole, otherwise a borehole with several
    logs is not recognized as such (filter on borehole columns only).

    Parameters
    ----------
    result : gpd.GeoDataFrame | pd.DataFrame
        Result with the columns "bro_id", "log_pk" and "description_location".

    Returns
    -------
    gpd.GeoDataFrame | pd.DataFrame
        The result with suffixed "bro_id" values and without the log columns.

    """
    n_bro_ids = result.groupby("bro_id")["log_pk"].transform("nunique")
    bro_id_with_suffix = (
        result["bro_id"]
        + "_"
        + result["description_location"].fillna("onbekend")
        + "_"
        + result["log_pk"].astype(str)
    )
    result.loc[n_bro_ids > 1, "bro_id"] = bro_id_with_suffix[n_bro_ids > 1]
    return result.drop(columns=["log_pk", "description_location"])


def combine_sql_filters(*filters: str | None) -> str | None:
    """
    Combine SQL conditions with AND. Empty filters are skipped and a leading "WHERE" is
    removed.

    Parameters
    ----------
    *filters : str | None
        SQL conditions to combine.

    Returns
    -------
    str | None
        The combined condition, or None if there are no conditions.

    """
    conditions = []
    for sql_filter in filters:
        if not sql_filter or not sql_filter.strip():
            continue
        sql_filter = sql_filter.strip()
        if sql_filter.upper().startswith("WHERE"):
            sql_filter = sql_filter[5:].strip()
        conditions.append(f"({sql_filter})")
    return " AND ".join(conditions) if conditions else None


def search_bro_ids(file, bbox, bbox_crs, geometry_layer) -> pd.Series:
    """
    Find the bro_ids of the objects within a bounding box, using the spatial index.

    Parameters
    ----------
    file : str | Path
        Path to the geopackage.
    bbox : tuple
        Bounding box (minx, miny, maxx, maxy).
    bbox_crs : str | int | CRS | None
        CRS of the bbox. If None, the bbox is assumed to be in the CRS of the geopackage.
    geometry_layer : str
        Name of the layer with the geometries to search in.

    Returns
    -------
    pd.Series
        The bro_ids of the objects within the bbox.

    """
    bbox = convert_bbox(bbox, bbox_crs, file, geometry_layer)
    objects = gpd.read_file(file, layer=geometry_layer, bbox=bbox, columns=["bro_id"])
    return objects["bro_id"]


def bbox_sql_filter(
    file, bbox, bbox_crs, sql_filter: str | None, geometry_layer, alias
) -> tuple[str | None, bool]:
    """
    Combine the bbox (resolved to bro_ids first, which is much faster than letting GDAL
    filter the joined query result) with an existing SQL filter. ``alias`` is the table
    alias of the "bro_id" column in the queries.

    Parameters
    ----------
    file : str | Path
        Path to the geopackage.
    bbox : tuple | None
        Bounding box (minx, miny, maxx, maxy). If None, `sql_filter` is returned as is.
    bbox_crs : str | int | CRS | None
        CRS of the bbox. If None, the bbox is assumed to be in the CRS of the geopackage.
    sql_filter : str | None
        Existing SQL filter to combine the bbox filter with.
    geometry_layer : str
        Name of the layer with the geometries to search in.
    alias : str
        Table alias of the "bro_id" column in the queries.

    Returns
    -------
    tuple[str | None, bool]
        The combined SQL filter and whether the bbox contains no objects at all, in which
        case no query has to be run.

    """
    if bbox is None:
        return sql_filter, False

    bro_ids = search_bro_ids(file, bbox, bbox_crs, geometry_layer)
    if bro_ids.empty:
        return sql_filter, True

    if len(bro_ids) == 1:
        bbox_filter = f"{alias}.bro_id = '{bro_ids[0]}'"
    else:
        bbox_filter = f"{alias}.bro_id IN {tuple(bro_ids)}"

    return combine_sql_filters(bbox_filter, sql_filter), False


def build_parameter_filter(
    parameters: str | list[str],
    valid_parameters: set[str] | frozenset[str],
    match: str = "all",
    survey_key: str = "cps.cone_penetrometer_survey_pk",
) -> str:
    """
    Build an SQL condition selecting surveys for which the given parameters are marked
    as measured ("ja") in the "parameters" table.

    Parameters
    ----------
    parameters : str | list[str]
        Parameter name(s), i.e. column names of the "parameters" table.
    valid_parameters : set[str]
        Allowed parameter names. Names are interpolated in SQL, so they are validated.
    match : str, optional
        "all" if every parameter must be measured, "any" if at least one. The default
        is "all".
    survey_key : str, optional
        Column of the query referring to the primary key of the cone penetrometer
        survey. The default is "cps.cone_penetrometer_survey_pk".

    Returns
    -------
    str
        SQL condition.

    Raises
    ------
    ValueError
        If no parameters are given, if any parameter is not in `valid_parameters`, or if
        `match` is not "all" or "any".

    """
    if isinstance(parameters, str):
        parameters = [parameters]
    parameters = list(parameters)
    if not parameters:
        raise ValueError("'with_parameters' must contain at least one parameter.")
    invalid = sorted(set(parameters) - set(valid_parameters))
    if invalid:
        raise ValueError(
            f"Invalid parameter(s) {invalid}. Valid parameters: "
            f"{sorted(valid_parameters)}"
        )
    if match not in ("all", "any"):
        raise ValueError(f"'parameter_match' must be 'all' or 'any', got '{match}'.")

    operator = " AND " if match == "all" else " OR "
    conditions = operator.join(f"p.{name} = 'ja'" for name in dict.fromkeys(parameters))
    return (
        "EXISTS (SELECT 1 FROM parameters p "
        f"WHERE p.cone_penetrometer_survey_fk = {survey_key} AND ({conditions}))"
    )


def get_crs(gpkg: str | Path, layer: str = None) -> str:
    """
    Get the CRS of a geometry layer in a geopackage.

    Parameters
    ----------
    gpkg : str | Path
        Path to the geopackage.
    layer : str, optional
        Geometry layer name. The default is None, this raises a warning if the geopackage
        has multiple layers.

    Returns
    -------
    str
        CRS of the layer.

    """
    info = pyogrio.read_info(gpkg, layer=layer)
    return info["crs"]


def convert_bbox(
    bbox: tuple, bbox_crs: str | int | CRS, gpkg: str | Path, geometry_layer: str = None
) -> tuple:
    """
    Transform a bounding box to the CRS of a geometry layer in a geopackage.

    Parameters
    ----------
    bbox : tuple
        Bounding box as (minx, miny, maxx, maxy) in the CRS ``bbox_crs``.
    bbox_crs : str | int | CRS
        CRS of the bounding box.
    gpkg : str | Path
        Path to the geopackage.
    geometry_layer : str, optional
        Geometry layer name whose CRS is the target. The default is None.

    Returns
    -------
    tuple
        Bounding box (minx, miny, maxx, maxy) in the CRS of the layer. Edges are
        densified before transforming, so the result encloses the transformed box.

    """
    if bbox_crs is None:
        return bbox

    crs = get_crs(gpkg, geometry_layer)
    if crs is None:
        return bbox

    crs = CRS.from_user_input(crs)
    bbox_crs = CRS.from_user_input(bbox_crs)
    if crs == bbox_crs:
        return bbox

    # Densify edges so curved edges in the target CRS are not cut off; the result may
    # be slightly larger than the original area.
    transformer = Transformer.from_crs(bbox_crs, crs, always_xy=True)
    return transformer.transform_bounds(*bbox, densify_pts=21)
