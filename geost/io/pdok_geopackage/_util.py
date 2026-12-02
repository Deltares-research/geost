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
