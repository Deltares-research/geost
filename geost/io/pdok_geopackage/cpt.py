import sqlite3
from contextlib import closing
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import geopandas as gpd
import pandas as pd

from geost.base import Collection
from geost.io.pdok_geopackage import _queries, _util

if TYPE_CHECKING:
    from pyproj import CRS

CPT = "cpt"
GEOMETRY_LAYER = "geotechnical_cpt_survey"
PARAMETERS_TABLE = "parameters"
# Columns of the "parameters" table that are not selectable measured parameters
NON_PARAMETER_COLUMNS = {
    "parameters_pk",
    "cone_penetrometer_survey_fk",
    "penetration_length",
    "depth",
}
# Columns that must be numeric in the results of read_header and read_data
NUMERIC_COLS = [
    "surface",
    "final_depth",
    "predrilled_depth",
    "depth",
    "elapsed_time",
    "cone_resistance",
    "corrected_cone_resistance",
    "net_cone_resistance",
    "magnetic_field_strength_x",
    "magnetic_field_strength_y",
    "magnetic_field_strength_z",
    "magnetic_field_strength_total",
    "electrical_conductivity",
    "inclination_ew",
    "inclination_ns",
    "inclination_x",
    "inclination_y",
    "inclination_resultant",
    "magnetic_inclination",
    "magnetic_declination",
    "local_friction",
    "pore_ratio",
    "temperature",
    "pore_pressure_u1",
    "pore_pressure_u2",
    "pore_pressure_u3",
    "friction_ratio",
]


def _bbox_sql_filter(file, bbox, bbox_crs, sql_filter):
    return _util.bbox_sql_filter(
        file, bbox, bbox_crs, sql_filter, GEOMETRY_LAYER, alias="gcs"
    )


def read_header(
    file: str | Path,
    bbox: tuple | None = None,
    bbox_crs: str | int | None = None,
    read_geometry: bool = True,
    drop_all_missing: bool = True,
    sql_filter: str | None = None,
    **kwargs,
) -> gpd.GeoDataFrame | pd.DataFrame:
    """
    Read the CPT header from a CPT geopackage. The geometry is the standardized location
    of each CPT, in the CRS of the geopackage. The columns "x" and "y" (from the
    geometry) and "end" (the surface level minus "final_depth") are added to the result.

    Parameters
    ----------
    file : str | Path
        Path to the CPT geopackage.
    bbox : tuple, optional
        Bounding box (minx, miny, maxx, maxy) to filter by. The default is None.
    bbox_crs : str | int | CRS, optional
        CRS of the bbox. If None, the bbox is assumed to be in the CRS of the
        geopackage. The default is None.
    read_geometry : bool, optional
        If True, include the geometry column in the result and return a GeoDataFrame.
        Otherwise a DataFrame is returned. The default is True.
    drop_all_missing : bool, optional
        If True, drop columns that only contain missing values. The default is True.
    sql_filter : str, optional
        SQL condition appended to the query, e.g. ``"gcs.bro_id IN ('CPT1', 'CPT2')"``.
        Table aliases are defined in ``cpt.sql`` (``gcs`` = geotechnical_cpt_survey).
        The string is not escaped; only use trusted input. The default is None.
    **kwargs
        Keyword arguments passed to :func:`geopandas.read_file`.

    Returns
    -------
    gpd.GeoDataFrame | pd.DataFrame
        One row per CPT. If no CPTs are found, the empty result is returned.

    Examples
    --------
    >>> header = read_header("cpt.gpkg", bbox=(100000, 450000, 110000, 460000))

    """
    sql_filter, no_cpts = _bbox_sql_filter(file, bbox, bbox_crs, sql_filter)
    if no_cpts:
        return pd.DataFrame()

    header = _queries.run_query(
        file, CPT, "get_header", sql_filter=sql_filter, **kwargs
    )
    if header.empty:
        return header

    header = _util.cast_numeric(header, NUMERIC_COLS)
    header["x"] = header.geometry.x
    header["y"] = header.geometry.y
    header["end"] = header["surface"] - header["final_depth"]

    return _util.finalize_result(header, read_geometry, drop_all_missing)


def read_data(
    file: str | Path,
    bbox: tuple | None = None,
    bbox_crs: str | int | None = None,
    read_geometry: bool = True,
    drop_all_missing: bool = True,
    sql_filter: str | None = None,
    **kwargs,
) -> gpd.GeoDataFrame | pd.DataFrame:
    """
    Read the cone penetration test results (the measurements) from a CPT geopackage.

    Parameters
    ----------
    file : str | Path
        Path to the CPT geopackage.
    bbox : tuple, optional
        Bounding box (minx, miny, maxx, maxy) to filter by. The default is None.
    bbox_crs : str | int | CRS, optional
        CRS of the bbox. If None, the bbox is assumed to be in the CRS of the
        geopackage. The default is None.
    read_geometry : bool, optional
        If True, include the geometry column in the result. The default is True.
    drop_all_missing : bool, optional
        If True, drop columns that only contain missing values. The default is True.
    sql_filter : str, optional
        SQL condition appended to the query, e.g. ``"gcs.bro_id = 'CPT1'"``. The string
        is not escaped; only use trusted input. The default is None.
    **kwargs
        Keyword arguments passed to :func:`geopandas.read_file`.

    Returns
    -------
    gpd.GeoDataFrame | pd.DataFrame
        One row per measurement sorted by "bro_id" and "depth". The "depth" column is
        the penetration length, or the depth if the penetration length is missing. If no
        measurements are found, the empty result is returned.

    Examples
    --------
    >>> data = read_data("cpt.gpkg", sql_filter="gcs.bro_id = 'CPT1'", read_geometry=False)

    """
    sql_filter, no_cpts = _bbox_sql_filter(file, bbox, bbox_crs, sql_filter)
    if no_cpts:
        return pd.DataFrame()

    data = _queries.run_query(file, CPT, "get_data", sql_filter=sql_filter, **kwargs)
    if data.empty:
        return data

    data = _util.cast_numeric(data, NUMERIC_COLS)
    data = data.sort_values(["bro_id", "depth"], ignore_index=True)
    return _util.finalize_result(data, read_geometry, drop_all_missing)


def read_zero_load_measurements(
    file: str | Path,
    bbox: tuple | None = None,
    bbox_crs: str | int | None = None,
    read_geometry: bool = True,
    drop_all_missing: bool = True,
    sql_filter: str | None = None,
    **kwargs,
) -> gpd.GeoDataFrame | pd.DataFrame:
    """
    Read the zero load measurements (sensor values before and after the CPT) from a CPT
    geopackage.

    Parameters
    ----------
    file : str | Path
        Path to the CPT geopackage.
    bbox : tuple, optional
        Bounding box (minx, miny, maxx, maxy) to filter by. The default is None.
    bbox_crs : str | int | CRS, optional
        CRS of the bbox. If None, the bbox is assumed to be in the CRS of the
        geopackage. The default is None.
    read_geometry : bool, optional
        If True, include the geometry column in the result. The default is True.
    drop_all_missing : bool, optional
        If True, drop columns that only contain missing values. The default is True.
    sql_filter : str, optional
        SQL condition appended to the query, e.g. ``"gcs.bro_id = 'CPT1'"``. The string
        is not escaped; only use trusted input. The default is None.
    **kwargs
        Keyword arguments passed to :func:`geopandas.read_file`.

    Returns
    -------
    gpd.GeoDataFrame | pd.DataFrame
        One row per zero load measurement with "bro_id" and a "<sensor>_before" and
        "<sensor>_after" column per sensor.

    Examples
    --------
    >>> zero_load = read_zero_load_measurements("cpt.gpkg", read_geometry=False)

    """
    sql_filter, no_cpts = _bbox_sql_filter(file, bbox, bbox_crs, sql_filter)
    if no_cpts:
        return pd.DataFrame()

    result = _queries.run_query(
        file,
        CPT,
        "get_zero_load_measurements",
        sql_filter=sql_filter,
        **kwargs,
    )
    if result.empty:
        return result
    return _util.finalize_result(result, read_geometry, drop_all_missing)


def read_dissipation_test_result(
    file: str | Path,
    bbox: tuple | None = None,
    bbox_crs: str | int | None = None,
    read_geometry: bool = True,
    drop_all_missing: bool = True,
    sql_filter: str | None = None,
    **kwargs,
) -> gpd.GeoDataFrame | pd.DataFrame:
    """
    Read the dissipation test results from a CPT geopackage.

    Parameters
    ----------
    file : str | Path
        Path to the CPT geopackage.
    bbox : tuple, optional
        Bounding box (minx, miny, maxx, maxy) to filter by. The default is None.
    bbox_crs : str | int | CRS, optional
        CRS of the bbox. If None, the bbox is assumed to be in the CRS of the
        geopackage. The default is None.
    read_geometry : bool, optional
        If True, include the geometry column in the result. The default is True.
    drop_all_missing : bool, optional
        If True, drop columns that only contain missing values. The default is True.
    sql_filter : str, optional
        SQL condition appended to the query, e.g. ``"gcs.bro_id = 'CPT1'"``. The string
        is not escaped; only use trusted input. The default is None.
    **kwargs
        Keyword arguments passed to :func:`geopandas.read_file`.

    Returns
    -------
    gpd.GeoDataFrame | pd.DataFrame
        One row per dissipation test measurement, sorted by "bro_id" and "penetration_length"
        (the length at which the test was done).

    Examples
    --------
    >>> dissipation = read_dissipation_test_result("cpt.gpkg", read_geometry=False)

    """
    sql_filter, no_cpts = _bbox_sql_filter(file, bbox, bbox_crs, sql_filter)
    if no_cpts:
        return pd.DataFrame()

    result = _queries.run_query(
        file,
        CPT,
        "get_dissipation_test_results",
        sql_filter=sql_filter,
        **kwargs,
    )
    if result.empty:
        return result

    result = result.sort_values(["bro_id", "penetration_length"], ignore_index=True)
    return _util.finalize_result(result, read_geometry, drop_all_missing)


def list_available_parameters(file: str | Path) -> list[str]:
    """
    List the parameters that can be used as ``with_parameters`` in
    :func:`read_cpt_geopackage`. These are the columns of the "parameters" table of the
    geopackage, excluding keys and the always-read "penetration_length" and "depth".

    Parameters
    ----------
    file : str | Path
        Path to the CPT geopackage.

    Returns
    -------
    list[str]
        Parameter names in table order.

    Examples
    --------
    >>> list_available_parameters("cpt.gpkg")
    ['elapsed_time', 'cone_resistance', ...]

    """
    with closing(sqlite3.connect(file)) as con:
        columns = [
            row[1] for row in con.execute(f"PRAGMA table_info({PARAMETERS_TABLE})")
        ]
    return [c for c in columns if c not in NON_PARAMETER_COLUMNS]


def read_cpt_geopackage(
    file: str | Path,
    bro_ids: str | list | None = None,
    bbox: tuple | None = None,
    bbox_crs: str | int | CRS | None = None,
    with_parameters: str | list[str] | None = None,
    parameter_match: Literal["all", "any"] = "all",
    **kwargs,
) -> Collection:
    """
    Read a CPT geopackage into a :class:`~geost.base.Collection` with the measurements
    as data and the CPT header as header. All CPTs must share one vertical datum. CPTs
    without a surface level are dropped from both tables.

    Parameters
    ----------
    file : str | Path
        Path to the CPT geopackage.
    bro_ids : str | list, optional
        CPT ID or IDs to read. If None, all CPTs are read. The default is None.
    bbox : tuple, optional
        Bounding box (minx, miny, maxx, maxy) to filter by. The default is None.
    bbox_crs : str | int | CRS, optional
        CRS of the bbox. If None, the bbox is assumed to be in the CRS of the
        geopackage. The default is None.
    with_parameters : str | list[str], optional
        Only read CPTs for which these parameters are registered as measured in the
        "parameters" table of the geopackage, e.g. ``["cone_resistance",
        "friction_ratio"]``. All measured columns of the selected CPTs are returned. The
        default is None, which reads all CPTs. See :func:`list_available_parameters` for
        the options.
    parameter_match : {"all", "any"}, optional
        If "all", a CPT must have all ``with_parameters``; if "any", at least one. The
        default is "all".
    **kwargs
        Keyword arguments passed to :func:`read_header` and :func:`read_data`, e.g.
        `drop_all_missing`.

    Returns
    -------
    :class:`~geost.base.Collection`
        Collection with the measurements as data and the header as header.

    Examples
    --------
    >>> collection = read_cpt_geopackage("cpt.gpkg")
    >>> collection = read_cpt_geopackage("cpt.gpkg", bro_ids=["CPT1", "CPT2"])
    >>> collection = read_cpt_geopackage(
    ...     "cpt.gpkg", with_parameters=["cone_resistance", "pore_pressure_u2"]
    ... )

    """
    if bro_ids is not None:
        if isinstance(bro_ids, str):
            sql_filter = f"gcs.bro_id = '{bro_ids}'"
        elif len(bro_ids) == 1:
            sql_filter = f"gcs.bro_id = '{str(bro_ids[0])}'"
        else:
            sql_filter = f"gcs.bro_id IN {tuple([str(b) for b in bro_ids])}"
    else:
        sql_filter = None

    if with_parameters is not None:
        parameter_filter = _util.build_parameter_filter(
            with_parameters, list_available_parameters(file), parameter_match
        )
        sql_filter = _util.combine_sql_filters(sql_filter, parameter_filter)

    sql_filter, no_cpts = _bbox_sql_filter(file, bbox, bbox_crs, sql_filter)
    if no_cpts:
        raise ValueError("No CPTs found for the given filters.")

    header = read_header(file, sql_filter=sql_filter, **kwargs)
    data = read_data(file, sql_filter=sql_filter, read_geometry=False, **kwargs)

    if header.empty or data.empty:
        raise ValueError("No CPTs found for the given filters.")

    # Drop the missing surface rows to avoid validation errors and warnings
    return Collection(
        data.dropna(subset="surface").reset_index(drop=True),
        header=header.dropna(subset="surface").reset_index(drop=True),
    )
