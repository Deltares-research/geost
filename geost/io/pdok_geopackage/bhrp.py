import warnings
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import geopandas as gpd
import pandas as pd

from geost.base import Collection
from geost.io.pdok_geopackage import _queries, _util

if TYPE_CHECKING:
    from pyproj import CRS

BHRP = "bhrp"
GEOMETRY_LAYER = "borehole_research"
# Columns that must be numeric in the results of read_header and read_layers
HEADER_NUMERIC_COLS = [
    "surface",
    "root_penetrable_depth",
    "ghg",
    "glg",
]
LAYER_NUMERIC_COLS = [
    "surface",
    "upper_boundary",
    "lower_boundary",
    "volume_percentage",
    "saturated_permeability",
    "gravel_perc",
    "shell_matter_perc",
    "organic_matter_perc",
    "fine_fraction_perc",
    "lutum_perc",
    "silt_perc",
    "sand_perc",
    "incomplete_organic_matter_perc",
    "incomplete_lutum_perc",
    "incomplete_silt_perc",
    "incomplete_sand_perc",
]

# Interval data group name -> named query in bhrp.sql
INTERVAL_QUERIES = {
    "investigated": "get_investigated_intervals",
    "dry_bulk_density": "get_dry_bulk_density",
    "organic_matter_content": "get_organic_matter_content",
    "organic_carbon_content": "get_organic_carbon_content",
    "ph": "get_ph",
}


def _bbox_sql_filter(file, bbox, bbox_crs, sql_filter):
    return _util.bbox_sql_filter(
        file, bbox, bbox_crs, sql_filter, GEOMETRY_LAYER, alias="br"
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
    Read the borehole header from a BHR-P geopackage. The geometry is the standardized
    location of each borehole, in the CRS of the geopackage. The columns "x" and "y"
    (from the geometry) are added to the result. BHR-P has no final depth, so no "end"
    column is available.

    Besides the borehole properties, the header contains the site characteristics and
    the soil classification.

    Parameters
    ----------
    file : str | Path
        Path to the BHR-P geopackage.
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
        SQL condition appended to the query, e.g. ``"br.bro_id IN ('BHR1', 'BHR2')"``.
        Table aliases are defined in ``bhrp.sql`` (``br`` = borehole_research). The
        string is not escaped; only use trusted input. The default is None.
    **kwargs
        Keyword arguments passed to :func:`geopandas.read_file`.

    Returns
    -------
    gpd.GeoDataFrame | pd.DataFrame
        One row per borehole. If no boreholes are found, the empty result is returned.

    Examples
    --------
    >>> header = read_header("bhrp.gpkg", bbox=(100000, 450000, 110000, 460000))

    """
    sql_filter, no_boreholes = _bbox_sql_filter(file, bbox, bbox_crs, sql_filter)
    if no_boreholes:
        return pd.DataFrame()

    header = _queries.run_query(
        file,
        BHRP,
        "get_header",
        sql_filter=sql_filter,
        **kwargs,
    )
    if header.empty:
        return header

    header = _util.cast_numeric(header, HEADER_NUMERIC_COLS)
    header["x"] = header.geometry.x
    header["y"] = header.geometry.y

    return _util.finalize_result(header, read_geometry, drop_all_missing)


def read_layers(
    file: str | Path,
    bbox: tuple | None = None,
    bbox_crs: str | int | None = None,
    read_geometry: bool = True,
    drop_all_missing: bool = True,
    sql_filter: str | None = None,
    **kwargs,
) -> gpd.GeoDataFrame | pd.DataFrame:
    """
    Read the soil layers from a BHR-P geopackage with their soil type and fraction
    distribution. A soil layer can consist of several layer components (horizons, e.g.
    "A" and "Cw") with the same boundaries. These are returned as separate rows; use
    :func:`read_bhrp_geopackage` to obtain one collapsed row per layer.

    The columns "gravel_perc", "shell_matter_perc", "organic_matter_perc" and
    "fine_fraction_perc" are the mass percentages of the complete fraction distribution
    and "lutum_perc", "silt_perc" and "sand_perc" are the percentages of the fine
    fraction. Components without a complete distribution can have an incomplete fraction
    specification, which is stored in the columns with the prefix "incomplete_".

    Parameters
    ----------
    file : str | Path
        Path to the BHR-P geopackage.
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
        SQL condition appended to the query, e.g. ``"br.bro_id = 'BHR1'"``. The string
        is not escaped; only use trusted input. The default is None.
    **kwargs
        Keyword arguments passed to :func:`geopandas.read_file`.

    Returns
    -------
    gpd.GeoDataFrame | pd.DataFrame
        One row per layer component, sorted by "bro_id" and "lower_boundary". If no
        layers are found, the empty result is returned.

    Examples
    --------
    >>> layers = read_layers("bhrp.gpkg", sql_filter="br.bro_id = 'BHR1'")

    """
    sql_filter, no_boreholes = _bbox_sql_filter(file, bbox, bbox_crs, sql_filter)
    if no_boreholes:
        return pd.DataFrame()

    layers = _queries.run_query(
        file,
        BHRP,
        "get_layers",
        sql_filter=sql_filter,
        **kwargs,
    )
    if layers.empty:
        return layers

    layers = _util.cast_numeric(layers, LAYER_NUMERIC_COLS)
    layers = layers.sort_values(["bro_id", "lower_boundary"], ignore_index=True)

    return _util.finalize_result(layers, read_geometry, drop_all_missing)


def read_interval_data(
    file: str | Path,
    bbox: tuple | None = None,
    bbox_crs: str | int | None = None,
    read_geometry: bool = True,
    drop_all_missing: bool = True,
    sql_filter: str | None = None,
    **kwargs,
) -> dict[str, gpd.GeoDataFrame | pd.DataFrame]:
    """
    Read the sample analysis data of a BHR-P geopackage. Each determination type is read
    with its own query, because the types have a different cardinality and cannot be
    joined into one table without duplicating rows. All results have the columns
    "bro_id", "upper_boundary" and "lower_boundary" (of the investigated interval).

    Parameters
    ----------
    file : str | Path
        Path to the BHR-P geopackage.
    bbox : tuple, optional
        Bounding box (minx, miny, maxx, maxy) to filter by. The default is None.
    bbox_crs : str | int | CRS, optional
        CRS of the bbox. If None, the bbox is assumed to be in the CRS of the
        geopackage. The default is None.
    read_geometry : bool, optional
        If True, include the geometry column in the results. The default is True.
    drop_all_missing : bool, optional
        If True, drop columns that only contain missing values. The default is True.
    sql_filter : str, optional
        SQL condition appended to every query, e.g. ``"br.bro_id = 'BHR1'"``. The string
        is not escaped; only use trusted input. The default is None.
    **kwargs
        Keyword arguments passed to :func:`geopandas.read_file`.

    Returns
    -------
    dict[str, gpd.GeoDataFrame | pd.DataFrame]
        Dictionary with the keys "investigated" (the investigated intervals),
        "dry_bulk_density", "organic_matter_content", "organic_carbon_content" and "ph".
        Groups without records are empty DataFrames.

    Examples
    --------
    >>> intervals = read_interval_data("bhrp.gpkg", read_geometry=False)
    >>> intervals["dry_bulk_density"]

    """
    sql_filter, no_boreholes = _bbox_sql_filter(file, bbox, bbox_crs, sql_filter)

    result = {}
    for key, query in INTERVAL_QUERIES.items():
        if no_boreholes:
            result[key] = pd.DataFrame()
            continue
        data = _queries.run_query(file, BHRP, query, sql_filter=sql_filter, **kwargs)
        if not data.empty:
            data = _util.finalize_result(data, read_geometry, drop_all_missing)
        result[key] = data
    return result


def read_particle_distributions(
    file: str | Path,
    kind: Literal["standard", "detailed"] = "standard",
    bbox: tuple | None = None,
    bbox_crs: str | int | None = None,
    read_geometry: bool = True,
    drop_all_missing: bool = True,
    sql_filter: str | None = None,
    **kwargs,
) -> gpd.GeoDataFrame | pd.DataFrame:
    """
    Read the particle size distributions from a BHR-P geopackage.

    Parameters
    ----------
    file : str | Path
        Path to the BHR-P geopackage.
    kind : {"standard", "detailed"}, optional
        Which distribution to read: "standard" (from "standard_distribution_fraction_*")
        or "detailed" (from "detailed_distribution_fraction_*"). The default is
        "standard".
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
        SQL condition appended to the query, e.g. ``"br.bro_id = 'BHR1'"``. The string
        is not escaped; only use trusted input. The default is None.
    **kwargs
        Keyword arguments passed to :func:`geopandas.read_file`.

    Returns
    -------
    gpd.GeoDataFrame | pd.DataFrame
        One row per analysed interval with columns "bro_id", "upper_boundary",
        "lower_boundary", "determination_method", the basic fractions (smaller than
        50 um, 50 to 63 um and 63 to 2000 um) and one column per fraction class.

    Raises
    ------
    ValueError
        If `kind` is not "standard" or "detailed".

    Examples
    --------
    >>> fractions = read_particle_distributions("bhrp.gpkg", kind="detailed")

    """
    if kind not in ("standard", "detailed"):
        raise ValueError(f"kind must be 'standard' or 'detailed', got '{kind}'.")

    sql_filter, no_boreholes = _bbox_sql_filter(file, bbox, bbox_crs, sql_filter)
    if no_boreholes:
        return pd.DataFrame()

    result = _queries.run_query(
        file,
        BHRP,
        f"get_particle_distributions_{kind}",
        sql_filter=sql_filter,
        **kwargs,
    )
    if result.empty:
        return result

    return _util.finalize_result(result, read_geometry, drop_all_missing)


def _collapse_horizons(layers: gpd.GeoDataFrame | pd.DataFrame):
    """
    Combine layer components (horizons) with identical boundaries into one layer. Numeric
    values are averaged and other values are taken from the first component, except for
    "horizon_code" and "volume_percentage", which keep all component values as a tuple.
    If the components have different soil names, "standard_soil_name" and
    "pedological_soil_name" keep all names as a string of a tuple. The result is sorted
    by "bro_id" and "upper_boundary". A warning is raised if layers are collapsed.

    """
    keys = ["bro_id", "upper_boundary", "lower_boundary"]

    duplicated = layers.duplicated(keys, keep=False)
    if not duplicated.any():
        return layers

    warnings.warn(
        "Cores were found with identical boundaries for multiple horizons and were collapsed "
        "into one layer; use geost.io.pdok_geopackage.bhrp.read_layers to obtain the raw data, "
        "with the separate horizons.",
        UserWarning,
        stacklevel=2,
    )
    mixed = layers[duplicated]
    not_mixed = layers[~duplicated].set_index(keys)

    data_cols = mixed.columns[~mixed.columns.isin(keys)]
    agg_funcs = {
        col: "mean" if pd.api.types.is_numeric_dtype(mixed[col]) else "first"
        for col in data_cols
    }
    # set aggregation for special columns, values must be kept unique
    for col in ("horizon_code", "volume_percentage"):
        if col in agg_funcs:
            agg_funcs[col] = tuple

    mixed_grouped = mixed.groupby(keys, sort=False)

    collapsed = mixed_grouped.agg(agg_funcs)

    # Find layers with mixed lithology and collapse them if needed
    soil_cols = [
        col
        for col in ("standard_soil_name", "pedological_soil_name")
        if col in data_cols
    ]
    if soil_cols:
        n_unique = mixed_grouped[soil_cols].transform("nunique").max(axis=1)
        mixed_lith = mixed[n_unique > 1]
        if not mixed_lith.empty:
            mixed_lith = (
                mixed_lith.groupby(keys)
                .agg({col: tuple for col in soil_cols})
                .astype(str)
            )
            collapsed.loc[mixed_lith.index, soil_cols] = mixed_lith

    result = pd.concat([not_mixed, collapsed]).sort_index().reset_index()

    return result[layers.columns]  # Restore original column order


def read_bhrp_geopackage(
    file: str | Path,
    bro_ids: str | list | None = None,
    bbox: tuple | None = None,
    bbox_crs: str | int | CRS | None = None,
    **kwargs,
) -> Collection:
    """
    Read a BHR-P geopackage into a :class:`~geost.base.Collection` with the layers as
    data and the borehole header as header. All boreholes must share one vertical datum.
    Boreholes without a surface level are dropped from both tables. Layer components
    (horizons) with identical boundaries are collapsed into one layer and a warning is
    raised; use :func:`read_layers` for the uncollapsed components.

    Parameters
    ----------
    file : str | Path
        Path to the BHR-P geopackage.
    bro_ids : str | list, optional
        Borehole ID or IDs to read. If None, all boreholes are read. The default is None.
    bbox : tuple, optional
        Bounding box (minx, miny, maxx, maxy) to filter by. The default is None.
    bbox_crs : str | int | CRS, optional
        CRS of the bbox. If None, the bbox is assumed to be in the CRS of the
        geopackage. The default is None.
    **kwargs
        Keyword arguments passed to :func:`read_header` and :func:`read_layers`, e.g.
        `drop_all_missing`.

    Returns
    -------
    :class:`~geost.base.Collection`
        Collection with the layers as data and the header as header.

    Examples
    --------
    >>> collection = read_bhrp_geopackage("bhrp.gpkg")
    >>> collection = read_bhrp_geopackage("bhrp.gpkg", bro_ids=["BHR1", "BHR2"])

    """
    if bro_ids is not None:
        if isinstance(bro_ids, str):
            sql_filter = f"br.bro_id = '{bro_ids}'"
        elif len(bro_ids) == 1:
            sql_filter = f"br.bro_id = '{str(bro_ids[0])}'"
        else:
            sql_filter = f"br.bro_id IN {tuple([str(b) for b in bro_ids])}"
    else:
        sql_filter = None

    sql_filter, no_boreholes = _bbox_sql_filter(file, bbox, bbox_crs, sql_filter)
    if no_boreholes:
        raise ValueError("No boreholes found for the given filters.")

    header = read_header(file, sql_filter=sql_filter, **kwargs)
    data = read_layers(file, sql_filter=sql_filter, read_geometry=False, **kwargs)

    if header.empty or data.empty:
        raise ValueError("No boreholes found for the given filters.")

    data = _collapse_horizons(data)

    # Drop the missing surface rows to avoid validation errors and warnings
    return Collection(
        data.dropna(subset="surface").reset_index(drop=True),
        header=header.dropna(subset="surface").reset_index(drop=True),
    )
