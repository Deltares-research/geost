from pathlib import Path
from typing import TYPE_CHECKING, Literal

import geopandas as gpd
import pandas as pd

from geost.base import Collection
from geost.io.pdok_geopackage import _queries, _util

if TYPE_CHECKING:
    import geopandas as gpd
    from pyproj import CRS

BHRG = "bhrg"
GEOMETRY_LAYER = "borehole_research"
# Columns that must be numeric in the results of read_header and read_layers
NUMERIC_COLS = [
    "surface",
    "final_depth_boring",
    "upper_boundary",
    "lower_boundary",
    "lutum_perc",
    "silt_perc",
    "sand_perc",
    "gravel_perc",
    "shell_matter_perc",
    "shell_perc",
    "organic_matter_perc",
]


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
    Read the borehole header from a BHR-G geopackage. The geometry is the standardized
    location of each borehole, in the CRS of the geopackage. The columns "x" and "y"
    (from the geometry) and "end" (the surface level minus "final_depth_boring") are
    added to the result.

    Parameters
    ----------
    file : str | Path
        Path to the BHR-G geopackage.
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
        SQL condition appended to the query, e.g. ``"bro_id IN ('BHR1', 'BHR2')"``.
        Table aliases are defined in ``bhrg.sql`` (``br`` = borehole_research). The
        string is not escaped; only use trusted input. The default is None.
    **kwargs
        Keyword arguments passed to :func:`geopandas.read_file`.

    Returns
    -------
    gpd.GeoDataFrame | pd.DataFrame
        One row per borehole. If no boreholes are found, the empty result is returned.

    Examples
    --------
    Read all boreholes within a bounding box given in RD New (EPSG:28992):

    >>> header = read_header("bhrg.gpkg", bbox=(100000, 450000, 110000, 460000))

    Read a single borehole without its geometry:

    >>> header = read_header(
    ...     "bhrg.gpkg", sql_filter="bro_id = 'BHR1'", read_geometry=False
    ... )

    """
    sql_filter, no_boreholes = _bbox_sql_filter(file, bbox, bbox_crs, sql_filter)
    if no_boreholes:
        return pd.DataFrame()

    header = _queries.run_query(
        file,
        BHRG,
        "get_header",
        sql_filter=sql_filter,
        **kwargs,
    )
    if header.empty:
        return header

    header = _util.cast_numeric(header, NUMERIC_COLS)
    header["x"] = header.geometry.x
    header["y"] = header.geometry.y
    header["end"] = header["surface"] - header["final_depth_boring"]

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
    Read all layers from a BHR-G geopackage: the described layers with their soil
    properties and the undescribed intervals. For undescribed intervals the reason for
    the missing description is stored in "soil_name_nen5104".

    Soil records that are linked to a layer through layer components or thin strata are
    not included. The estimated "lutum_percentage", "silt_percentage" and
    "sand_percentage" are mass percentages of the fine fraction, and
    "gravel_percentage", "shell_matter_percentage", "shell_percentage" and
    "organic_matter_percentage" are the estimated mass
    percentages of gravel, shell matter, shell and organic matter, and
    "fraction_distribution_complete" flags whether the distribution is complete. They
    are missing for layers without a fraction distribution and, for lutum, silt and sand,
    for shelly soils with only a volume-based distribution.

    Parameters
    ----------
    file : str | Path
        Path to the BHR-G geopackage.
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
        SQL condition appended to both layer queries, so it may only use columns present
        in both, e.g. ``"bro_id = 'BHR1'"``. The string is not escaped; only use
        trusted input. The default is None.
    **kwargs
        Keyword arguments passed to :func:`geopandas.read_file` for the described layers.

    Returns
    -------
    gpd.GeoDataFrame | pd.DataFrame
        One row per layer (or per soil of a layer) sorted by "bro_id" and
        "upper_boundary". Undescribed intervals are only included for boreholes that
        have at least one described layer. If no layers are found, the empty result is
        returned.

    Examples
    --------
    Read the layers of one borehole without geometry:

    >>> layers = read_layers(
    ...     "bhrg.gpkg", sql_filter="bro_id = 'BHR1'", read_geometry=False
    ... )

    """
    sql_filter, no_boreholes = _bbox_sql_filter(file, bbox, bbox_crs, sql_filter)
    if no_boreholes:
        return pd.DataFrame()

    described = _queries.run_query(
        file,
        BHRG,
        "get_described_layers",
        sql_filter=sql_filter,
        **kwargs,
    )
    if described.empty:
        return described

    undescribed = _read_undescribed_layers(file)
    undescribed = undescribed[undescribed["bro_id"].isin(described["bro_id"].unique())]

    layers = _util.cast_numeric(pd.concat([described, undescribed]), NUMERIC_COLS)
    layers = layers.sort_values(["bro_id", "upper_boundary"], ignore_index=True)

    return _util.finalize_result(layers, read_geometry, drop_all_missing)


def _read_undescribed_layers(
    file: str | Path, sql_filter: str | None = None, **kwargs
) -> gpd.GeoDataFrame | pd.DataFrame:
    """
    Read the intervals without a description from a BHR-G geopackage.

    Parameters
    ----------
    file : str | Path
        Path to the BHR-G geopackage.
    sql_filter : str, optional
        SQL condition appended to the query, e.g. ``"br.bro_id = 'BHR1'"``. The string
        is not escaped; only use trusted input. The default is None.
    **kwargs
        Keyword arguments passed to :func:`geopandas.read_file`.

    Returns
    -------
    pd.DataFrame
        One row per undescribed interval with columns "bro_id", "upper_boundary",
        "lower_boundary" and "soil_name_nen5104" (the reason for no description).

    """
    return _queries.run_query(
        file,
        BHRG,
        "get_undescribed_layers",
        sql_filter=sql_filter,
        **kwargs,
    )


def read_groundwater_levels(
    file: str | Path,
    bbox: tuple | None = None,
    bbox_crs: str | int | None = None,
    read_geometry: bool = True,
    sql_filter: str | None = None,
    **kwargs,
) -> gpd.GeoDataFrame | pd.DataFrame:
    """
    Read groundwater levels logged in boreholes from the BHR-G geopackage. Boreholes
    without a groundwater level, "ghg" and "glg" are left out.

    Parameters
    ----------
    file : str | Path
        Path to the BHR-G geopackage.
    bbox : tuple, optional
        Bounding box (minx, miny, maxx, maxy) to filter by. The default is None.
    bbox_crs : str | int | CRS, optional
        CRS of the bbox. If None, the bbox is assumed to be in the CRS of the
        geopackage. The default is None.
    read_geometry : bool, optional
        If True, include the geometry column in the result. The default is True.
    sql_filter : str, optional
        SQL condition appended to the query, e.g. ``"br.bro_id = 'BHR1'"``. The string
        is not escaped; only use trusted input. The default is None.
    **kwargs
        Keyword arguments passed to :func:`geopandas.read_file`.

    Returns
    -------
    gpd.GeoDataFrame | pd.DataFrame
        One row per borehole with columns "bro_id", "groundwater_level" (measured at
        boring), "ghg" and "glg" and "geometry" (if ``read_geometry=True``).

    Examples
    --------
    >>> levels = read_groundwater_levels("bhrg.gpkg", read_geometry=False)

    """
    sql_filter, no_boreholes = _bbox_sql_filter(file, bbox, bbox_crs, sql_filter)
    if no_boreholes:
        return pd.DataFrame()

    result = _queries.run_query(
        file,
        BHRG,
        "get_groundwater_levels",
        sql_filter=sql_filter,
        **kwargs,
    )
    if result.empty:
        return result

    result = result.dropna(
        subset=["groundwater_level", "ghg", "glg"], how="all"
    ).reset_index(drop=True)

    return _util.finalize_result(result, read_geometry)


def read_fraction_distributions(
    file: str | Path,
    kind: Literal["standard", "limited"] = "standard",
    sql_filter: str | None = None,
    bbox: tuple | None = None,
    bbox_crs: str | int | None = None,
    read_geometry: bool = True,
    **kwargs,
) -> gpd.GeoDataFrame | pd.DataFrame:
    """
    Read the particle size distributions of the 63 um to 2 mm fraction from a BHR-G
    geopackage.

    Parameters
    ----------
    file : str | Path
        Path to the BHR-G geopackage.
    kind : {"standard", "limited"}, optional
        Which distribution to read: "standard" (22 sand classes) or "limited" (8 sand classes).
        The default is "standard".
    bbox : tuple, optional
        Bounding box (minx, miny, maxx, maxy) to filter by. The default is None.
    bbox_crs : str | int | CRS, optional
        CRS of the bbox. If None, the bbox is assumed to be in the CRS of the
        geopackage. The default is None.
    read_geometry : bool, optional
        If True, include the geometry column in the result. The default is True.
    sql_filter : str, optional
        SQL condition appended to the query. The string is not escaped; only use
        trusted input. The default is None.
    **kwargs
        Keyword arguments passed to :func:`geopandas.read_file`.

    Returns
    -------
    gpd.GeoDataFrame | pd.DataFrame
        One row per analysed interval with columns "bro_id", "upper_boundary",
        "lower_boundary", "determination_method", the basic fractions (smaller than 63 um,
        63 um to 2 mm, larger than 2 mm) and one column per sand class.

    Raises
    ------
    ValueError
        If `kind` is not "standard" or "limited".

    Examples
    --------
    >>> fractions = read_fraction_distributions("bhrg.gpkg", kind="limited")

    """
    if kind not in ("standard", "limited"):
        raise ValueError(f"kind must be 'standard' or 'limited', got '{kind}'.")

    sql_filter, no_boreholes = _bbox_sql_filter(file, bbox, bbox_crs, sql_filter)
    if no_boreholes:
        return pd.DataFrame()

    result = _queries.run_query(
        file,
        BHRG,
        f"get_fraction_distributions_{kind}",
        sql_filter=sql_filter,
        **kwargs,
    )
    if result.empty:
        return result

    if not read_geometry:
        result = result.drop(columns="geometry")

    return result


def read_bhrg_geopackage(
    file: str | Path,
    bro_ids: str | list | None = None,
    bbox: tuple | None = None,
    bbox_crs: str | int | CRS | None = None,
    **kwargs,
) -> Collection:
    """
    Read a BHR-G geopackage into a :class:`~geost.base.Collection` with the layers as
    data and the borehole header as header. All boreholes must share one vertical datum.
    Boreholes without a surface level are dropped from both tables.

    Parameters
    ----------
    file : str | Path
        Path to the BHR-G geopackage.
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
    Read all boreholes:

    >>> collection = read_bhrg_geopackage("bhrg.gpkg")

    Read specific boreholes:

    >>> collection = read_bhrg_geopackage("bhrg.gpkg", bro_ids=["BHR1", "BHR2"])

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

    # Drop the missing surface rows to avoid validation errors and warnings
    return Collection(
        data.dropna(subset="surface").reset_index(drop=True),
        header=header.dropna(subset="surface").reset_index(drop=True),
    )
