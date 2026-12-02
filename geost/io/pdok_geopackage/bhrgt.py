from pathlib import Path
from typing import TYPE_CHECKING, Literal

import geopandas as gpd
import pandas as pd

from geost.base import Collection
from geost.io.pdok_geopackage import _queries, _util

if TYPE_CHECKING:
    from pyproj import CRS

BHRGT = "bhrgt"
GEOMETRY_LAYER = "borehole_research"
# Columns that must be numeric in the results of read_header and read_layers
NUMERIC_COLS = ["surface", "final_depth_boring", "upper_boundary", "lower_boundary"]

# Interval data group name -> named query in bhrgt.sql
INTERVAL_QUERIES = {
    "bored": "get_bored_intervals",
    "sampled": "get_sampled_intervals",
    "completed": "get_completed_intervals",
    "contaminated": "get_contaminated_intervals",
    "excavated": "get_excavated_layers",
    "investigated": "get_investigated_intervals",
    "water_content": "get_water_content",
    "organic_matter_content": "get_organic_matter_content",
    "carbonate_content": "get_carbonate_content",
    "volumetric_mass_density": "get_volumetric_mass_density",
    "volumetric_mass_density_solids": "get_volumetric_mass_density_solids",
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
    Read the borehole header from a BHR-GT geopackage. The geometry is the standardized
    location of each borehole, in the CRS of the geopackage. The columns "x" and "y"
    (from the geometry) and "end" (the surface level minus "final_depth_boring") are
    added to the result.

    Parameters
    ----------
    file : str | Path
        Path to the BHR-GT geopackage.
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
        Table aliases are defined in ``bhrgt.sql`` (``br`` = borehole_research). The
        string is not escaped; only use trusted input. The default is None.
    **kwargs
        Keyword arguments passed to :func:`geopandas.read_file`.

    Returns
    -------
    gpd.GeoDataFrame | pd.DataFrame
        One row per borehole, or per descriptive log for boreholes with more than one
        log. The "bro_id" of those boreholes gets the description location and the log
        id as suffix, e.g. "BHR1_veld_5" (see
        :func:`~geost.io.pdok_geopackage._util.suffix_bro_id`). If no boreholes are
        found, the empty result is returned.

    Examples
    --------
    >>> header = read_header("bhrgt.gpkg", bbox=(100000, 450000, 110000, 460000))

    """
    sql_filter, no_boreholes = _bbox_sql_filter(file, bbox, bbox_crs, sql_filter)
    if no_boreholes:
        return pd.DataFrame()

    header = _queries.run_query(
        file,
        BHRGT,
        "get_header",
        sql_filter=sql_filter,
        **kwargs,
    )
    if header.empty:
        return header

    header = _util.suffix_bro_id(_util.cast_numeric(header, NUMERIC_COLS))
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
    Read all layers from a BHR-GT geopackage: the described layers with their soil
    properties (from the "soil" table, joined with "grainshape") and the undescribed
    intervals. For undescribed intervals the reason for the missing description is
    stored in "soil_name_nen5104".

    Parameters
    ----------
    file : str | Path
        Path to the BHR-GT geopackage.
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
        in both, e.g. ``"br.bro_id = 'BHR1'"``. The string is not escaped; only use
        trusted input. The default is None.
    **kwargs
        Keyword arguments passed to :func:`geopandas.read_file`.

    Returns
    -------
    gpd.GeoDataFrame | pd.DataFrame
        One row per layer, per soil of a layer and per grain shape of a soil, sorted by
        "bro_id" and "upper_boundary". The "bro_id" is suffixed per descriptive log for
        boreholes with more than one log, in the same way as in :func:`read_header`.
        Undescribed intervals are only included for
        boreholes that have at least one described layer. If no layers are found, the
        empty result is returned.

    Examples
    --------
    >>> layers = read_layers(
    ...     "bhrgt.gpkg", sql_filter="br.bro_id = 'BHR1'", read_geometry=False
    ... )

    """
    sql_filter, no_boreholes = _bbox_sql_filter(file, bbox, bbox_crs, sql_filter)
    if no_boreholes:
        return pd.DataFrame()

    described = _queries.run_query(
        file,
        BHRGT,
        "get_described_layers",
        sql_filter=sql_filter,
        **kwargs,
    )
    if described.empty:
        return described

    undescribed = _read_undescribed_layers(file)
    undescribed = undescribed[undescribed["log_pk"].isin(described["log_pk"].unique())]

    layers = _util.cast_numeric(
        pd.concat([described, undescribed], ignore_index=True), NUMERIC_COLS
    )
    layers = _util.suffix_bro_id(layers)
    layers = layers.sort_values(["bro_id", "lower_boundary"], ignore_index=True)

    return _util.finalize_result(layers, read_geometry, drop_all_missing)


def _read_undescribed_layers(
    file: str | Path, sql_filter: str | None = None, **kwargs
) -> gpd.GeoDataFrame | pd.DataFrame:
    """
    Read the intervals without a description from a BHR-GT geopackage.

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
        One row per undescribed interval with columns "bro_id", "log_pk",
        "description_location", "upper_boundary", "lower_boundary" and
        "soil_name_nen5104" (the reason for no description).

    """
    return _queries.run_query(
        file,
        BHRGT,
        "get_undescribed_layers",
        sql_filter=sql_filter,
        **kwargs,
    )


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
    Read the interval data of a BHR-GT geopackage. Each group of subtables is read with
    its own query, because the groups have a different cardinality and cannot be joined
    into one table without duplicating rows. All results have the columns "bro_id",
    "upper_boundary" and "lower_boundary" so they can be linked to the layers.

    Parameters
    ----------
    file : str | Path
        Path to the BHR-GT geopackage.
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
        Dictionary with the keys "bored", "sampled" (including sampler and core
        recovery), "completed", "contaminated", "excavated", "investigated" (including
        investigated material), "water_content", "organic_matter_content",
        "carbonate_content", "volumetric_mass_density" and
        "volumetric_mass_density_solids". Groups without records are empty DataFrames.

    Examples
    --------
    >>> intervals = read_interval_data("bhrgt.gpkg", read_geometry=False)
    >>> intervals["water_content"]

    """
    sql_filter, no_boreholes = _bbox_sql_filter(file, bbox, bbox_crs, sql_filter)

    result = {}
    for key, query in INTERVAL_QUERIES.items():
        if no_boreholes:
            result[key] = pd.DataFrame()
            continue
        data = _queries.run_query(file, BHRGT, query, sql_filter=sql_filter, **kwargs)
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
    Read the particle size distributions from a BHR-GT geopackage.

    Parameters
    ----------
    file : str | Path
        Path to the BHR-GT geopackage.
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
        "lower_boundary", "determination_method", the basic fractions (smaller and larger
        than 63 um) and one column per fraction class.

    Raises
    ------
    ValueError
        If `kind` is not "standard" or "detailed".

    Examples
    --------
    >>> fractions = read_particle_distributions("bhrgt.gpkg", kind="detailed")

    """
    if kind not in ("standard", "detailed"):
        raise ValueError(f"kind must be 'standard' or 'detailed', got '{kind}'.")

    sql_filter, no_boreholes = _bbox_sql_filter(file, bbox, bbox_crs, sql_filter)
    if no_boreholes:
        return pd.DataFrame()

    result = _queries.run_query(
        file,
        BHRGT,
        f"get_particle_distributions_{kind}",
        sql_filter=sql_filter,
        **kwargs,
    )
    if result.empty:
        return result

    return _util.finalize_result(result, read_geometry, drop_all_missing)


def read_bhrgt_geopackage(
    file: str | Path,
    bro_ids: str | list | None = None,
    bbox: tuple | None = None,
    bbox_crs: str | int | CRS | None = None,
    **kwargs,
) -> Collection:
    """
    Read a BHR-GT geopackage into a :class:`~geost.base.Collection` with the layers as
    data and the borehole header as header. All boreholes must share one vertical datum.
    Boreholes without a surface level are dropped from both tables.

    Parameters
    ----------
    file : str | Path
        Path to the BHR-GT geopackage.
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
        Collection with the layers as data and the header as header. Boreholes with more
        than one descriptive log are split per log with a suffixed "bro_id" (see
        :func:`read_header`). ``bro_ids`` takes the plain borehole ids.

    Examples
    --------
    >>> collection = read_bhrgt_geopackage("bhrgt.gpkg")
    >>> collection = read_bhrgt_geopackage("bhrgt.gpkg", bro_ids=["BHR1", "BHR2"])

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
