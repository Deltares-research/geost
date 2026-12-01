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
    location of each borehole, in the CRS of the geopackage.

    Parameters
    ----------
    file : str | Path
        Path to the BHR-G geopackage.
    bbox : tuple, optional
        Bounding box (minx, miny, maxx, maxy) to filter by. The default is None.
    bbox_crs : str | int | CRS, optional
        CRS of the bbox. The default is None.
    read_geometry : bool, optional
        If True, include the geometry column in the result. The default is True.
    sql_filter : str, optional
        SQL condition appended to the query, e.g. ``"bro_id IN ('BHR1', 'BHR2')"``.
        Table aliases are defined in ``bhrg.sql`` (``br`` = borehole_research). The
        string is not escaped; only use trusted input. The default is None.

    Returns
    -------
    gpd.GeoDataFrame | pd.DataFrame
        One row per borehole.

    """
    if bbox is not None:
        bbox = _util.convert_bbox(bbox, bbox_crs, file, GEOMETRY_LAYER)

    header = _queries.run_query(
        file,
        BHRG,
        "get_header",
        sql_filter=sql_filter,
        bbox=bbox,
        **kwargs,
    )
    header["x"] = header.geometry.x
    header["y"] = header.geometry.y
    header["end"] = header["surface"] - header["final_depth_boring"]

    if drop_all_missing:
        header = header.dropna(axis="columns", how="all")

    if not header.empty and not read_geometry:
        header = header.drop(columns="geometry")

    return header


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
        CRS of the bbox. The default is None.
    read_geometry : bool, optional
        If True, include the geometry column in the result. The default is True.
    sql_filter : str, optional
        SQL condition appended to both layer queries, so it may only use columns present
        in both, e.g. ``"bro_id = 'BHR1'"``. The string is not escaped; only use
        trusted input. The default is None.

    Returns
    -------
    pd.DataFrame
        One row per layer (or per soil of a layer) sorted by "bro_id" and
        "upper_boundary".

    """
    if bbox is not None:
        bbox = _util.convert_bbox(bbox, bbox_crs, file, GEOMETRY_LAYER)

    described = _queries.run_query(
        file,
        BHRG,
        "get_described_layers",
        sql_filter=sql_filter,
        bbox=bbox,
        **kwargs,
    )
    undescribed = _read_undescribed_layers(file)
    undescribed = undescribed[undescribed["bro_id"].isin(described["bro_id"].unique())]

    layers = pd.concat([described, undescribed])

    if not layers.empty:
        layers = layers.sort_values(["bro_id", "upper_boundary"], ignore_index=True)
        if not read_geometry:
            layers = layers.drop(columns="geometry")

    if drop_all_missing:
        layers = layers.dropna(axis="columns", how="all")

    return layers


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
    Read groundwater levels logged in boreholes from the BHR-G geopackage.

    Parameters
    ----------
    file : str | Path
        Path to the BHR-G geopackage.
    bbox : tuple, optional
        Bounding box (minx, miny, maxx, maxy) to filter by. The default is None.
    bbox_crs : str | int | CRS, optional
        CRS of the bbox. The default is None.
    read_geometry : bool, optional
        If True, include the geometry column in the result. The default is True.
    sql_filter : str, optional
        SQL condition appended to the query, e.g. ``"br.bro_id = 'BHR1'"``. The string
        is not escaped; only use trusted input. The default is None.

    Returns
    -------
    gpd.GeoDataFrame | pd.DataFrame
        One row per borehole with columns "bro_id", "groundwater_level" (measured at
        boring), "ghg" and "glg" and "geometry" (if ``read_geometry=True``).

    """
    if bbox is not None:
        bbox = _util.convert_bbox(bbox, bbox_crs, file, GEOMETRY_LAYER)

    result = _queries.run_query(
        file,
        BHRG,
        "get_groundwater_levels",
        sql_filter=sql_filter,
        bbox=bbox,
        **kwargs,
    )

    if not result.empty:
        result = result.dropna(
            subset=["groundwater_level", "ghg", "glg"], how="all"
        ).reset_index(drop=True)
        if not read_geometry:
            result = result.drop(columns="geometry")

    return result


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
        CRS of the bbox. The default is None.
    read_geometry : bool, optional
        If True, include the geometry column in the result. The default is True.
    sql_filter : str, optional
        SQL condition appended to the query. The default is None.

    Returns
    -------
    pd.DataFrame
        One row per analysed interval with columns "bro_id", "upper_boundary",
        "lower_boundary", "determination_method", the basic fractions (smaller than 63 um,
        63 um to 2 mm, larger than 2 mm) and one column per sand class.

    """
    if kind not in ("standard", "limited"):
        raise ValueError(f"kind must be 'standard' or 'limited', got '{kind}'.")

    if bbox is not None:
        bbox = _util.convert_bbox(bbox, bbox_crs, file, GEOMETRY_LAYER)

    result = _queries.run_query(
        file,
        BHRG,
        f"get_fraction_distributions_{kind}",
        sql_filter=sql_filter,
        bbox=bbox,
        **kwargs,
    )

    if not result.empty and not read_geometry:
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
    data. All boreholes must share one vertical datum.

    Parameters
    ----------
    file : str | Path
        Path to the BHR-G geopackage.
    bro_ids : str | list, optional
        Borehole IDs to read. The default is None.
    bbox : tuple, optional
        Bounding box (minx, miny, maxx, maxy) to filter by. The default is None.
    bbox_crs : str | int | CRS, optional
        CRS of the bbox. The default is None.

    Returns
    -------
    :class:`~geost.base.Collection`

    """
    if bro_ids is not None:
        if isinstance(bro_ids, str):
            sql_filter = f"br.bro_id = '{bro_ids}'"
        else:
            bro_ids = (
                tuple(bro_ids) if isinstance(bro_ids, list) else tuple(bro_ids.tolist())
            )
            sql_filter = f"br.bro_id IN {bro_ids}"
    else:
        sql_filter = None

    header = read_header(
        file, sql_filter=sql_filter, bbox=bbox, bbox_crs=bbox_crs, **kwargs
    )
    data = read_layers(
        file,
        sql_filter=sql_filter,
        bbox=bbox,
        bbox_crs=bbox_crs,
        read_geometry=False,
        **kwargs,
    )

    # Drop the missing surface rows to avoid validation errors and warnings
    return Collection(
        data.dropna(subset="surface").reset_index(drop=True),
        header=header.dropna(subset="surface").reset_index(drop=True),
    )


if __name__ == "__main__":
    import shapely

    gpkg = r"c:\data\brobhrgvolledigeset.gpkg"
    bbox = (110_000, 440_000, 120_000, 450_000)
    bbox_crs = "EPSG:28992"
    # header = read_header(gpkg)
    # layers = read_layers(gpkg)

    col = read_bhrg_geopackage(
        gpkg,
        bro_ids=["BHR000000383754", "BHR000000467003"],
        bbox=bbox,
        bbox_crs=bbox_crs,
    )
    print()
