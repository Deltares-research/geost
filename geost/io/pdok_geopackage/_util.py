from pathlib import Path

import pyogrio
from pyproj import CRS, Transformer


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
