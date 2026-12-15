import operator
from typing import Literal

import numpy as np
import xarray as xr

from geost.models.model_utils import _where


def slice_depth_interval(
    model: xr.Dataset | xr.DataArray,
    upper: int | float | np.ndarray | xr.DataArray = None,
    lower: int | float | np.ndarray | xr.DataArray = None,
    how: Literal["overlap", "majority", "inner"] = "overlap",
    drop: bool = True,
):
    """
    See docstring of :meth:`geost.models.ModelDataset.slice_depth_interval` for details.

    """
    sliced = model.copy()
    _, _, zres = model.gst.resolution()

    check_upper = operator.lt if how == "overlap" else operator.le
    check_lower = operator.gt if how == "overlap" else operator.ge

    if how == "overlap":
        upper_bound = sliced.gst.z - 0.5 * zres
        lower_bound = sliced.gst.z + 0.5 * zres
    elif how == "majority":
        upper_bound = sliced.gst.z
        lower_bound = sliced.gst.z
    elif how == "inner":
        upper_bound = sliced.gst.z + 0.5 * zres
        lower_bound = sliced.gst.z - 0.5 * zres
    else:
        raise ValueError(
            "Invalid value for 'how', use 'overlap', 'majority' or 'inner'"
        )

    if upper is not None:
        upper, upper_bound = _check_to_broadcast(upper, upper_bound, model)
        sliced = _where(sliced, check_upper(upper_bound, upper), drop=drop)

    if lower is not None:
        lower, lower_bound = _check_to_broadcast(lower, lower_bound, model)
        sliced = _where(sliced, check_lower(lower_bound, lower), drop=drop)

    return sliced


def _check_to_broadcast(
    values: int | float | np.ndarray | xr.DataArray,
    bounds: xr.DataArray,
    ds: xr.Dataset | xr.DataArray,
):
    """
    Helper function for `slice_depth_interval` to broadcast selection criteria if needed.

    """
    if isinstance(values, (int, float)):
        return values, bounds

    values, bounds, _ = xr.broadcast(values, bounds, ds)

    return values, bounds


def most_common(da: xr.DataArray, return_thickness=False) -> xr.DataArray | xr.Dataset:
    """
    See docstring of :meth:`geost.models.ModelDataArray.most_common` for details.

    Parameters
    ----------
    da : xr.DataArray
        The voxelmodel variable to determine the most common value of along the z
        dimension.
    return_thickness : bool, optional
        If True, also return the thickness of the most common value. The default is
        False.

    Returns
    -------
    xr.DataArray | xr.Dataset
        The most common value per x, y location. If `return_thickness` is True, a Dataset
        with the variables "most_common" and "thickness".

    """
    from scipy import stats

    x_dim, y_dim = da.gst.x_dim, da.gst.y_dim

    result, counts = stats.mode(
        da, axis=da.get_axis_num(da.gst.z_dim), nan_policy="omit"
    )
    *_, zres = da.gst.resolution()

    result = xr.DataArray(
        result, coords={y_dim: da[y_dim], x_dim: da[x_dim]}, dims=(y_dim, x_dim)
    )

    if return_thickness:
        thickness = counts * zres
        thickness = xr.DataArray(
            thickness, coords={y_dim: da[y_dim], x_dim: da[x_dim]}, dims=(y_dim, x_dim)
        )
        result = xr.Dataset({"most_common": result, "thickness": thickness})

    return result


def get_surface_level(da: xr.Dataset | xr.DataArray) -> xr.DataArray:
    """
    Get the surface level of a voxelmodel. The surface is calculated by determining the
    highest elevation where the voxelmodel has non-null values and adding half of the
    vertical resolution.

    Parameters
    ----------
    da : xr.Dataset | xr.DataArray
        The voxelmodel from which to determine the surface level. If a Dataset is provided,
        the first data variable will be used to determine the surface.

    Returns
    -------
    xr.DataArray
        A DataArray representing the surface level of the voxelmodel, with the same x and y
        coordinates as the input model. The surface level is calculated as the highest
        non-null value along the z dimension plus half of the vertical resolution.

    """
    if isinstance(da, xr.Dataset):
        da = da[list(da.data_vars)[0]]  # Use first data variable to get surface

    *_, zres = da.gst.resolution()
    surface = da[da.gst.z_dim].where(da.notnull()).max(dim=da.gst.z_dim) + abs(
        0.5 * zres
    )
    return surface
