from __future__ import annotations

import itertools
from collections.abc import Iterable
from functools import partial, singledispatchmethod
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterable, Literal

import geopandas as gpd
import numpy as np
import pandas as pd
import xarray as xr
from pyproj import CRS

from geost import export, validation
from geost.abstract_classes import AbstractBase
from geost.exceptions import MissingDepthError, MissingSurveyIDError
from geost.utils import conversion, depth, spatial
from geost.validation.method_checks import (
    _requires_depth,
    _requires_geometry,
    _requires_surface,
    _requires_xy,
)

if TYPE_CHECKING:
    from pyproj import CRS
    from shapely.geometry.base import BaseGeometry

type DataFrame = pd.DataFrame | gpd.GeoDataFrame
type GeometryType = BaseGeometry | list[BaseGeometry]


@pd.api.extensions.register_dataframe_accessor("gst")
class GeostFrame(AbstractBase):
    def __init__(self, dataframe: DataFrame):
        self._obj = dataframe
        self._set_positional_columns()

    def _set_positional_columns(self):
        """
        Determine which columns in the DataFrame contain x, y and depth information and
        set them as attributes of the accessor. The method looks for the presence of x, y,
        top and bottom columns in the DataFrame by comparing the column names to a set of
        possible names for these types of columns defined in `geost.validation.column_names`.

        If a column is not found for a specific type of positional information,
        the corresponding attribute will be set to None.

        """
        check = partial(validation.check_column_name, self._obj.columns)

        if not (nr := check("nr")):
            from geost.exceptions import MissingSurveyIDError
            from geost.validation import column_names

            known_names = column_names.POSITIONAL_COLUMN_NAMES["nr"]
            raise MissingSurveyIDError(
                "DataFrame must contain a column identifying survey ID. Make sure one of "
                f"{known_names} is present."
            )

        self._nr = nr
        self._surface = check("surface")
        self._end = check("end")
        self._x = check("x_coordinate")
        self._y = check("y_coordinate")
        self._top = check("top")
        self._bottom = check("depth")

    def rename_positional_columns_like(self, other: pd.DataFrame) -> pd.DataFrame:
        """
        Rename the positional columns of this DataFrame to match those of another
        DataFrame.

        Parameters
        ----------
        other : pd.DataFrame
            DataFrame to match columns with.

        Returns
        -------
        pd.DataFrame
            DataFrame with renamed columns.

        Notes
        -----
        The DataFrame that is used to rename to columns by must be compatible with the
        ``.gst`` accessor, i.e. at least have a valid survey ID column (e.g. "nr").
        The method only renames positional columns that exist in both DataFrames.

        Examples
        --------
        >>> import geost
        ... df = geost.pandas_dataframe({"nr": ["a"], "mv": [-1]})
        ... other = geost.pandas_dataframe({"bro_id": ["b"], "mv": [0], "end": [3]})
        ... df.gst.rename_positional_columns_like(other)
           bro_id  mv
        0       a  -1
        >>> other.gst.rename_positional_columns_like(df)
          nr  mv  end
        0  b   0    3

        """
        obj = self._obj.rename(
            columns={
                self_name: other_name
                for self_name, other_name in zip(
                    self.positional_columns.values(),
                    other.gst.positional_columns.values(),
                )
                if self_name is not None and other_name is not None
            },
            errors="ignore",
        )
        return obj

    @property
    def positional_columns(self) -> dict:
        return {
            "nr": self._nr,
            "surface": self._surface,
            "end": self._end,
            "x": self._x,
            "y": self._y,
            "top": self._top,
            "depth": self._bottom,
        }

    @property
    def nr(self) -> pd.Series:
        """
        Return the survey ID column as a pandas Series.

        """
        return self._obj[self._nr]

    @property
    def has_geometry(self):
        """
        Returns True if the object is a GeoDataFrame with a valid geometry column, False
        otherwise. Used to determine whether specific geospatial operations can be performed
        on the object.

        """
        if isinstance(self._obj, gpd.GeoDataFrame):
            if self._obj._geometry_column_name is not None:
                # Only if self._obj is a GeoDataFrame we can check this attribute
                return True
        return False

    @property
    def has_xy_columns(self):
        """
        Returns True if the object contains x and y columns, False otherwise. Used to
        determine whether specific selection operations can be performed on the object.

        """
        if self._x is not None and self._y is not None:
            return True
        return False

    @property
    def has_surface_column(self):
        """
        Returns True if the object contains a surface column, False otherwise. Used to
        determine whether specific selection operations can be performed on the object.

        """
        if self._surface is not None:
            return True
        return False

    @property
    def has_depth_columns(self):
        """
        Returns True if the object contains information about depth, such as 'top' and
        'bottom' or 'depth' columns, False otherwise. Used to determine whether specific
        selection operations can be performed on the object.

        """
        if self._surface is not None and self._bottom is not None:
            return True
        return False

    @property
    def is_layered(self):
        """
        Returns True if the object contains layered data, i.e. both 'top' and 'bottom'
        columns, False otherwise. Used to determine whether specific selection operations
        can be performed on the object.

        """
        if self._top is not None and self._bottom is not None:
            return True
        return False

    @property
    def first_row_survey(self):
        """
        Get a boolean mask indicating the locations of new survey IDs in the data. This
        is used to identify the first layer of each survey.

        Returns
        -------
        pd.Series
            Boolean Series with True at locations where a new survey ID starts, and False
            elsewhere.

        """
        first_row = self._obj[self._nr] != self._obj[self._nr].shift()
        first_row = first_row.fillna(True)
        # We do an explicit fillna because some dtypes result in <NA> in boolean comparison.
        # The first row of the DataFrame is always the start of a new survey
        return first_row

    @property
    def last_row_survey(self):
        """
        Get a boolean mask indicating the locations of the last row in each survey. This
        is used to identify the last layer of each survey.

        Returns
        -------
        pd.Series
            Boolean Series with True at locations where the last row of a survey is, and False
            elsewhere.

        """
        last_row_survey = self._obj[self._nr] != self._obj[self._nr].shift(-1)
        last_row_survey = last_row_survey.fillna(True)
        # We do an explicit fillna because some dtypes result in <NA> in boolean comparison.
        # The last row of the DataFrame is always the end of a survey
        return last_row_survey

    @staticmethod
    def _to_iterable(value: str | Iterable) -> Iterable:
        if isinstance(value, str):
            value = [value]
        return value

    @_requires_depth
    def _get_depth_relative_to_surface(self):
        """
        Get copy of the self._obj with depth columns converted to depth relative
        to surface level.

        """
        data = self._obj.copy()
        data[self._bottom] = data[self._surface] - data[self._bottom]
        if self._top:
            data[self._top] = data[self._surface] - data[self._top]
        return data

    def validate(self, return_result: bool = False):
        """
        Validate the DataFrame by checking for the presence of crucial information, data
        types and consistency of the data.

        Parameters
        ----------
        return_result : bool, optional
            If True, the validation result object will be returned. The default is False.

        Returns
        -------
        pd.DataFrame
            The validated DataFrame, which may have been modified by the validation process
            according to the validation configuration (e.g. invalid data may have been dropped or flagged).
        ValidationResult
            If return result is True, returns the result of the validation, which is
            a :class:`~geost.validation.validate.ValidationResult` object.

        """
        validated_obj, validation_result = validation.validate_geostframe(
            self._obj,
            has_depth_columns=self.has_depth_columns,
            is_layered=self.is_layered,
            first_row_in_survey=self.first_row_survey,
            positional_columns=self.positional_columns,
        )

        if return_result:
            return validated_obj, validation_result
        else:
            return validated_obj

    def to_crs(self, crs: str | int | CRS) -> gpd.GeoDataFrame:
        """
        Change the coordinate reference system (CRS) to a given target CRS.

        Parameters
        ----------
        crs : str | int | CRS
            EPSG of the target CRS. Takes anything that can be interpreted by
            `pyproj.crs.CRS.from_user_input()`.

        Returns
        -------
        gpd.GeoDataFrame
            The GeoDataFrame with the CRS set to the target CRS.

        Raises
        ------
        TypeError
            If the GeoDataFrame has no valid geometry column.

        Notes
        -----
        The `to_crs` accessor method additionally transforms separate x and y columns,
        whereas using the `to_crs` method directly on the GeoDataFrame only transforms
        the geometry column. GeoDataframe `crs` property and `set_crs` should be accessed
        directly from the GeoDataFrame, as they do not have a custom implementation through
        the accessor.

        Examples
        --------
        Change the horizontal reference to WGS 84 UTM zone 31N:

        >>> new_gdf = gdf.gst.to_crs(32631)

        This would be the same as:

        >>> new_gdf = gdf.gst.to_crs("epsg:32631")

        As Pyproj is very flexible, you can even use the CRS's full official name:

        >>> new_gdf = gdf.gst.to_crs("WGS 84 / UTM zone 31N")

        """
        if not self.has_geometry:
            raise TypeError(
                "Method 'to_crs' requires a GeoDataFrame with a valid "
                "geometry column. Use :meth:`transform_coordinates` to change coordinates "
                "of a regular DataFrame."
            )
        if self._obj.crs == crs:
            return self._obj

        transformed = self._obj.to_crs(crs)

        if self.has_xy_columns:
            transformed[self._x] = transformed.geometry.x
            transformed[self._y] = transformed.geometry.y

        return transformed

    @_requires_xy
    def transform_coordinates(
        self,
        original_crs: str | int | CRS,
        target_crs: str | int | CRS,
        xbot: str | None = None,
        ybot: str | None = None,
    ) -> DataFrame:
        """
        Transform the coordinates of GeoDataFrame or DataFrame to a given coordinate
        reference system (CRS).

        Parameters
        ----------
        original_crs : str | int | CRS
            Original CRS of the coordinates. Takes anything that can be interpreted by
            `pyproj.crs.CRS.from_user_input()`.
        target_crs : str | int | CRS
            Target CRS of the coordinates. Takes anything that can be interpreted by
            `pyproj.crs.CRS.from_user_input()`.
        xbot, ybot : str | None, optional
            In case data is inclined, specify labels for columns holding the coordinates
            of the bottom of each layer. These coordinates will be then transformed as well.
            The default is None, which means that these coordinates are not transformed.

        Returns
        -------
        DataFrame
            Transformed DataFrame with coordinates in the target CRS.

        """
        from geost.utils.projections import horizontal_reference_transformer

        transformer = horizontal_reference_transformer(original_crs, target_crs)
        new_x, new_y = transformer.transform(self._obj[self._x], self._obj[self._y])

        transformed = self._obj
        transformed[self._x] = new_x
        transformed[self._y] = new_y

        if xbot and ybot:
            new_xbot, new_ybot = transformer.transform(self._obj[xbot], self._obj[ybot])
            transformed[xbot] = new_xbot
            transformed[ybot] = new_ybot

        return transformed

    def to_header(
        self,
        include_columns: str | Iterable[str] | None = None,
        coordinate_names: tuple[str, str] = None,
        crs: str | int | CRS = None,
    ) -> gpd.GeoDataFrame:
        """
        Create a header GeoDataFrame from the DataFrame to be used as a header table for
        the creation of a :class:`~geost.base.Collection` object. The header contains one
        row per unique object in the DataFrame, identified by the "nr" column. The header
        can contain a geometry column with point geometries created from specified coordinate
        columns in the DataFrame. By default only the columns 'nr', 'surface', 'x', and 'y'
        or aliases (see `POSSIBLE_COLUMN_NAMING` in :py:mod:`~geost.validation.column_names`)
        are included. Optional columns can be given to be included using the include_columns parameter.

        Parameters
        ----------
        include_columns : str | Iterable[str] | None, optional
            Columns to additionally include in the header. The default is None, which means
            that only the default columns 'nr', 'surface', 'x' and 'y' or their aliases are included.
        coordinate_names : tuple[str, str], optional
            Tuple specifying the names of the columns to be used as coordinates for the
            geometry column. The default is None, which means that it automatically tries
            to find the names of the x and y columns (see `POSSIBLE_COLUMN_NAMING` in
            :py:mod:`~geost.validation.column_names` ). If not found, no geometry column
            will be created. Note that coordinate_names are ignored when an active geometry
            column is present.
        crs : str | int | CRS, optional
            Coordinate reference system for the geometry column. The default is None,
            which means no CRS will be assigned to the resulting GeoDataFrame.

        Returns
        -------
        gpd.GeoDataFrame
            GeoDataFrame containing one row per unique object in the DataFrame, with optional
            geometry column and specified columns included or excluded.

        Raises
        ------
        KeyError
            Raised if the specified coordinate columns are not found in the DataFrame.

        Examples
        --------
        To create a header GeoDataFrame with only default columns from the DataFrame and no geometry
        column:

        >>> header = data.gst.to_header()

        To create a header GeoDataFrame with only default columns, two specified columns
        'column1' and 'column2' from the DataFrame and no geometry column:

        >>> header = data.gst.to_header(include_columns=["column1", "column2"])

        To create a header GeoDataFrame with a geometry column created from alternative coordinate
        names and a specific CRS:

        >>> header = data.gst.to_header(
        ...     coordinate_names=("x_alternative", "y_alternative"), crs=28992,
        ... )

        """
        import shapely

        header_columns = [self._nr, self._x, self._y, self._surface, self._end]
        if self.has_geometry:
            header_columns.append(self._obj.active_geometry_name)

        if include_columns is not None:
            header_columns += list(self._to_iterable(include_columns))

        header = self._obj.filter(header_columns).drop_duplicates(
            subset=self._nr, ignore_index=True
        )
        if header.gst.has_geometry:
            if crs is not None and header.crs is None:
                header = header.set_crs(crs)
            elif header.crs is not None and crs is not None and crs != header.crs:
                header = header.gst.to_crs(crs)
            return header

        if coordinate_names is not None:
            x_col, y_col = coordinate_names
            if not {x_col, y_col}.issubset(header.columns):
                raise KeyError(
                    f"Coordinate columns '{x_col}' and/or '{y_col}' not found in DataFrame."
                )
            geometry = shapely.points(header[x_col], header[y_col])
            # NOTE: future versions may require other geometry types too
        elif self._x and self._y:
            geometry = shapely.points(header[self._x], header[self._y])
        else:
            geometry = None

        return gpd.GeoDataFrame(header, geometry=geometry, crs=crs)

    def to_collection(
        self,
        crs: str | int | CRS = None,
        vertical_datum: str | int | CRS = None,
        coordinate_names: tuple[str, str] = None,
        include_in_header: str | Iterable[str] | None = None,
        metadata: dict[str, Any] | None = {},
    ):
        """
        Create a :class:`geost.base.Collection` from the current GeoDataFrame or DataFrame.

        Parameters
        ----------
        crs : str | int | CRS, optional
            Coordinate reference system for the geometry column. The default is None,
            which means no CRS will be assigned to the resulting GeoDataFrame.
        vertical_datum : str | int | CRS, optional
            Vertical datum for the collection. The default is None.
        coordinate_names : tuple[str, str], optional
            Tuple specifying the names of the columns to be used as coordinates for the
            geometry column. The default is None, which means that it automatically tries
            to find the names of the x and y columns (see :py:mod:`~geost.validation.column_names` ). If not found, no geometry column
            will be created. Note that if a geometry column exists, these names are ignored
            and the geometry column is used.
        include_in_header : str | Iterable[str] | None, optional
            Columns to additionally include in the header. The default is None, which means
            that only the default columns 'nr', 'surface', 'x' and 'y' or their aliases are included.
        metadata : dict[str, Any] | None, optional
            Metadata to attach to the collection. The default is an empty dictionary.

        Returns
        -------
        :class:`geost.base.Collection`
            A Collection instance created from the current GeoDataFrame or DataFrame.

        """
        from geost.base import Collection  # Avoid circular import

        if self.has_geometry and self._obj.crs is not None and crs is not None:
            data = self.to_crs(crs)
            header = data.gst.to_header()
        else:
            header = self.to_header(
                crs=crs,
                coordinate_names=coordinate_names,
                include_columns=include_in_header,
            )
            data = self._obj

        if (geometry_column := header.active_geometry_name) is not None:
            data = data.drop(columns=geometry_column, errors="ignore")

        return Collection(
            data,
            header=header,
            vertical_datum=vertical_datum,
            metadata=metadata,
        )

    def standardize_column_names(self) -> pd.DataFrame | gpd.GeoDataFrame:
        """
        Standardize column names to a consistent format used in GeoST. This is useful if
        you want to combine data from different sources that may have different naming
        conventions for essential columns such as 'nr', 'surface', 'x', 'y', 'top',
        'bottom' and/or 'depth'.

        Returns
        -------
        pd.DataFrame | gpd.GeoDataFrame
            The DataFrame or GeoDataFrame with standardized column names.

        """
        if self._top:
            mapping = {
                self._nr: "nr",
                self._surface: "surface",
                self._x: "x",
                self._y: "y",
                self._top: "top",
                self._bottom: "depth",  # Use 'depth' so concatenation of layered and discrete data goes well
            }
        else:
            mapping = {
                self._nr: "nr",
                self._surface: "surface",
                self._x: "x",
                self._y: "y",
                self._bottom: "depth",
            }

        if self._end is not None:
            mapping[self._end] = "end"

        return self._obj.rename(columns=mapping, errors="ignore")

    @_requires_geometry
    def select_within_bbox(
        self,
        xmin: int | float,
        ymin: int | float,
        xmax: int | float,
        ymax: int | float,
        invert: bool = False,
    ) -> gpd.GeoDataFrame:
        """
        Select data within a specified bounding box (xmin, ymin, xmax, ymax).

        Parameters
        ----------
        xmin : float | int
            Minimum x-coordinate of the bounding box.
        ymin : float | int
            Minimum y-coordinate of the bounding box.
        xmax : float | int
            Maximum x-coordinate of the bounding box.
        ymax : float | int
            Maximum y-coordinate of the bounding box.
        invert : bool, optional
            Invert the selection, so select all objects outside of the
            bounding box in this case, by default False.

        Returns
        -------
        gpd.GeoDataFrame
            GeoDataFrame instance containing only the selected geometries.

        """
        selection = spatial.select_points_within_bbox(
            self._obj, xmin, ymin, xmax, ymax, invert=invert
        )
        return selection

    @_requires_geometry
    def select_with_points(
        self,
        points: str | Path | gpd.GeoDataFrame | GeometryType,
        max_distance: float | int,
        n_points: int = None,
        invert: bool = False,
    ) -> gpd.GeoDataFrame:
        """
        Select all data that lie within a maximum distance from given point geometries.

        Parameters
        ----------
        points : str | Path | gpd.GeoDataFrame | GeometryType
            Any type of point geometries that can be used for the selection: GeoDataFrame
            containing points or filepath to a shapefile like file, or Shapely Point,
            MultiPoint or list containing Point objects.
        max_distance : float | int
            Maximum distance from the selection points.
        n_points : int, optional
            Number of nearest points to select, by default None, which means that all points
            within the buffer are selected.
        invert : bool, optional
            Invert the selection, by default False.

        Returns
        -------
        gpd.GeoDataFrame
            GeoDataFrame instance containing only the selected geometries.

        """
        selection = spatial.select_points_near_points(
            self._obj,
            points,
            max_distance,
            n_points=n_points,
            invert=invert,
        )
        return selection

    @_requires_geometry
    def select_with_lines(
        self,
        lines: str | Path | gpd.GeoDataFrame | GeometryType,
        max_distance: float | int,
        invert: bool = False,
    ) -> gpd.GeoDataFrame:
        """
        Select all data that lie within a maximum distance from given line geometries.

        Parameters
        ----------
        lines : str | Path | gpd.GeoDataFrame | GeometryType
            Any type of line geometries that can be used for the selection: GeoDataFrame
            containing lines or filepath to a shapefile like file, or Shapely LineString,
            MultiLineString or list containing LineString objects.
        max_distance : float | int
            Maximum distance from the selection lines.
        invert : bool, optional
            Invert the selection, selects all data that lie outside the specified maximum
            distance from the given line geometries. The default is False.

        Returns
        -------
        gpd.GeoDataFrame
            GeoDataFrame instance containing only the selected geometries.

        """
        selection = spatial.select_points_near_lines(
            self._obj, lines, max_distance, invert=invert
        )
        return selection

    @_requires_geometry
    def select_within_polygons(
        self,
        polygons: str | Path | gpd.GeoDataFrame | GeometryType,
        buffer: float | int = 0,
        invert: bool = False,
    ) -> gpd.GeoDataFrame:
        """
        Select all data that lie within given polygon geometries.

        Parameters
        ----------
        polygons : str | Path | gpd.GeoDataFrame | GeometryType
            Any type of polygon geometries that can be used for the selection: GeoDataFrame
            containing polygons or filepath to a shapefile like file, or Shapely Polygon,
            MultiPolygon or list containing Polygon objects.
        buffer : float | int, optional
            Optional buffer distance around the polygon selection geometries. The default
            is 0.
        invert : bool, optional
            Invert the selection, selects all data that lie outside the selection polygons.

        Returns
        -------
        gpd.GeoDataFrame
            GeoDataFrame instance containing only the selected geometries.

        """
        selection = spatial.select_points_within_polygons(
            self._obj, polygons, buffer, invert=invert
        )
        return selection

    @_requires_geometry
    def find_point_pairs(
        self,
        points: str | Path | gpd.GeoDataFrame | GeometryType,
        max_distance: float | int,
        n_points: int = None,
        return_distance: bool = False,
        return_dataframe: bool = False,
    ) -> np.ndarray | pd.DataFrame:
        """
        Find pairs of points between the data and the given query points that are within
        a specified maximum distance.

        Parameters
        ----------
        points : str | Path | gpd.GeoDataFrame | GeometryType
            Any type of point geometries that can be used for the selection: GeoDataFrame
            containing points or filepath to a shapefile like file, or Shapely Point,
            MultiPoint or list containing Point objects.
        max_distance : float | int
            Maximum distance between points to be considered a pair.
        n_points : int, optional
            The maximum number of nearest points to return for each point. If None,
            all points within the max_distance are returned. The default is None.
        return_distance : bool, optional
            If True, the distances between the paired points will be returned as well. The
            default is False.
        return_dataframe : bool, optional
            If True, the result will be returned as a pandas DataFrame with columns
            ["left_nr", "right_nr", "distance"]. Note that this ignores the ``return_distance``
            parameter, as the distance column will always be included in the DataFrame.
            The default is False, which returns a numpy array.

        Returns
        -------
        np.ndarray | pd.DataFrame
            Array of shape (n_pairs, 2) containing the dataframe indices of the paired
            points in the data (column 0) and the query points (column 1) within range. If
            ``return_distance`` is True, the array will have shape (n_pairs, 3) with the
            third column containing the distances between the paired points.

            If ``return_dataframe`` is True, a pandas DataFrame will be returned instead
            with columns ["left_nr", "right_nr", "distance"].

        """
        from scipy.spatial import KDTree

        points = conversion.check_geometry_instance(points)

        data_tree = KDTree(self._obj.get_coordinates())
        query_tree = KDTree(points.get_coordinates())

        pairs = data_tree.query_ball_tree(query_tree, max_distance)
        pairs = np.array(
            [[ix, p] for ix, pair in zip(self._obj.index, pairs) for p in pair if pair]
        )
        # Map the query point indices back to the original indices of the points
        # GeoDataFrame. Important if the points index is not a simple range index.
        pairs[:, 1] = points.index[pairs[:, 1]]

        # Get distances for point pairs
        distances = np.linalg.norm(
            self._obj.loc[pairs[:, 0]].get_coordinates().values
            - points.loc[pairs[:, 1]].get_coordinates().values,
            axis=1,
        )

        # Get the nearest n points only from each query point
        if n_points is not None:
            ordering = np.lexsort((distances, pairs[:, 1]))
            pairs = pairs[ordering]
            distances = distances[ordering]

            to_keep = np.roll(pairs[:, 1], 1) != pairs[:, 1]
            to_keep = (
                np.convolve(
                    to_keep.astype(int), np.ones(n_points, dtype=int), mode="full"
                )[: len(to_keep)]
                > 0
            )
            pairs = pairs[to_keep]
            distances = distances[to_keep]

        if return_distance:
            pairs = np.c_[pairs, distances]

        if return_dataframe:
            try:
                right_nr = points.loc[pairs[:, 1], points.gst._nr].values
            except MissingSurveyIDError:
                right_nr = pairs[:, 1]  # If survey ID not available, add the index

            pairs = pd.DataFrame(
                {
                    "left_nr": self._obj.loc[pairs[:, 0], self._obj.gst._nr].values,
                    "right_nr": right_nr,
                    "distance": distances,
                }
            )

        return pairs

    @_requires_depth
    def determine_end_depth(self) -> pd.Series:
        """
        Determines the end depth of each survey in the data, by looking at the difference
        between the surface and the bottom of the last layer in each survey. This is useful
        for example to determine the total depth of each survey.

        Returns
        -------
        pd.Series
            Series containing the end depth for each row in the data with the same index
            as the original GeoDataFrame.

        """
        ends = self._obj.groupby(self._nr)[self._bottom].transform("max")
        ends = self._obj[self._surface] - ends
        return ends

    @_requires_surface
    def select_by_elevation(
        self,
        top_min: float | int = None,
        top_max: float | int = None,
        end_min: float | int = None,
        end_max: float | int = None,
    ) -> gpd.GeoDataFrame:
        """
        Select data based on the elevation of the top and/or end of the survey.

        Parameters
        ----------
        top_min : float | int, optional
            Minimum elevation of the top of the survey for selection.
        top_max : float | int, optional
            Maximum elevation of the top of the survey for selection.
        end_min : float | int, optional
            Minimum elevation of the end of the survey for selection.
        end_max : float | int, optional
            Maximum elevation of the end of the survey for selection.

        Returns
        -------
        gpd.GeoDataFrame
            GeoDataFrame instance containing only the selected surveys.

        Raises
        ------
        MissingDepthError
            If `end_min` or `end_max` is used and the data has no column 'end' and no
            depth information from which the end depth can be determined.

        """
        selected = self._obj

        if top_min is not None or top_max is not None:
            top_min = top_min if top_min is not None else -1e34
            top_max = top_max if top_max is not None else 1e34
            selected = selected[selected[self._surface].between(top_min, top_max)]

        if end_min is not None or end_max is not None:
            end_min = end_min if end_min is not None else -1e34
            end_max = end_max if end_max is not None else 1e34

            if self._end is None:
                try:
                    end = self.determine_end_depth()
                except MissingDepthError as e:
                    raise MissingDepthError(
                        "Cannot use 'end_min' and 'end_max' in select_by_elevation data"
                        "has no column 'end' and no depth information is found in the data."
                    ) from e
                mask = end.between(end_min, end_max)
            else:
                mask = selected[self._end].between(end_min, end_max)

            selected = selected[mask]

        return selected

    def select_by_length(
        self, min_length: float = None, max_length: float = None
    ) -> gpd.GeoDataFrame:
        """
        Select data based on the length of the survey, which is determined by the
        difference between the surface and the end of the survey.

        Parameters
        ----------
        min_length : float, optional
            Minimum length of the survey for selection.
        max_length : float, optional
            Maximum length of the survey for selection.

        Returns
        -------
        gpd.GeoDataFrame
            GeoDataFrame instance containing only the selected surveys.

        Raises
        ------
        MissingDepthError
            If the data has no column 'end' and no depth information from which the end
            depth can be determined.

        """
        selected = self._obj

        if min_length is not None or max_length is not None:
            min_length = min_length if min_length is not None else -1e34
            max_length = max_length if max_length is not None else 1e34

            if self._end is None:
                try:
                    end = self.determine_end_depth()
                except MissingDepthError as e:
                    raise MissingDepthError(
                        "Cannot use select_by_length if data has no column 'end' and no depth "
                        "information is found in the data."
                    ) from e
                mask = (selected[self._surface] - end).between(min_length, max_length)
            else:
                mask = (selected[self._surface] - selected[self._end]).between(
                    min_length, max_length
                )

            selected = selected[mask]

        return selected

    @_requires_geometry
    def spatial_join(
        self,
        geometries: str | Path | gpd.GeoDataFrame,
        label_id: str | Iterable,
        drop_label_if_exists: bool = False,
        **kwargs,
    ) -> gpd.GeoDataFrame:
        """
        Join information from another GeoDataFrame by a spatial relationship (e.g. overlap)
        between the geometries in the original GeoDataFrame with the geometries in the other
        GeoDataFrame.

        Parameters
        ----------
        geometries : str | Path | gpd.GeoDataFrame
            Geometries to join with the information from. Can be a GeoDataFrame or a
            file path to a geospatial file that can be read as a GeoDataFrame.
        label_id : str | Iterable
            Column name(s) in the geometries GeoDataFrame to join the information from.
        drop_label_if_exists : bool, optional
            If True, will drop the specified 'label_id' from the original GeoDataFrame if
            these already exist as a column or columns, before the spatial join. Otherwise,
            suffixes will automatically be added to the joined columns to avoid naming conflicts.
            The default is False.
        **kwargs
            Keyword arguments to be passed to the GeoPandas :meth:`geopandas.GeoDataFrame.sjoin`
            function. See relevant documentation for more information.

        Returns
        -------
        gpd.GeoDataFrame
            GeoDataFrame resulting from the spatial join.

        """
        geometries = conversion.check_geometry_instance(geometries)
        geometries = spatial.check_and_coerce_crs(geometries, self._obj.crs)

        result = self._obj.copy()

        if drop_label_if_exists:
            result = result.drop(columns=label_id, errors="ignore")

        label_id = [label_id] if isinstance(label_id, str) else list(label_id)
        geometry_name = geometries._geometry_column_name

        result = result.sjoin(geometries[[geometry_name] + label_id], **kwargs)
        return result.drop(columns="index_right")

    def select_by_values(
        self,
        column: str,
        values: int | float | str | Iterable | slice,
        how: str = "or",
        invert: bool = False,
        inclusive: str = "both",
    ) -> pd.DataFrame:
        """
        Select data based on the presence of values in a given column. Can be used for
        example to select data that contain peat in the lithology column.

        Parameters
        ----------
        column : str
            Name of the column to look for the selection values in.
        values : int | float | str | Iterable | slice
            Value or array-like set of values to look for in the column. In case of numerical
            values, a slice can be used to select data that contain a specific range of values,
            see example below.
        how : {"and", "or"}, optional
            Either "and" or "or", only used when multiple categorical values are provided.
            "and" requires all selection values to be present in the column for selection. "or"
            will select the data if any one of the values are found in the column. The default
            is "or".
        invert : bool, optional
            If True, the selection is inverted so that data that does not match the selection
            criteria is returned instead. The default is False.
        inclusive : {"both", "neither", "left", "right"}, optional
            When a slice is used for selection to include boundaries or not. The
            default is "both".

        Returns
        -------
        pd.DataFrame
            New DataFrame containing only the data selected by this method.

        Raises
        ------
        IndexError
            If `column` does not exist in the DataFrame.
        TypeError
            If the type of `values` is not supported, or if a slice is used on a
            non-numerical column.

        Examples
        --------
        To select data where both clay ("K") and peat ("V") are present at the same
        time, use "and" as a selection method:

        >>> selection = data.gst.select_by_values("lith", ["V", "K"], how="and")

        To select data that can have one, or both lithologies, use or as the selection
        method:

        >>> selection = data.gst.select_by_values("lith", ["V", "K"], how="or")

        In case of numerical values, use a slice to select data that contain a specific
        range of values. For example, to select data that contain cone resistances ("qc")
        between 15 and 20 MPa:

        >>> selection = data.gst.select_by_values("qc", slice(15, 20))

        """
        if column not in self._obj.columns:
            raise IndexError(
                f"The column '{column}' does not exist and cannot be used for selection"
            )

        selected = self._select_by_values(values, column, how, inclusive)

        if invert:
            exclude_indices = selected.index
            selected = self._obj.loc[~self._obj.index.isin(exclude_indices)]

        return selected

    @singledispatchmethod
    def _select_by_values(
        self, values: Any, column: str, how: str, inclusive: str
    ) -> pd.DataFrame:
        raise TypeError(
            f"Unsupported type of selection values: {type(values)} values must be "
            "either a string\n, an iterable, or a slice for numerical values."
        )

    @staticmethod
    def _match(series: pd.Series, value: Any) -> pd.Series:
        if pd.api.types.is_scalar(value) and pd.isna(value):
            return series.isna()
        return series == value

    @_select_by_values.register(int | float | str | type(None))
    @_select_by_values.register(type(pd.NA))
    @_select_by_values.register(type(pd.NaT))
    def _(self, values, column, *_) -> pd.DataFrame:
        selected = self._obj
        valid = selected[self._nr][self._match(selected[column], values)].unique()
        selected = selected[selected[self._nr].isin(valid)]
        return selected

    @_select_by_values.register(
        set | list | np.ndarray | pd.Series | pd.arrays.ArrowStringArray
    )
    def _(self, values, column, how, _) -> pd.DataFrame:
        selected = self._obj
        if how == "or":
            matches = selected[column].isin(values)
            if any(
                pd.api.types.is_scalar(value) and pd.isna(value) for value in values
            ):
                matches |= selected[column].isna()
            valid = selected[self._nr][matches].unique()
            selected = selected[selected[self._nr].isin(valid)]

        elif how == "and":
            for value in values:
                valid = selected[self._nr][
                    self._match(selected[column], value)
                ].unique()
                selected = selected[selected[self._nr].isin(valid)]
        return selected

    @_select_by_values.register(slice)
    def _(self, values, column, _, inclusive) -> pd.DataFrame:
        if not pd.api.types.is_numeric_dtype(self._obj[column]):
            raise TypeError("Can only use a slice selection on numerical columns.")

        start = values.start or -1e34
        stop = values.stop or 1e34

        selected = self._obj
        valid = selected[self._nr][
            selected[column].between(start, stop, inclusive)
        ].unique()
        selected = selected[selected[self._nr].isin(valid)]
        return selected

    @_requires_depth
    def slice_depth_interval(
        self,
        upper_boundary: float | int | xr.DataArray | str | Path = None,
        lower_boundary: float | int | xr.DataArray | str | Path = None,
        relative_to_vertical_reference: bool = False,
        update_layer_boundaries: bool = True,
        drop_missing: bool = True,
    ) -> pd.DataFrame:
        """
        Slice data based on given upper and lower boundaries. This returns a new object
        containing only the sliced data. You may use fixed boundaries or grids for spatially
        varying boundaries.

        Note on using grids as upper and/or lower boundaries: if you notice unexpected
        results do check the following:
        -   Your data and your boundary grid(s) are in the same coordinate reference system
        -   You have set `relative_to_vertical_reference` correctly according to the nature
            of your grid. If your grid is relative to a vertical reference plane (e.g. "NAP"),
            set this parameter to True. If your grid is relative to depth below the surface,
            set this parameter to False.

        Parameters
        ----------
        upper_boundary : float | int | xr.DataArray | str | Path, optional
            Every layer that starts above this is removed. If you are using an xarray
            DataArray (directly or through a file path), please set `relative_to_vertical_reference`
            according to the nature of your grid. The default is None.
        lower_boundary : float | int | xr.DataArray | str | Path, optional
            Every layer that starts below this is removed. If you are using an xarray
            DataArray (directly or through a file path), please set `relative_to_vertical_reference`
            according to the nature of your grid. The default is None.
        relative_to_vertical_reference : bool, optional
            If True, the slicing is done with respect to any kind of vertical reference
            plane (e.g. "NAP", "TAW"). If False, the slice is done with respect to depth
            below the surface. The default is False.
        update_layer_boundaries : bool, optional
            Only used when the data is layered, i.e. the data contains tops and bottoms for
            individual layers. If True, the layer boundaries in the sliced data are updated
            according to the upper and lower boundaries used with the slice. If False, the
            original layer boundaries are kept in the sliced object. The default is False.
        drop_missing : bool, optional
            If True, any data outside the horizontal bounds of the grid or any surveys that
            fall in cells with missing data are removed as well. This only applies when
            either or both of the upper and lower boundaries are given as xarray DataArrays.
            The default is True.

        Returns
        -------
        pd.DataFrame
            New DataFrame or GeoDataFrame containing only the data within the specified
            depth boundaries.

        Examples
        --------
        Usage depends on whether the slicing is done with respect to depth below the
        surface or to a vertical reference plane.

        For example, select layers in data that are between 2 and 3 meters below the
        surface:

        >>> sliced = data.gst.slice_depth_interval(2, 3)

        By default, the method updates the layer boundaries in sliced object according to
        the upper and lower boundaries. To suppress this behaviour use:

        >>> sliced = data.gst.slice_depth_interval(2, 3, update_layer_boundaries=False)

        Slicing can also be done with respect to a vertical reference plane like "NAP".
        For example, to select layers in boreholes that are between -3 and -5 m NAP, use:

        >>> sliced = data.gst.slice_depth_interval(-3, -5, relative_to_vertical_reference=True)

        You can also slice data based on spatially varying upper and lower boundaries by
        giving an xarray DataArray or file path to a raster file that serves as the upper
        and/or lower boundary. For example, if you have a grid representing the Holocene-
        Pleistocene boundary height in NAP and you want to select only data in the
        Holocene depth interval but below -2 m NAP you would use:

        >>> sliced = data.gst.slice_depth_interval(
        ...     upper_boundary=-2,
        ...     lower_boundary="holocene_pleistocene_boundary.geotiff",
        ...     relative_to_vertical_reference=True,
        ...     update_layer_boundaries=True,
        ... )

        """

        def boundaries_from_grid(
            obj_to_slice: pd.DataFrame,
            boundary: xr.DataArray,
            fill_value: float,
        ) -> np.ndarray:
            """
            Get the boundary values from the grid at the locations of the data to slice.
            """
            boundary = pd.Series(
                spatial.get_raster_values(
                    obj_to_slice[self._x], obj_to_slice[self._y], boundary
                ),
                index=obj_to_slice.index,
            )
            if drop_missing:
                obj_to_slice = obj_to_slice[boundary.notna()]
                boundary = boundary[boundary.notna()]
            else:
                boundary = boundary.fillna(fill_value)

            return obj_to_slice, boundary

        sliced = self._obj

        upper_fill_value = 1e34 if relative_to_vertical_reference else -1e34
        if upper_boundary is None:
            upper_boundary = upper_fill_value

        lower_fill_value = -1e34 if relative_to_vertical_reference else 1e34
        if lower_boundary is None:
            lower_boundary = lower_fill_value

        if isinstance(upper_boundary, xr.DataArray | str | Path):
            sliced, upper_boundary = boundaries_from_grid(
                sliced, upper_boundary, upper_fill_value
            )

        if isinstance(lower_boundary, xr.DataArray | str | Path):
            sliced, lower_boundary = boundaries_from_grid(
                sliced, lower_boundary, lower_fill_value
            )
            if isinstance(upper_boundary, pd.Series):
                # `boundaries_from_grid` may have dropped some rows, so we need to align
                # the upper boundary with the sliced DataFrame.
                upper_boundary = upper_boundary.loc[sliced.index]

        if relative_to_vertical_reference:
            upper_boundary = self._obj.loc[sliced.index, self._surface] - upper_boundary
            lower_boundary = self._obj.loc[sliced.index, self._surface] - lower_boundary

        if layered_selection := self._top and self._bottom:
            sliced = sliced[
                (sliced[self._bottom] > upper_boundary)
                & (sliced[self._top] < lower_boundary)
            ]
        else:
            sliced = sliced[
                sliced[self._bottom].between(upper_boundary, lower_boundary)
            ]

        # We do not update layer boundaries when slicing discrete data
        if update_layer_boundaries and layered_selection:
            if isinstance(upper_boundary, Iterable):
                upper_boundary = upper_boundary.loc[sliced.index]
            if isinstance(lower_boundary, Iterable):
                lower_boundary = lower_boundary.loc[sliced.index]

            sliced.loc[sliced[self._top] <= upper_boundary, self._top] = upper_boundary
            sliced.loc[sliced[self._bottom] >= lower_boundary, self._bottom] = (
                lower_boundary
            )

        return sliced

    def slice_by_values(
        self,
        column: str,
        values: int | float | str | Iterable | slice,
        invert: bool = False,
        inclusive: str = "both",
    ) -> pd.DataFrame:
        """
        Slice rows from data based on matching condition. E.g. only return rows with
        a certain lithology in the collection object.

        Parameters
        ----------
        column : str
            Name of column that contains categorical data to use when looking for
            values.
        values : int | float | str | Iterable | slice
            Value or array-like set of values to look for in the column. In case of numerical
            values, a slice can be used to slice a range of values, see example below.
        invert : bool, optional
            If True, invert the slicing action, so remove layers with selected values
            instead of keeping them. The default is False.
        inclusive : {"both", "neither", "left", "right"}, optional
            When a slice is used for selection to include boundaries or not. The
            default is "both".

        Returns
        -------
        pd.DataFrame
            New DataFrame containing only the data objects selected by this method.

        Examples
        --------
        Return only rows in data contain sand ("Z") as lithology:

        >>> sliced = data.gst.slice_by_values("lith", "Z")

        If you want all the rows that may contain everything but sand, use the "invert"
        option:

        >>> sliced = data.gst.slice_by_values("lith", "Z", invert=True)

        If you want to slice a range of numerical values, you can use a slice. For example,
        to return only rows where the cone resistance ("qc") is between 15 and 20 MPa:

        >>> sliced = data.gst.slice_by_values("qc", slice(15, 20))

        """
        sliced = self._slice_by_values(values, column, inclusive)

        if invert:
            exclude_indices = sliced.index
            sliced = self._obj.loc[~self._obj.index.isin(exclude_indices)]

        return sliced

    @singledispatchmethod
    def _slice_by_values(
        self, values: Any, column: str, inclusive: str
    ) -> pd.DataFrame:
        raise TypeError(f"Unsupported type of selection values: {type(values)}")

    @_slice_by_values.register(int | float | str)
    def _(self, values, column, _) -> pd.DataFrame:
        return self._obj[self._obj[column] == values]

    @_slice_by_values.register(set | list | np.ndarray | pd.Series)
    def _(self, values, column, _) -> pd.DataFrame:
        return self._obj[self._obj[column].isin(values)]

    @_slice_by_values.register(slice)
    def _(self, values, column, inclusive) -> pd.DataFrame:
        if not pd.api.types.is_numeric_dtype(self._obj[column]):
            raise TypeError("Can only use a slice selection on numerical columns.")

        start = values.start or -1e34
        stop = values.stop or 1e34
        return self._obj[self._obj[column].between(start, stop, inclusive)]

    def select_by_condition(self, condition: Any, invert: bool = False) -> pd.DataFrame:
        """
        Do a condition-based selection on the DataFrame or GeoDataFrame: return the rows
        in the data where the 'condition' evaluates to True, see examples below.

        Parameters
        ----------
        condition : list, pd.Series or array like
            Boolean array like object with locations at which the values will be
            preserved, dtype must be 'bool' and the length must correspond with the
            length of the data.
        invert : bool, optional
            If True, the selection is inverted so rows that evaluate to False will be
            returned. The default is False.

        Returns
        -------
        pd.DataFrame
            New DataFrame containing only the data selected by this method.

        Examples
        --------
        Select rows in data that contain a specific value:

        >>> selection = data.gst.select_by_condition(data["lith"] == "V")

        Or select rows in the data that contain a specific (part of) string or strings:

        >>> selection = data.gst.select_by_condition(data["column"].str.contains("foo|bar"))

        Or select rows in the data based on multiple conditions:

        >>> selection = data.gst.select_by_condition((data["column1"] > 2) & (data["column2] < 1))

        """
        if invert:
            selected = self._obj[~condition]
        else:
            selected = self._obj[condition]

        return selected

    def calculate_thickness(self) -> pd.Series:
        """
        Calculate the thickness of layers in the data. This method requires the presence
        of depth information in the data. See the `has_depth_columns` property for more
        information on what kind of depth columns are required.

        Returns
        -------
        pd.Series
            Series containing the thickness for each layer in the data.

        Raises
        ------
        MissingDepthError
            If the data has no bottom or top depth information.

        """
        if self._bottom is None and self._top is None:
            raise MissingDepthError(
                "'calculate_thickness' requires at least bottom information of layers"
            )

        if self.is_layered:
            thickness = (self._obj[self._top] - self._obj[self._bottom]).abs()
        else:
            thickness = self._obj[self._bottom].diff()

            thickness[self.first_row_survey] = self._obj[
                self._bottom
            ]  # Thickness of first layer is equal to depth of first layer data is discrete

        return thickness

    @_requires_depth
    def calculate_mid_depth(self, relative_to_reference: bool = False) -> pd.Series:
        """
        Calculate the mid depths of layers. In case of layered data this is the middle
        between the layer's top and bottom depth. In case of discrete data the method
        assumes that the depths of layers are bottom depths and the result is middle
        between consecutive layers.

        Parameters
        ----------
        relative_to_reference : bool, optional
            If True, mid depths are calculated relative to a reference depth (e.g. NAP).
            The default is False.

        Returns
        -------
        pd.Series
            Mid depth of each layer.

        Examples
        --------
        >>> result = df.survey.calculate_mid_depth()
        >>> result = df.survey.calculate_mid_depth(relative_to_reference=True)

        """
        thickness = self.calculate_thickness() / 2

        if relative_to_reference:
            df = self._get_depth_relative_to_surface()
            return df[self._bottom] + thickness

        return self._obj[self._bottom] - thickness

    @_requires_depth
    def calculate_gradient(self, column: str, use_mid_depth: bool = True) -> pd.Series:
        """
        Calculate the rate of change (i.e. "gradient") over depth of a value column per
        survey.

        The gradient is computed as the difference between consecutive rows of `column`,
        divided by the difference between the corresponding depths. The first row of each
        survey has no preceding row and is therefore set to 0.0.

        Parameters
        ----------
        column : str
            Name of the numeric column for which to calculate the gradient.
        use_mid_depth : bool, optional
            If True, the gradient is calculated over the mid depth of each interval. If
            False, the bottom depth of each interval is used. By default True.

        Returns
        -------
        pd.Series
            The gradient (change in `column` per unit of depth), with the same index as
            the original object.

        Raises
        ------
        TypeError
            If `column` is not of a numeric dtype.

        Notes
        -----
        This method assumes that the rows are sorted by survey and ascending depth.

        Examples
        --------
        >>> result = df.survey.calculate_gradient("value")
        >>> result = df.survey.calculate_gradient("value", use_mid_depth=False)

        """
        from pandas.api.types import is_numeric_dtype

        if not is_numeric_dtype(self._obj[column]):
            raise TypeError("Column must be numeric")

        depth = self.calculate_mid_depth() if use_mid_depth else self._obj[self._bottom]
        gradient = self._obj[column].diff() / depth.diff()
        gradient[self.first_row_survey] = 0.0
        return gradient

    @_requires_depth
    def get_cumulative_thickness(
        self, column: str, values: str | list[str] | slice
    ) -> pd.Series:
        """
        Get the cumulative thickness of layers where a column contains a specified search
        value or values, or falls within a specified range.

        Parameters
        ----------
        column : str
            Name of column that must contain the search value or values.
        values : str | List[str] | slice
            Search value or values in the column to find the cumulative thickness for. In
            case of numerical values, a slice can be used to specify a range of values to
            search for, see example below.

        Returns
        -------
        pd.Series
            Series containing the cumulative thickness for each survey "nr" in the data.

        Examples
        --------
        Get the cumulative thickness of the layers with lithology "K" in the column "lith"
        use:

        >>> thickness = data.gst.get_cumulative_thickness("lith", "K")

        Or get the cumulative thickness for multiple selection values. This calculates
        the cumulative thickness of the combined values:

        >>> thickness = data.gst.get_cumulative_thickness("lith", ["K", "Z"])

        In case of numerical values, a slice can be used to specify a range of values to
        search for. For example, to get the cumulative thickness of layers with a cone
        resistance ("qc") between 15 and 20 MPa:

        >>> thickness = data.gst.get_cumulative_thickness("qc", slice(15, 20))

        """
        selected_layers = self.slice_by_values(column, values)

        if "thickness" not in self._obj.columns:
            thickness = self.calculate_thickness()
            selected_layers["thickness"] = thickness.loc[selected_layers.index]

        grouped = selected_layers.groupby(self._nr, sort=False)
        thickness = grouped["thickness"].sum()
        return thickness

    @_requires_depth
    def get_layer_top(
        self,
        column: str,
        values: str | list[str] | slice,
        min_thickness: float = None,
        min_fraction: float = None,
    ) -> pd.Series:
        """
        Find the top depth in individual survey ids where a column in a Pandas DataFrame contains
        specified search value or values, or falls within a specified range.

        Parameters
        ----------
        column : str
            Name of the column to search for the specified value or values.
        values : int | float | str | list[str] | slice
            Value or values to search for in the specified column. If a slice is provided, the
            function will search for values within the specified range.
        min_thickness : float, optional
            Minimum thickness of the layer to consider. Layers thinner than this value will be
            ignored. The thickness of a layer is calculated as the difference uppermost top
            and the lowermost bottom of consecutive elements that meet the value criteria. If
            None, no minimum thickness is applied which returns the first encountered layer.
        min_fraction : float, optional
            Whether or not to allow for disturbing layers: layers that do not meet the value
            criteria in between. The minimum fraction is the minimal fraction of the 'min_thickness'
            that must meet the value criteria. If None, the entire layer must meet the criteria.
            Note that 'min_fraction' is only applied when 'min_thickness' is specified.

        Returns
        -------
        pd.DataFrame
            DataFrame containing the top depth of the layers that meet the specified criteria
            for each survey id.

        Raises
        ------
        ValueError
            - If the input DataFrame does not contain columns specifying depth intervals
            - If min_thickness is below zero
            - If min_fraction is not between 0 and 1

        """
        from geost.analysis.layers import get_layer_top

        return get_layer_top(self._obj, column, values, min_thickness, min_fraction)

    @_requires_depth
    def get_layer_base(
        self, column: str, values: str | list[str] | slice, min_thickness: float = None
    ) -> pd.Series:
        selection = self.slice_by_values(column, values)

        if "thickness" not in self._obj.columns:
            thickness = self.calculate_thickness()
            selection["thickness"] = thickness.loc[selection.index]

        if min_thickness is not None:
            selection = selection[selection["thickness"] >= min_thickness]

        grouped = selection.groupby(self._nr, sort=False)
        layer_base = grouped[self._bottom].last()
        return layer_base

    @singledispatchmethod
    def _get_discretization(
        self,
        discretization: int | float | list | np.ndarray | pd.DataFrame,
        relative_to_reference: bool,
    ) -> pd.DataFrame:
        """
        Helper method for `compute_discretized_fractions` to create DataFrame to discretize
        the data with.

        """
        raise TypeError("Datatype not supported for discretization.")

    @_get_discretization.register(int | float)
    def _(self, discretization: int | float, relative_to_reference: bool):
        if relative_to_reference:
            max_depth = self._obj[self._surface].max()
            min_depth = max_depth - self._obj[self._bottom].max()

            depths = np.arange(
                np.ceil(max_depth / discretization) * discretization,
                np.floor(min_depth / discretization) * discretization - discretization,
                -discretization,
            )
        else:
            depths = np.arange(
                discretization,
                self._obj[self._bottom].max() + discretization,
                discretization,
            )
        return self._get_discretization(depths, relative_to_reference)

    @_get_discretization.register(list | np.ndarray)
    def _(self, discretization: list | np.ndarray, relative_to_reference: bool):
        if relative_to_reference:
            discretization = np.sort(discretization)[::-1]  # Depth must increase down
            dz = np.abs(np.diff(discretization))
            tops = discretization[:-1]
            bottoms = discretization[1:]
        else:
            bottoms = np.sort(discretization)  # Depth must increase down
            dz = np.diff(bottoms, prepend=0)
            tops = bottoms - dz

        nr_, surface_, top_, bottom_ = self._nr, self._surface, self._top, self._bottom

        nz = np.arange(len(bottoms))
        surveys = self._obj[[nr_, surface_]].drop_duplicates()

        discretized = pd.DataFrame(
            {
                nr_: np.repeat(surveys[nr_], len(bottoms)),
                surface_: np.repeat(surveys[surface_], len(bottoms)),
                bottom_: np.tile(bottoms, len(surveys)),
                "nz": np.tile(nz, len(surveys)),
                "dz": np.tile(dz, len(surveys)),
            }
        )

        if self.is_layered:
            discretized.insert(2, top_, np.tile(tops, len(surveys)))

        return discretized

    @_get_discretization.register(pd.DataFrame)
    def _(self, discretization: pd.DataFrame, relative_to_reference: bool):
        columns = discretization.gst.positional_columns
        nr_, surface_, top_, bottom_ = (
            columns["nr"],
            columns["surface"],
            columns["top"],
            columns["depth"],
        )

        if bottom_ is None:
            raise MissingDepthError(
                "The discretization DataFrame is missing bottom depths of layers."
            )

        if relative_to_reference and surface_ is None and top_ is None:
            raise MissingDepthError(
                "The discretization DataFrame is missing surface information and top "
                "depth of layers while relative_to_reference is True. Cannot compute "
                "layer thickness."
            )

        discretization = discretization.copy()
        # Rename the columns for easy merge and if needed, calculate a surface difference
        discretization = discretization.rename(
            columns={nr_: self._nr, surface_: "surface_right"},
            errors="ignore",
        )

        depth = self._obj[[self._nr, self._surface]].drop_duplicates()
        depth = depth.merge(discretization, on=self._nr, how="right")

        # Avoid `LossySetItemError` Pandas due to unstable dtypes
        depth = depth.astype({bottom_: "float64"})
        if top_ is not None:
            depth = depth.astype({top_: "float64"})

        # If a surface is present we correct the discretization for the surface difference
        if not relative_to_reference and surface_ is not None:
            depth["surface_correction"] = depth[self._surface] - depth["surface_right"]
            depth[bottom_] += depth["surface_correction"]
            depth = depth[depth[bottom_] > 0]
            if top_ is not None:
                depth[top_] += depth["surface_correction"]
                depth.loc[depth.gst.first_row_survey, top_] = 0

        depth = depth.drop(columns="surface_right", errors="ignore")

        if relative_to_reference and top_ is None:
            # In this case we temporarily need absolute depth for calculating layer thickness
            depth = depth.gst._get_depth_relative_to_surface()
            depth["dz"] = depth.gst.calculate_thickness()
            depth = depth.gst._get_depth_relative_to_surface()
        else:
            depth["dz"] = depth.gst.calculate_thickness()

        return depth.reset_index(names="nz")  # Add layer numbers

    @_requires_depth
    def compute_discretized_fractions(
        self,
        column: str,
        discretization: float | int | list | np.ndarray | pd.DataFrame,
        bins: int | float | list | np.ndarray = None,
        bin_centers_as_columns: bool = False,
        relative_to_reference: bool = False,
    ) -> pd.DataFrame:
        """
        Calculate the fraction of each categorical value in the specified column within
        a given depth discretization. For discretizing continuous values, use the `bins`
        parameter to define the ranges.

        Parameters
        ----------
        column : str
            Name of the column containing the values to fractionate per discretized layer.
        discretization : float | int | list | np.ndarray | pd.DataFrame
            Definition of discretization layers. When a scalar is provided, it defines a
            uniform layer thickness. When a sequence is provided, it defines the specific
            layer boundaries. When a DataFrame is provided, a custom discretization per
            survey must be provided. Note that in the case of a DataFrame, the result only
            contains surveys which had corresponding discretization defined.
        bins : int | float | list | np.ndarray, optional
            Bin definition. A scalar creates two bins (larger than the scalar and smaller
            than or equal to the scalar), while a sequence defines internal bin edges and
            adds open-ended bins at both ends (unless bin_centers_as_columns is True).
        bin_centers_as_columns : bool, optional
            If True, use bin centers as output column labels rather than ranges. Will not
            add open-ended bins at both ends, by default False. Note, if bins is given as
            a single number or not given, this parameter will be ignored.
        relative_to_reference : bool, optional
            If True, interpret depths relative to the reference surface,
            by default False.

        Returns
        -------
        pd.DataFrame
            The discretization data with one column per bin containing the
            fraction of each layer in that bin.

        Examples
        --------
        Calculate lithology fractions in uniform 1-meter layers:

        >>> import geost
        >>> import pandas as pd
        >>> boreholes = pd.DataFrame(
        ...     {
        ...         "nr": ["A", "A", "B", "B"],
        ...         "surface": [0.2, 0.2, 0.3, 0.3],
        ...         "top": [0.0, 1.0, 0.0, 1.0],
        ...         "bottom": [1.0, 2.0, 1.0, 2.0],
        ...         "lith": ["K", "Z", "K", "V"],
        ...     }
        ... )
        >>> boreholes.gst.compute_discretized_fractions("lith", 1)
          nr  surface  top  bottom   dz    K    V    Z  total
        0  A      0.2  0.0     1.0  1.0  1.0  NaN  NaN    1.0
        1  A      0.2  1.0     2.0  1.0  NaN  NaN  1.0    1.0
        2  B      0.3  0.0     1.0  1.0  1.0  NaN  NaN    1.0
        3  B      0.3  1.0     2.0  1.0  NaN  1.0  NaN    1.0

        Supply explicit layer boundaries instead of a uniform thickness:

        >>> discretization = [0.5, 1.0, 2.0]
        >>> boreholes.gst.compute_discretized_fractions("lith", discretization)
           nr  surface  top  bottom   dz    K    V    Z  total
        0   A      0.2  0.0     0.5  0.5  1.0  NaN  NaN    1.0
        1   A      0.2  0.5     1.0  0.5  1.0  NaN  NaN    1.0
        2   A      0.2  1.0     2.0  1.0  NaN  NaN  1.0    1.0
        3   B      0.3  0.0     0.5  0.5  1.0  NaN  NaN    1.0
        4   B      0.3  0.5     1.0  0.5  1.0  NaN  NaN    1.0
        5   B      0.3  1.0     2.0  1.0  NaN  1.0  NaN    1.0

        For continuous values, use `bins` to calculate fractions per value range:

        >>> boreholes["value"] = [0.2, 0.8, 0.4, 0.9]
        >>> boreholes.gst.compute_discretized_fractions(
        ...     "value", discretization, bins=[0.33, 0.67]
        ... )
          nr  surface  top  bottom   dz  <=0.33  0.33-0.67  >0.67  total
        0  A      0.2  0.0     0.5  0.5     1.0        NaN    NaN    1.0
        1  A      0.2  0.5     1.0  0.5     1.0        NaN    NaN    1.0
        2  A      0.2  1.0     2.0  1.0     NaN        NaN    1.0    1.0
        3  B      0.3  0.0     0.5  0.5     NaN        1.0    NaN    1.0
        4  B      0.3  0.5     1.0  0.5     NaN        1.0    NaN    1.0
        5  B      0.3  1.0     2.0  1.0     NaN        NaN    1.0    1.0

        Interpret discretization boundaries relative to the reference surface with
        `relative_to_reference=True`:

        >>> boreholes.gst.compute_discretized_fractions(
        ...     "lith", [1, 0, -1], relative_to_reference=True
        ... )
          nr  surface  top  bottom  dz    K    V    Z  total
        0  A      0.2    1       0   1  0.2  NaN  NaN    0.2
        1  A      0.2    0      -1   1  0.8  NaN  0.2    1.0
        2  B      0.3    1       0   1  0.3  NaN  NaN    0.3
        3  B      0.3    0      -1   1  0.7  0.3  NaN    1.0

        You can also provide a `pandas.DataFrame` for survey-specific discretization
        boundaries. If the discretization contains surface information which differs from
        the surface levels of the surveys, the layer boundaries of the discretization will
        be adjusted accordingly and the result contains a `surface_correction` column. Without
        surface information in the discretization, the layer boundaries will be applied as-is.

        >>> discretization_df = pd.DataFrame(
        ...     {
        ...         "nr": ["A", "A", "A", "B", "B", "B", "B"],
        ...         "surface": [0.4, 0.4, 0.4, 0.2, 0.2, 0.2, 0.2],
        ...         "top": [0, 0.5, 1.0, 0, 0.5, 1.0, 2.0],
        ...         "bottom": [0.5, 1.0, 2.0, 0.5, 1.0, 2.0, 4.0],
        ...     }
        ... )
        >>> result = boreholes.gst.compute_discretized_fractions(
        ...     "lith", discretization_df
        ... )
        >>> result
          nr  surface  top  bottom  surface_correction   dz    K    V    Z  total
        0  A      0.2  0.0     0.3                -0.2  0.3  1.0  NaN  NaN    1.0
        1  A      0.2  0.3     0.8                -0.2  0.5  1.0  NaN  NaN    1.0
        2  A      0.2  0.8     1.8                -0.2  1.0  0.2  NaN  0.8    1.0
        3  B      0.3  0.0     0.6                 0.1  0.6  1.0  NaN  NaN    1.0
        4  B      0.3  0.6     1.1                 0.1  0.5  0.8  0.2  NaN    1.0
        5  B      0.3  1.1     2.1                 0.1  1.0  NaN  0.9  NaN    0.9

        """
        discretized = self._get_discretization(discretization, relative_to_reference)

        temp = self.merge_sorted(
            discretized,
            backfill=True,
            relative_to_reference=relative_to_reference,
            keep_surveys="inner",  # We can only compute fractions if we have discretization for a survey
        )

        if bins is not None:
            if isinstance(bins, (int, float)):
                labels = [f"<={bins}", f">{bins}"]
                bins = [-np.inf, bins, np.inf]
            elif isinstance(bins, (list, np.ndarray)):
                if bin_centers_as_columns:
                    labels = [
                        str((float(v2) + float(v1)) / 2)
                        for v1, v2 in itertools.pairwise(bins)
                    ]
                else:
                    labels = [f"{v1}-{v2}" for v1, v2 in itertools.pairwise(bins)]
                    labels = [f"<={bins[0]}", *labels, f">{bins[-1]}"]
                    bins = [-np.inf, *bins, np.inf]

            temp[column] = pd.cut(temp[column], bins=bins, labels=labels)

        temp["thickness"] = temp.gst.calculate_thickness()

        grouped = temp.groupby([self._nr, "nz", column])
        percentages = (
            (grouped["thickness"].sum() / grouped["dz"].first())
            .clip(None, 1)
            .unstack(level=column)
            .assign(total=lambda df: df.sum(axis=1))
            .reset_index()
        )
        # The clip above is used because when the discretization is given as a DataFrame,
        # depth is relative to NAP and there is a surface level difference, the thickness
        # of the first layer of surveys may exceed "dz". Then, fraction also exceeds 1
        # which is not possible. Debug `test_compute_discretized_fractions_layered_nap`
        # and check the variable "result" from the line below.
        #
        # result = borehole_data.gst.compute_discretized_fractions("lith", nap_df, relative_to_reference=True)
        #
        # The surface, top, bottom and dz of the first row in survey "B" may cause the fraction
        # to exceed 1 if the clip is not used. The clip does not affect other implementations.

        # Merge with discretization and only keep results with computed fractions
        discretized = discretized.merge(
            percentages, on=[self._nr, "nz"], how="right"
        ).drop(columns="nz", errors="ignore")

        return discretized

    @_requires_depth
    def aggregate_consecutive_layers(
        self,
        over: str | list[str],
        agg_funcs: dict | None = None,
        keep_original_index: bool = False,
    ) -> pd.DataFrame:
        """
        Aggregate consecutive layers in a DataFrame over columns that have the same value or
        values for consecutive rows. The column to use for aggregating layers is typically
        categorical data, such as lithology or soil type. Any other columns can be aggregated
        using the provided aggregation functions provided by `agg_funcs`.

        Parameters
        ----------
        over : str | list[str]
            Name or names of the column or columns to aggregate over (i.e., to check for
            consecutive identical values). Typically columns holding categorical data.
        agg_funcs : dict, optional
            Dictionary specifying the aggregation functions to apply to other columns when
            combining layers. Keys are column names, and values are aggregation functions.
            These can be e.g. names such as 'first', 'last', 'mean', etc. or actual functions
            such as np.sum, np.mean, etc.
        keep_original_index : bool, optional
            If True, the original index of the DataFrame is preserved in the resulting DataFrame.
            If False, the index is reset (recommended). The default is False.

        Returns
        -------
        pd.DataFrame
            New DataFrame with consecutive layers combined based on the specified column.

        Raises
        ------
        KeyError
            If the specified column does not exist in the DataFrame.

        Notes
        -----
        When you perform this function on discrete data such as CPT's, the result of the
        aggregation is layered data defined by top and bottom depths.

        Examples
        --------
        Say we have borehole data and we want to combine consecutive layers with the same
        lithology.

        >>> import geost
        >>> import pandas as pd
        >>> boreholes = pd.DataFrame(
        ...     {
        ...         "nr": ["A", "A", "A", "B", "B", "B"],
        ...         "surface": [0.2, 0.2, 0.2, 0.3, 0.3, 0.3],
        ...         "top": [0, 0.8, 1.2, 0, 1.0, 1.5],
        ...         "bottom": [0.8, 1.2, 2.0, 1.0, 1.5, 2.0],
        ...         "lith": ["K", "K", "Z", "K", "K", "K"],
        ...         "value": [10, 20, 30, 40, 50, 60],
        ...     }
        ... )
        >>> boreholes
          nr  surface  top  bottom lith  value
        0  A      0.2  0.0     0.8    K     10
        1  A      0.2  0.8     1.2    K     20
        2  A      0.2  1.2     2.0    Z     30
        3  B      0.3  0.0     1.0    K     40
        4  B      0.3  1.0     1.5    K     50
        5  B      0.3  1.5     2.0    K     60

        >>> result = boreholes.gst.aggregate_consecutive_layers('lith')
        >>> result
          nr  surface  top  bottom lith  value
        0  A      0.2  0.0     1.2    K     10
        1  A      0.2  1.2     2.0    Z     30
        2  B      0.3  0.0     2.0    K     40

        We can also use a custom aggregation function by providing the `agg_funcs` parameter.
        For example, to take the mean of the 'value' column for consecutive layers with the same lithology:

        >>> result = boreholes.gst.aggregate_consecutive_layers('lith', agg_funcs={'value': 'mean'})
        >>> result
          nr  surface  top  bottom lith  value
        0  A      0.2  0.0     1.2    K     15
        1  A      0.2  1.2     2.0    Z     30
        2  B      0.3  0.0     2.0    K     50

        We also offer the option to take a layer-thickness-weighted mean of 'value':

        >>> result = boreholes.gst.aggregate_consecutive_layers(
        ...     'lith', agg_funcs={'value': 'weighted_mean'}
        ... )
        >>> result
          nr  surface  top  bottom lith      value
        0  A      0.2  0.0     1.2    K  13.333333
        1  A      0.2  1.2     2.0    Z  30.000000
        2  B      0.3  0.0     2.0    K  47.500000

        """
        from geost.utils import grouped_dataframe

        _agg_funcs = {"weighted_mean": grouped_dataframe.weighted_mean}

        df = self._obj.copy()
        df["original_index"] = df.index
        df = df.reset_index(drop=True)

        if isinstance(over, str):
            over = [over]

        # Create unique group id for consecutive identical layers according to values
        # in the specified column and within the same survey.
        groups = (df[over] != df[over].shift()).any(axis=1).cumsum() + (
            df[self._nr] != df[self._nr].shift()
        ).cumsum()

        # Create aggregation dict, default is 'first' for every column except depth
        agg_dict = (
            {col: "first" if col != self._bottom else "last" for col in df.columns}
            | (agg_funcs or {}) # This overrides defaults if `agg_funcs` is given
        )  # fmt: skip

        # If one of the agg funcs needs weights, calculate them and update the func in
        # agg_dict with weighted funcs
        if add_weights := {k: v for k, v in agg_dict.items() if v in _agg_funcs}:
            weights = df.gst.calculate_thickness()
            for key, func in add_weights.items():
                func = _agg_funcs[func]
                agg_dict[key] = func(weights.to_numpy())

        result = df.groupby(groups).agg(agg_dict)

        if keep_original_index:
            result = result.set_index("original_index")
            result.index.name = df.index.name
        else:
            result = result.drop(columns="original_index").reset_index(drop=True)

        if not result.gst.is_layered:
            result = result.rename(columns={self._bottom: "bottom"})
            result["top"] = result["bottom"].shift()
            result = depth.reset_tops(result, nr=self._nr, top="top", bottom="bottom")

        return result

    @_requires_depth
    @_requires_xy
    def to_pyvista_cylinders(
        self,
        displayed_variables: str | list[str],
        radius: float = 1,
        n_sides: int = 8,
        vertical_factor: float = 1.0,
    ):
        """
        Create a Pyvista MultiBlock object of cylinder-shaped geometries to represent
        boreholes. Although cylinders are prettier when visualized, they are quite costly
        to render in large numbers. Consider using
        :meth:`~geost.base.LayeredData.to_pyvista_grid` instead for large datasets.

        Parameters
        ----------
        displayed_variables : str | List[str]
            Name or names of data columns to include for visualisation. Can be columns that
            contain an array of floats, ints and strings.
        radius : float, optional
            Radius of the cylinders in m in the MultiBlock. The default is 1.
        n_sides : int, optional
            Number of sides for the cylinder. The default is 8, which gives a good balance
            between visual quality and rendering performance. Increase for enhanced visual
            quality, decrease for better performance.
        vertical_factor : float, optional
            Factor to correct vertical scale. For example, when layer boundaries are given
            in cm, use 0.01 to convert to m. The default is 1.0, so no correction is applied.
            It is not recommended to use this for vertical exaggeration, use viewer functionality
            for that instead.

        Returns
        -------
        pyvista.MultiBlock
            A composite class holding the data which can be iterated over.

        """
        data = self._get_depth_relative_to_surface()
        displayed_variables = self._to_iterable(displayed_variables)

        vtk_object = export.borehole_to_multiblock(
            data,
            self.positional_columns,
            displayed_variables,
            radius,
            n_sides,
            vertical_factor,
        )

        return vtk_object

    @_requires_depth
    @_requires_xy
    def to_pyvista_grid(
        self,
        displayed_variables: str | list[str],
        radius: float = 1,
    ):
        """
        Create a PyVista UnstructuredGrid object of the data in this instance. This
        method is more efficient than :meth:`~geost.base.LayeredData.to_pyvista_cylinders`
        for large datasets, as it uses a grid representation instead of cylinders.

        Parameters
        ----------
        displayed_variables : str | list[str]
            Name or names of data columns to include for visualisation. Can be columns that
            contain an array of floats, ints and strings.
        radius : float
            The 'radius' of the voxels. This will determine the
            horizontal size of the voxels in the resulting unstructured grid.

        Returns
        -------
        pyvista.UnstructuredGrid
            A PyVista UnstructuredGrid object containing the data that can be used for
            3D visualisation in PyVista or other VTK viewers.

        """
        data = self._get_depth_relative_to_surface()
        displayed_variables = self._to_iterable(displayed_variables)

        vtk_object = export.layerdata_to_pyvista_unstructured(
            data, self.positional_columns, displayed_variables, radius=radius
        )

        return vtk_object

    @_requires_depth
    @_requires_xy
    def create_linestrings_3d(
        self,
        crs: str | int | CRS = None,
        x_end: str | None = None,
        y_end: str | None = None,
    ):
        """
        Helper method for export method "to_qgis3d" to create the necessary GeoDataFrame
        containing 3D Shapely objects and associated information.

        Parameters
        ----------
        crs : str | int | CRS
            EPSG of the target crs. Takes anything that can be interpreted by
            pyproj.crs.CRS.from_user_input().
        x_end : str | None
            Name of the column containing the x-coordinate of the bottom of layers. This
            applies to surveys that are inclined, where the bottom of the layers is not
            directly below the top. If None, it will be inferred from the top x-coordinate.
        y_end : str | None
            Name of the column containing the y-coordinate of the bottom of layers. This
            applies to surveys that are inclined, where the bottom of the layers is not
            directly below the top. If None, it will be inferred from the top y-coordinate.

        Returns
        -------
        gpd.GeoDataFrame
            GeoDataFrame with the 3D LineStrings of the layers and the associated
            information.

        """
        from shapely import linestrings

        data = self._get_depth_relative_to_surface()

        # Prepare top, bottom and corresponding x and y values for geometry creation.
        # Infer the top of layers from the bottom of layers if the top column is not present.
        if self._top is None:
            top = (
                data[self._bottom]
                .shift()
                .mask(self.first_row_survey, data[self._surface])
            )
            x_bot, y_bot = data[self._x], data[self._y]
            x_top = x_bot.shift().mask(self.first_row_survey, x_bot)
            y_top = y_bot.shift().mask(self.first_row_survey, y_bot)
        else:
            top = data[self._top]
            x_top, y_top = data[self._x], data[self._y]
            if x_end is not None and y_end is not None:
                x_bot, y_bot = data[x_end], data[y_end]
            else:
                x_bot = x_top.shift(-1).mask(self.last_row_survey, x_top)
                y_bot = y_top.shift(-1).mask(self.last_row_survey, y_top)

        begin = np.c_[x_top, y_top, top + 0.01]
        end = np.c_[x_bot, y_bot, data[self._bottom]]
        geometries = linestrings(np.stack((begin, end), axis=1))

        # Only return series of geometries
        return gpd.GeoSeries(geometries, index=self._obj.index, crs=crs)

    @_requires_depth
    @_requires_xy
    def to_geopackage_3d(
        self,
        outfile: str | Path,
        crs: str | int | CRS = None,
        x_end: str | None = None,
        y_end: str | None = None,
        **kwargs,
    ):
        """
        Write data to geopackage file containing a layer "locations" with point geometries
        and a layer "3dlines" with 3D line geometries. For example, this can be used for
        visualization and data inspection using QGIS's elevation profile tool.

        Parameters
        ----------
        outfile : str | Path
            Path to geopackage file to be written.
        crs : str | int | CRS
            EPSG of the target crs. Takes anything that can be interpreted by
            pyproj.crs.CRS.from_user_input().
        x_end : str | None, optional
            Column name for x-coordinates of bottom endpoints in inclined boreholes.
            The default is None.
        y_end : str | None, optional
            Column name for y-coordinates of bottom endpoints in inclined boreholes.
            The default is None.
        **kwargs
            geopandas.GeodataFrame.to_file kwargs. See relevant Geopandas documentation.

        """
        data = self._obj
        lines_3d = self.create_linestrings_3d(crs=crs, x_end=x_end, y_end=y_end)

        locations = data.drop_duplicates(subset=self._nr)
        locations = gpd.GeoDataFrame(
            locations,
            geometry=gpd.points_from_xy(locations[self._x], locations[self._y]),
            crs=crs,
        )

        data = gpd.GeoDataFrame(data=data, geometry=lines_3d, crs=crs)

        locations.to_file(outfile, layer="locations", driver="GPKG", **kwargs)
        data.to_file(outfile, layer="3dlines", driver="GPKG", **kwargs)

    @_requires_depth
    @_requires_xy
    def to_kingdom(
        self,
        outfile: str | Path,
        tdstart: int = 1,
        vw: float = 1500.0,
        vs: float = 1600.0,
    ):
        """
        Write data to 2 csv files: 1) interval data and 2) time-depth chart. These files
        can be imported in the Kingdom seismic interpretation software.

        Parameters
        ----------
        outfile : str | Path
            Path to csv file to be written.
        tdstart : int
            startindex for TDchart, default is 1
        vw : float
            sound velocity in water in m/s, default is 1500 m/s
        vs : float
            sound velocity in sediment in m/s, default is 1600 m/s

        """
        # 1. add columns needed in kingdom and write interval data
        kingdom_df = self._get_depth_relative_to_surface()

        if self._top is None:
            kingdom_df["top"] = (
                kingdom_df[self._bottom]
                .shift()
                .mask(self.first_row_survey, kingdom_df[self._surface])
            )

        # Add total depth NOTE: is the insert at idx 7 really necessary?
        kingdom_df.insert(
            7,
            "Total depth",
            (kingdom_df[self._surface] - kingdom_df[self._bottom])[
                self.last_row_survey
            ],
        )
        kingdom_df["Total depth"] = kingdom_df["Total depth"].bfill()

        # Rename bottom and top columns to Kingdom requirements
        kingdom_df = kingdom_df.rename(
            columns={"top": "Start depth", self._bottom: "End depth"}
        )
        kingdom_df.to_csv(outfile, index=False)

        # 2. create and write time-depth chart
        tdchart = self._obj[[self._nr, self._surface]]
        tdchart = tdchart.drop_duplicates()
        tdchart.insert(0, "id", range(tdstart, tdstart + len(tdchart)))

        # Add measured depth (predefined depths of 0 and 1 m below surface)
        tdchart = pd.concat(
            [
                tdchart.assign(MD=np.zeros(len(tdchart), dtype=np.int64)),
                tdchart.assign(MD=np.ones(len(tdchart), dtype=np.int64)),
            ]
        )
        # Add two-way travel time
        tdchart["TWT"] = (-tdchart[self._surface] / (vw / 2 / 1000)) + (
            tdchart["MD"] * 1 / (vs / 2 / 1000)
        )

        tdchart = tdchart.drop(self._surface, axis=1).sort_values(by=["id", "MD"])
        if not isinstance(outfile, Path):
            outfile = Path(outfile)
        tdchart.to_csv(
            outfile.parent.joinpath(f"{outfile.stem}_TDCHART{outfile.suffix}"),
            index=False,
        )

    def _merge_sorted(
        self, data: pd.DataFrame, other: pd.DataFrame, backfill: bool
    ) -> pd.DataFrame:
        """
        Merge logic for :meth:`~geost.accessor.GeostFrame.merge_sorted` for two DataFrames
        of survey data.

        """
        data = data.gst._get_depth_relative_to_surface()
        # Temporarily invert depth because merge_ordered merges in descending order
        # which inverts order of the original DataFrame
        data[self._bottom] *= -1
        other[self._bottom] *= -1

        result = pd.merge_ordered(
            data, other, on=[self._nr, self._bottom], suffixes=("", "_right")
        )

        # Reset depth to original
        result[self._bottom] *= -1

        grouped = result.groupby(self._nr)
        if backfill:
            result = pd.concat([result[self._nr], grouped.bfill()], axis=1)

        result[self._surface] = grouped[self._surface].transform("first")

        # If an ID is in "other" but not original data, we keep the original surface of the other
        if self._surface == (other_surface := other.gst._surface):
            result = result.fillna({self._surface: result[f"{self._surface}_right"]})
        else:
            result = result.fillna({self._surface: result[other_surface]})

        result = result.gst._get_depth_relative_to_surface()

        if self.is_layered:
            result = depth.reset_tops(
                result, nr=self._nr, top=self._top, bottom=self._bottom
            )

        return result

    @_requires_depth
    def merge_sorted(
        self,
        other: pd.DataFrame,
        keep_surveys: Literal["left", "right", "outer", "inner"] = "outer",
        backfill: bool = True,
        relative_to_reference: bool = False,
        drop_overlapping_columns: bool = False,
    ) -> pd.DataFrame:
        """
        Insert intervals from another DataFrame into the current DataFrame, sorted by
        survey and depth. Intervals from `other` are inserted at their corresponding
        depths and can split existing intervals at their top and bottom boundaries.
        Use ``backfill=True`` to propagate values from inserted intervals to preceding
        intervals within each survey, as shown in the examples below.

        Parameters
        ----------
        other : pd.DataFrame
            DataFrame containing intervals to insert into the current DataFrame.
        keep_surveys : Literal["left", "right", "outer", "inner"], optional
            Determines which surveys to keep when merging intervals. Can be "left", "right",
            "outer", or "inner". The default is "outer".
            - "left": Keep only surveys present in the current DataFrame.
            - "right": Keep only surveys present in the `other` DataFrame.
            - "outer": Keep all surveys from both DataFrames.
            - "inner": Keep only surveys present in both DataFrames.
        backfill : bool, optional
            If True, backfill missing values within each survey from inserted intervals
            to preceding intervals. The default is True.
        relative_to_reference : bool, optional
            If True, interpret the depths of the `other` DataFrame relative to a reference
            level such as "NAP". The default is False, in this case depths are interpreted
            as absolute depth.
        drop_overlapping_columns : bool, optional
            If True, drop columns from the `other` DataFrame that overlap with columns in the
            current DataFrame. The default is False, then overlapping columns are kept with
            the suffix "_right" in the result.

        Returns
        -------
        pd.DataFrame
            A new DataFrame containing the merged and depth-sorted data.

        Raises
        ------
        MissingDepthError
            If the `other` DataFrame has no bottom depths.
        ValueError
            If `keep_surveys` is not "left", "right", "outer" or "inner".

        Examples
        --------
        >>> import geost
        >>> import pandas as pd
        >>> boreholes = pd.DataFrame(
        ...     {
        ...         "nr": ["A", "A", "B", "B", "C", "C"],
        ...         "surface": [0.2, 0.2, 0.3, 0.3, 0.25, 0.25],
        ...         "top": [0, 0.8, 0, 1.0, 0, 0.4],
        ...         "bottom": [0.8, 1.2, 1.0, 1.5, 0.4, 0.8],
        ...         "lith": ["K", "K", "Z", "K", "K", "L"],
        ...     }
        ... )
        >>> boreholes
          nr  surface  top  bottom lith
        0  A     0.20  0.0     0.8    K
        1  A     0.20  0.8     1.2    K
        2  B     0.30  0.0     1.0    Z
        3  B     0.30  1.0     1.5    K
        4  C     0.25  0.0     0.4    K
        5  C     0.25  0.4     0.8    L

        >>> to_merge = pd.DataFrame(
        ...        {
        ...            "nr": ["A", "B", "D"],
        ...            "surface": [0.3, 0.4, 0.15],
        ...            "top": [0.0, 0.0, 0.0],
        ...            "bottom": [1.1, 2.0, 0.4],
        ...            "value": [15, 35, 45],
        ...        }
        ...    )
        >>> to_merge
          nr  surface  top  bottom  value
        0  A     0.30  0.0     1.1     15
        1  B     0.40  0.0     2.0     35
        2  D     0.15  0.0     0.4     45

        By default, all survey IDs are preserved from the left and right DataFrames (i.e.
        ``keep_surveys='outer'``).

        >>> result = boreholes.gst.merge_sorted(to_merge, backfill=True)
        >>> result
          nr  surface  top  bottom lith  surface_right  value
        0  A     0.20  0.0     0.8    K           0.30   15.0
        1  A     0.20  0.8     1.0    K           0.30   15.0
        2  A     0.20  1.0     1.2    K            NaN    NaN
        3  B     0.30  0.0     1.0    Z           0.40   35.0
        4  B     0.30  1.0     1.5    K           0.40   35.0
        5  B     0.30  1.5     1.9  NaN           0.40   35.0
        6  C     0.25  0.0     0.4    K            NaN    NaN
        7  C     0.25  0.4     0.8    L            NaN    NaN
        8  D     0.15  0.0     0.4  NaN           0.15   45.0

        >>> result = boreholes.gst.merge_sorted(to_merge, backfill=False)
        >>> result
          nr  surface  top  bottom lith  surface_right  value
        0  A     0.20  0.0     0.8    K            NaN    NaN
        1  A     0.20  0.8     1.0  NaN           0.30   15.0
        2  A     0.20  1.0     1.2    K            NaN    NaN
        3  B     0.30  0.0     1.0    Z            NaN    NaN
        4  B     0.30  1.0     1.5    K            NaN    NaN
        5  B     0.30  1.5     1.9  NaN           0.40   35.0
        6  C     0.25  0.0     0.4    K            NaN    NaN
        7  C     0.25  0.4     0.8    L            NaN    NaN
        8  D     0.15  0.0     0.4  NaN           0.15   45.0

        If you only want to keep surveys that are present in both DataFrames and drop the
        overlapping columns, use ``keep_surveys='inner'`` and ``drop_overlapping_columns=True``.

        >>> result = boreholes.gst.merge_sorted(
        ...     to_merge, keep_surveys="inner", drop_overlapping_columns=True
        ... )
        >>> result
          nr  surface  top  bottom lith  value
        0  A      0.2  0.0     0.8    K   15.0
        1  A      0.2  0.8     1.0    K   15.0
        2  A      0.2  1.0     1.2    K    NaN
        3  B      0.3  0.0     1.0    Z   35.0
        4  B      0.3  1.0     1.5    K   35.0
        5  B      0.3  1.5     1.9  NaN   35.0

        """
        if other.gst._bottom is None:
            raise MissingDepthError(
                "The other DataFrame is missing bottom depths of layers."
            )

        if relative_to_reference:
            other = other.copy()
        else:
            other = other.gst._get_depth_relative_to_surface()

        other = other.rename(
            columns={other.gst._nr: self._nr, other.gst._bottom: self._bottom},
        )  # Make sure the 'nr' and 'bottom' match so we can merge correctly

        if (top_other := other.gst._top) is not None:
            other = other.drop(
                columns=top_other
            )  # We don't need the other top for the merge because we recalculate it from the new data

        if keep_surveys == "outer":
            data = self._obj
        elif keep_surveys == "inner":
            data = self.select_by_values(self._nr, other[self._nr].unique())
            other = other.gst.select_by_values(self._nr, data[self._nr].unique())
        elif keep_surveys == "left":
            data = self._obj
            other = other.gst.select_by_values(self._nr, data[self._nr].unique())
        elif keep_surveys == "right":
            data = self.select_by_values(self._nr, other[self._nr].unique())
        else:
            raise ValueError(
                f"Invalid value for keep_surveys: {keep_surveys}, use 'outer', 'inner', "
                "'left', or 'right'"
            )

        result = self._merge_sorted(data, other, backfill)

        if drop_overlapping_columns:
            result = result.drop(
                columns=result.columns[result.columns.str.endswith("_right")]
            )

        return result

    @_requires_depth
    @_requires_xy
    def add_model_data(
        self,
        model: xr.Dataset | xr.DataArray,
        *,
        data_vars: str | list[str] = None,
        aggregate_vars: dict[str, str] = None,
        suffix: str = None,
    ) -> pd.DataFrame:
        """
        Add information from one or more variables from a voxelmodel or layermodel as columns.

        For each survey, this determines the vertical model stack at the survey's location
        and identifies the layer boundaries within that stack based on changes in the selected
        model variables. Survey intervals are split at these model layer boundaries, and the
        corresponding model information is backfilled to the resulting intervals. The resulting
        data are sorted by depth. This is illustrated in the example below.

        .. code-block:: text

            Survey data:
               nr  top  bottom lith
            0   A  0.0    10.0    Z

            Layer boundaries derived from the model data for "variable" at the location of the
            survey:
               top  bottom  variable
            0  0.0     8.0         1
            1  8.0    11.0         2

            Result:
               nr  top  bottom lith  variable
            0   A  0.0     8.0    Z       1.0
            1   A  8.0    10.0    Z       2.0

        Parameters
        ----------
        model : xr.Dataset | xr.DataArray
            Xarray Dataset or DataArray containing the model data.
        data_vars : str | list[str], optional
            Variable or variables from the model to add. These variables are used to determine
            the layer boundaries. A layer boundary is defined where the value of a variable
            changes with depth; consecutive equal values are considered part of the same layer.
            If multiple variables are given, they are treated jointly when determining the
            layer boundaries. If None, all model variables are added and jointly considered
            for determining the layer boundaries.
        aggregate_vars : dict[str, str], optional
            Optional dictionary specifying how to aggregate additional model variables, not
            given in `data_vars`, over the layers derived from `data_vars`. The keys are the
            model variable names and the values are the aggregation functions (e.g., `"mean"`
            or `"sum"`).
        suffix : str, optional
            Suffix to append to the added model variable columns to avoid name conflicts with
            existing columns in the survey data. If None, no suffix is added. In case of a name
            conflict, the existing column is overwritten.

        Returns
        -------
        pd.DataFrame
            New DataFrame containing the added information from the model.

        Examples
        --------
        Add all model variables to the DataFrame.

        >>> result = dataframe.gst.add_model_data(model)

        To add specific model variables to the DataFrame, use the `data_vars` parameter.

        >>> result = dataframe.gst.add_model_data(model, data_vars="variable") # This treats consecutive values in "variable" as a layer
        >>> result = dataframe.gst.add_model_data(
        ...     model, data_vars=["variable1", "variable2"] # This treats jointly consecutive values in "variable1" and "variable2" as layers
        ... )

        To add specific model variables and aggregate additional ones over the derived layers,
        use the `aggregate_vars` parameter.

        >>> result = dataframe.gst.add_model_data(
        ...     model, data_vars="variable", aggregate_vars={"other_variable": "mean"}
        ... )

        """
        from geost.analysis.combine import add_model_data
        from geost.models._core import ModelType

        if model.gst.model_type == ModelType.LAYER and data_vars is None:
            data_vars = [model.gst.z_dim]

        return add_model_data(
            self._obj,
            model,
            data_vars=data_vars,
            aggregate_vars=aggregate_vars,
            suffix=suffix,
            nr_=self._nr,
            surface_=self._surface,
            bottom_=self._bottom,
        )

    @_requires_depth
    def segmentize_by_gradient(
        self, column: str, threshold: float, use_mid_depth: bool = True
    ) -> pd.Series:
        """
        Segmentize the data based on gradient changes in a column. A segment is made up of
        consecutive rows where the gradient of ``column`` is below a specified ``threshold``
        and a new segment begins when the threshold is exceeded. Each segment gets a unique
        number.

        Parameters
        ----------
        column : str
            Column to determine the segments from.
        threshold : float
            Minimum gradient change to create a new segment.
        use_mid_depth : bool, optional
            Use mid depth for gradient calculation. The default is True.

        Returns
        -------
        pd.Series
            Series with segment numbers which can be added as a column to the DataFrame.

        Examples
        --------
        Suppose we have a DataFrame with a "resistance" in MPa for each layer. We want to
        create segments of consecutive rows where the resistance does not change more than
        0.5 MPa per meters. First, we calculate the gradient of the "resistance" column so
        we can use this to inspect the result of ``segmentize_by_gradient``:

        >>> import geost
        >>> df = geost.pandas_dataframe(
        ...     {
        ...         "nr": ["A", "A", "A", "A", "A", "B", "B", "B", "B", "B"],
        ...         "surface": [0.2, 0.2, 0.2, 0.2, 0.2, 0.3, 0.3, 0.3, 0.3, 0.3],
        ...         "top": [0.0, 0.8, 1.5, 2.5, 3.7, 0.0, 0.6, 1.2, 2.5, 3.1],
        ...         "bottom": [0.8, 1.5, 2.5, 3.7, 4.2, 0.6, 1.2, 2.5, 3.1, 3.9],
        ...         "resistance": [0.25, 0.95, 0.19, 0.18, 0.35, 0.23, 0.67, 0.12, 0.9, 0.86],
        ...     }
        ... )
        >>> df["gradient"] = df.gst.calculate_gradient("resistance")
        >>> df
          nr  surface  top  bottom  resistance  gradient
        0  A      0.2  0.0     0.8        0.25  0.000000
        1  A      0.2  0.8     1.5        0.95  0.933333
        2  A      0.2  1.5     2.5        0.19 -0.894118
        3  A      0.2  2.5     3.7        0.18 -0.009091
        4  A      0.2  3.7     4.2        0.35  0.200000
        5  B      0.3  0.0     0.6        0.23  0.000000
        6  B      0.3  0.6     1.2        0.67  0.733333
        7  B      0.3  1.2     2.5        0.12 -0.578947
        8  B      0.3  2.5     3.1        0.90  0.821053
        9  B      0.3  3.1     3.9        0.86 -0.057143

        We can create the segment column with the threshold 0.5 and add it as a column to
        the DataFrame:

        >>> df["segment"] = df.gst.segmentize_by_gradient("resistance", 0.5)
        >>> df
          nr  surface  top  bottom  resistance  gradient  segment
        0  A      0.2  0.0     0.8        0.25  0.000000        1
        1  A      0.2  0.8     1.5        0.95  0.933333        2
        2  A      0.2  1.5     2.5        0.19 -0.894118        3
        3  A      0.2  2.5     3.7        0.18 -0.009091        3
        4  A      0.2  3.7     4.2        0.35  0.200000        3
        5  B      0.3  0.0     0.6        0.23  0.000000        4
        6  B      0.3  0.6     1.2        0.67  0.733333        5
        7  B      0.3  1.2     2.5        0.12 -0.578947        6
        8  B      0.3  2.5     3.1        0.90  0.821053        7
        9  B      0.3  3.1     3.9        0.86 -0.057143        7

        """
        gradient = self.calculate_gradient(column, use_mid_depth)
        return ((gradient.abs() > threshold) | self.first_row_survey).cumsum()
