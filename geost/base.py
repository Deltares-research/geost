from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterable, Literal

import geopandas as gpd
import pandas as pd
from pyproj import CRS

import geost
from geost import config, data, utils
from geost._warnings import AlignmentWarning
from geost.abstract_classes import AbstractBase
from geost.exceptions import MissingSurveyIDError
from geost.validation.method_checks import (
    _requires_depth,
    _requires_geometry,
    _requires_surface,
    _requires_xy,
)

if TYPE_CHECKING:
    import numpy as np
    import xarray as xr
    from shapely.geometry.base import BaseGeometry


type Coordinate = int | float
type GeometryType = BaseGeometry | list[BaseGeometry]


class Collection(AbstractBase):
    """
    A `Collection` is GeoST's data container for any kind of subsurface data. It keeps
    survey data in a "header" and "data" table and ensures that they remain aligned when
    applying methods.

    - The header is a `GeoDataFrame` that contains one row per survey (e.g. borehole, CPT,
    etc.) with metadata about the survey and spatial information.
    - The data is a `DataFrame` that contains the logged information for all surveys, with
    one row per logged layer in the survey.

    Parameters
    ----------
    data : :class:`pd.DataFrame` or dict, optional
        Data table containing the logged information for all surveys, with one row per
        logged layer in the survey. A dict is converted to a DataFrame. If not given, an
        empty DataFrame is set. The default is None.
    header : :class:`gpd.GeoDataFrame` or dict, optional
        Header containing one row per survey with metadata and spatial information. If not
        given, the header will automatically be set from the data by dropping duplicates in
        the column identifying the survey (e.g. "nr") and keeping the first row for each
        survey. A dict is converted to a GeoDataFrame. The default is None.
    vertical_reference : str | int | CRS, optional
        Vertical datum represented by an instance of pyproj.crs.CRS or anything that can be
        interpreted by pyproj.crs.CRS.from_user_input(). This is used to keep track of the
        vertical reference of the surface levels in the collection, which is important for
        any method that involves vertical reference transformations. The default is 5709.
    metadata : dict[str, Any], optional
        Metadata associated with the collection. The default is an empty dictionary.
    """

    def __init__(
        self,
        data: pd.DataFrame | dict[str, Any] = None,
        *,
        header: gpd.GeoDataFrame | dict[str, Any] = None,
        vertical_datum: str | int | CRS = None,
        metadata: dict[str, Any] = None,
    ):
        if isinstance(data, dict):
            data = pd.DataFrame(data)
        if isinstance(header, dict):
            header = gpd.GeoDataFrame(header)

        if data is None or data.empty:
            if header is not None and not header.empty:
                raise ValueError(
                    "Header was provided but data is None. A header cannot exist "
                    "without a corresponding data table."
                )
            data = pd.DataFrame()
            header = gpd.GeoDataFrame()
            survey_id_col = None

        # data is not None in both conditions below, otherwise header and data are always empty
        elif header is None or header.empty:
            warnings.warn("Header is None, setting the header from the given data.")
            header = data.gst.to_header()
            survey_id_col = data.gst._nr
        else:
            header, data = self._check_positional_columns_alignment(header, data)
            survey_id_col = data.gst._nr

        self._nr = survey_id_col
        self.header = header
        self.data = data
        self.metadata = metadata or {}

        self._vertical_datum = (
            CRS.from_user_input(vertical_datum) if vertical_datum else None
        )

    @staticmethod
    def _check_positional_columns_alignment(
        header: gpd.GeoDataFrame, data: pd.DataFrame
    ) -> tuple[gpd.GeoDataFrame, pd.DataFrame]:
        """
        Helper method for the ``Collection`` constructor to perform a two-way check for
        alignment between positional column names of a given ``header`` and ``data`` table.
        Column names that don't match are renamed in the header.

        """
        columns_need_alignment = ["nr", "surface", "end", "x", "y"]
        try:
            header_cols: dict = header.gst.positional_columns
        except MissingSurveyIDError as e:
            raise MissingSurveyIDError(
                "Header table must contain a column identifying the survey IDs."
            ) from e

        try:
            data_cols: dict = data.gst.positional_columns
        except MissingSurveyIDError as e:
            raise MissingSurveyIDError(
                "Data table must contain a column identifying the survey IDs."
            ) from e

        to_rename = {}
        for col in columns_need_alignment:
            header_name = header_cols[col]
            data_name = data_cols[col]
            if header_name is None or data_name is None:
                continue
            if header_name != data_name:
                to_rename[header_name] = data_name

        if to_rename:
            warnings.warn(
                f"Header and data positional columns did not match. Renamed columns in header: {to_rename}"
            )
            header = header.rename(columns=to_rename)

        return header, data

    def __eq__(self, other):
        # If other is not a Collection, return False
        if not isinstance(other, Collection):
            return False

        # If other has different crs, vertical datum, or metadata, return False
        if (
            self.crs != other.crs
            or self.vertical_datum != other.vertical_datum
            or self.metadata != other.metadata
        ):
            return False

        # If other has different header or data structure, return False
        if (
            self.header.shape[1] != other.header.shape[1]
            or self.data.shape[1] != other.data.shape[1]
        ):
            return False

        # If other has different header or data columns, return False
        if not self.header.columns.isin(other.header.columns).all():
            return False
        if not self.data.columns.isin(other.data.columns).all():
            return False

        # If other has different header or data content, return False
        if not self.header.loc[:, other.header.columns].equals(other.header):
            return False
        if not self.data.loc[:, other.data.columns].equals(other.data):
            return False

        return True

    def __repr__(self):
        positional_columns = self._format_positional_columns()
        data_columns = self._format_data_columns()
        structure_str = (
            f"<geost.{self.__class__.__name__}>\n"
            f"  header (rows, columns) : {self.header.shape}\n"
            f"  data (rows, columns)   : {self.data.shape}\n"
        )
        columns_str = (
            (
                "Positional columns:\n"
                f"{'\n'.join(positional_columns)}\n"
                "Data columns:\n"
                f"{'\n'.join(data_columns)}\n"
            )
            if positional_columns and data_columns
            else ("Positional columns:\n  <empty>\nData columns:\n  <empty>\n")
        )
        metadata_str = (
            f"crs: {self.crs.name if self.crs else None}\n"
            f"vertical datum: {self.vertical_datum.name if self.vertical_datum else None}\n"
        )
        repr_ = f"{structure_str}{columns_str}{metadata_str}"
        return repr_

    def _format_positional_columns(self) -> list:  # pragma: no cover
        """
        Helper to create formatted positional columns for the Collection repr, showing
        the column name, if they appear in header and/or data and the data type.

        """
        rows = []
        for col in self.positional_columns.values():
            if col is None:
                continue
            in_header = col in self.header.columns
            in_data = col in self.data.columns
            if in_header and in_data:
                loc = "(header, data)"
            elif in_header:
                loc = "(header)"
            elif in_data:
                loc = "(data)"
            dtype = self.data[col].dtype if in_data else self.header[col].dtype
            rows.append((col, loc, str(dtype)))

        if not rows:
            return []

        name_width = max(len(r[0]) for r in rows)
        lines = [f"  {n:<{name_width}} {lo} {d}" for n, lo, d in rows]
        return lines

    def _format_data_columns(self) -> list:  # pragma: no cover
        """
        Helper to create formatted data columns for the Collection repr, showing the column
        name, if they appear in header or data and the data type.

        """
        positional_columns = {
            v for v in self.positional_columns.values() if v is not None
        }
        rows = []
        for col in self.header.columns:
            if col in positional_columns:
                continue
            rows.append((col, "(header)", str(self.header[col].dtype)))

        for col in self.data.columns:
            if col in positional_columns:
                continue
            rows.append((col, "(data)", str(self.data[col].dtype)))

        if not rows:
            return []

        name_width = max(len(r[0]) for r in rows)
        lines = [f"  {n:<{name_width}} {lo} {d}" for n, lo, d in rows]

        if len(lines) > 9:
            lines = lines[:4] + ["  ..."] + lines[-4:]

        return lines

    def __len__(self):
        return len(self.header)

    @property
    def header(self) -> gpd.GeoDataFrame:
        """
        The collection's header.
        """
        return self._header

    @property
    def data(self) -> pd.DataFrame:
        """
        The collection's data.
        """
        return self._data

    @property
    def metadata(self):
        """
        Metadata attached to the collection. Metadata is a dictionary and can be
        freely modified by the user to store additional information.
        """
        return self._metadata

    @property
    def positional_columns(self) -> dict:
        """
        Return a dictionary which columns are used in the header and data tables.

        """
        try:
            header_cols = self.header.gst.positional_columns
            data_cols = self.data.gst.positional_columns
        except MissingSurveyIDError:
            return {}
        return {
            k: data_cols[k] if data_cols[k] is not None else header_cols[k]
            for k in data_cols
        }

    @property
    def n_points(self):
        """
        Number of objects in the collection.
        """
        return len(self)

    @property
    def attrs(self):
        """
        Return a dictionary of all attributes related to the collection. This property is
        used for storing GeoST specific attributes in export formats that support additional
        attributes (parquet, csv, geopackage). Attributes are:

        - "header_columns": List of column names in the header table.
        - "data_columns": List of column names in the data table.
        - "crs": Coordinate reference system of the collection.
        - "vertical_datum": Vertical datum of the collection.
        - "metadata": Metadata dictionary attached to the collection.
        """
        self._attrs = {
            "geost": {
                "header_columns": list(self.header.columns),
                "data_columns": list(self.data.columns),
                "crs": self.crs.to_string() if self.crs is not None else None,
                "vertical_datum": self.vertical_datum.to_string()
                if self.vertical_datum is not None
                else None,
                "metadata": self.metadata,
            }
        }
        return self._attrs

    @property
    def empty(self):
        return self.header.empty and self.data.empty

    @property
    def crs(self):
        """
        Coordinate reference system represented by an instance of pyproj.crs.CRS.
        """
        return self.header.crs if self.header_has_geometry else None

    @property
    def vertical_datum(self):
        """
        Vertical datum represented by an instance of pyproj.crs.CRS.
        """
        return self._vertical_datum

    @property
    def header_has_geometry(self):
        return self.header._geometry_column_name is not None

    @property
    def header_to_data_index(self):
        """
        Returns a pandas Series that maps the range index of surveys in the data table
        to the index of the header table.

        Returns
        -------
        pd.Series
            A pandas Series where the index corresponds to the header table's index and
            the values are pandas RangeIndex objects that map to the corresponding rows
            in the data table for each survey.
        """
        first_row_survey = self.data.gst.first_row_survey
        last_row_survey = self.data.gst.last_row_survey
        first_idx = first_row_survey.index[first_row_survey]
        last_idx = last_row_survey.index[last_row_survey]

        # Note directly creating pd.RangeIndex objects would be better, but makes it slow
        # for large datasets...
        ranges = [(s, e + 1) for s, e in zip(first_idx, last_idx)]

        return pd.Series(data=ranges, index=self.header.index)

    @header.setter
    def header(self, header: gpd.GeoDataFrame | pd.DataFrame):
        """
        Sets a new header, ensures it will be a ``GeoDataFrame`` and performs an alignment
        check with the data table.

        """
        self.set_header(header)  # This ensures header will always be a GeoDataFrame

    def set_header(self, header: pd.DataFrame | gpd.GeoDataFrame):
        if not isinstance(header, gpd.GeoDataFrame):
            header = gpd.GeoDataFrame(header)

        if not header.empty and header._geometry_column_name is None:
            warnings.warn(
                "Setting the header without an active geometry column. Spatial methods "
                "will not work. Use collection.set_geometry to set an active geometry "
                "column."
            )

        self._header = header

        if hasattr(self, "_data"):
            in_both, only_in_header, only_in_data = self._check_alignment()
            if only_in_header or only_in_data:
                if config.validation.AUTO_ALIGN:
                    self._synchronize_tables(
                        "header", in_both, only_in_header, only_in_data
                    )
                else:
                    self._warn_misaligned_tables(only_in_header, only_in_data)

    @data.setter
    def data(self, data: gpd.GeoDataFrame | pd.DataFrame):
        """
        Sets a new data table and performs an alignment check with the data table.

        """
        if not data.empty and not config.validation.SKIP:
            data = data.gst.validate()

        self._data = data

        if hasattr(self, "_header"):
            in_both, only_in_header, only_in_data = self._check_alignment()
            if only_in_header or only_in_data:
                if config.validation.AUTO_ALIGN:
                    self._synchronize_tables(
                        "data", in_both, only_in_header, only_in_data
                    )
                else:
                    self._warn_misaligned_tables(only_in_header, only_in_data)

    @metadata.setter
    def metadata(self, metadata: dict[str, Any] | None):
        if metadata is None:
            self._metadata = {}
        elif isinstance(metadata, dict):
            self._metadata = metadata
        else:
            raise TypeError("metadata must be a dictionary or None")

    def _check_alignment(self) -> tuple[list[str], list[str], list[str]]:
        """
        Two-way check to warn of any misalignment between the header and data
        attributes. Two way, i.e. if header includes more objects than in the data and
        if the data includes more unique objects that listed in the header.

        This check is performed everytime the object is instantiated AND if any change
        is made to either the header or data attributes (see their respective setters).

        """
        if not self.header.empty:
            nrs_in_header = set(self.header[self._nr])
        else:
            nrs_in_header = set()

        if not self.data.empty:
            nrs_in_data = set(self.data[self._nr].unique())
        else:
            nrs_in_data = set()

        in_both = sorted(nrs_in_header & nrs_in_data)
        only_in_header = sorted(nrs_in_header - nrs_in_data)
        only_in_data = sorted(nrs_in_data - nrs_in_header)

        return in_both, only_in_header, only_in_data

    def _warn_misaligned_tables(
        self, only_in_header: list[Any], only_in_data: list[Any]
    ) -> None:
        """
        Standard warning which is raised when the header and data are misaligned in present
        surveys but ``config.validation.AUTO_ALIGN is False``.

        Parameters
        ----------
        only_in_header : list[Any]
            List of survey IDs which occur only in the header.
        only_in_data : list[Any]
            List of survey IDs which occur only in the data.

        """
        warnings.warn(
            "Misaligned header and data tables but `geost.config.validation.AUTO_ALIGN` "
            "is False. Consider running the method `synchronize_tables` to make "
            "sure alignment between the header and data tables.\n"
            f"{only_in_header=},\n{only_in_data=}",
            category=AlignmentWarning,
        )

    def _warn_remove_header_entries(self, only_in_header: list[Any]) -> None:
        """
        Standard warning for entries that will be removed from the header when synchronizing
        tables in case of misalignment between the header and data.

        Parameters
        ----------
        only_in_header : list[Any]
            Survey IDs which will be removed from the header.

        """
        only_in_header = (
            only_in_header
            if len(only_in_header) <= 6
            else only_in_header[:3] + ["..."] + only_in_header[-3:]
        )
        warnings.warn(
            "Header table contains entries not present in the data. "
            f"Removing entries {only_in_header} from the header.",
            category=AlignmentWarning,
        )

    def _synchronize_tables(
        self,
        how: str,
        in_both: list[Any],
        only_in_header: list[Any],
        only_in_data: list[Any],
    ) -> None:
        """
        Helper to synchronize the header and data tables after the two-way alignment check
        ``_check_alignment``.

        Parameters
        ----------
        how : str
            Method to perform synchronization by, one of "inner", "header" or "data". See
            documentation ``GeostFrame.synchronize_tables``
        in_both : list[Any]
            List of survey IDs which occur in both the header and data table.
        only_in_header : list[Any]
            List of survey IDs which occur only in the header.
        only_in_data : list[Any]
            List of survey IDs which occur only in the data.

        Raises
        ------
        ValueError
            In case of an invalid value for ``how``.

        """
        if how == "inner" or how == "header":
            if how == "header":
                self._warn_remove_header_entries(only_in_header)
            self._header = self.header.gst.select_by_values(self._nr, in_both)
            self._data = self.data.gst.select_by_values(self._nr, in_both)
        elif how == "data":
            crs = self.header.crs if self.header_has_geometry else None
            if only_in_data:
                warnings.warn(
                    "Data table contains entries not present in the header. "
                    "Adding missing entries to the header.",
                    category=AlignmentWarning,
                )
                missing_header = self.data.gst.select_by_values(
                    self._nr, only_in_data
                ).gst.to_header(include_columns=self.header.columns, crs=crs)
            else:
                missing_header = gpd.GeoDataFrame(columns=self.header.columns, crs=crs)

            header = pd.concat([self.header, missing_header], ignore_index=True)

            if only_in_header:
                self._warn_remove_header_entries(only_in_header)
                header = header.loc[~header[self._nr].isin(only_in_header)]

            self._header = gpd.GeoDataFrame(
                header.sort_values(by=self._nr, ignore_index=True)
            )
        else:
            raise ValueError(
                "Invalid value for 'how'. Choose one of: 'inner', 'data', 'header'."
            )

    def synchronize_tables(
        self, how: Literal["inner", "header", "data"] = "inner"
    ) -> None:
        """
        Synchronize the header and data tables in case of misalignment in the surveys present
        in both.

        Parameters
        ----------
        how : str, optional
            Method to synchronize the tables, the default is "inner". Can be one of:
            - "inner" to keep only matching surveys in both tables
            - "header" produces the same result as "inner" but raises a warning for surveys
            which can't be kept in the header because these do not occur in data.
            - "data" keeps all the surveys which are in the data table and constructs missing
            surveys in the header from available information in data. Header information
            which cannot be construcor will be missing (NaN) values.

        Returns
        -------
        None
            Operates on the :class:`~geost.base.Collection` inplace.

        """
        in_both, only_in_header, only_in_data = self._check_alignment()
        self._synchronize_tables(how, in_both, only_in_header, only_in_data)
        # TODO: Maybe not only make this operation inplace

    def copy(self) -> Collection:
        """
        Create a copy of the current Collection instance.

        Returns
        -------
        :class:`~geost.base.Collection`
            A new Collection instance with copied header, data, and metadata.

        """
        return self.__class__(
            header=self.header.copy(),
            data=self.data.copy(),
            vertical_datum=self.vertical_datum,
            metadata=self.metadata.copy(),
        )

    def add_columns(
        self, columns: dict = None, to: str = "data", inplace: bool = False, **kwargs
    ) -> Collection | None:
        """
        Add columns to the header or data table of the ``Collection``.

        Adds new columns to either the header or data table using
        :meth:`pandas.DataFrame.assign`. The columns can be provided either as a
        dictionary or as keyword arguments.

        Parameters
        ----------
        columns : dict, optional
            Dictionary of column names and values to add, can also be provided as keyword
            arguments (see **kwargs). The default is None.
        to : str, optional
            Table to add columns to, either "data" or "header". The default is "data".
        inplace : bool, optional
            If True, modify the current Collection and return None. If False, return a
            new Collection with the added columns. The default is False.
        **kwargs
            Columns to add, provided as keyword arguments. These are merged
            with the ``columns`` dictionary.

        Returns
        -------
        :class:`~geost.base.Collection` or None
            If inplace=False, returns a new Collection instance with the added columns.
            If inplace=True, returns None and modifies the current Collection.

        Raises
        ------
        ValueError
            If ``to`` is not "data" or "header".

        Examples
        --------
        Add a single column to the data table using keyword arguments:

        >>> collection_new = collection.add_columns(column_name=new_values)

        Add multiple columns to the header table in place:

        >>> collection.add_columns(
        ...     columns={"column1": values1, "column2": values2},
        ...     to="header",
        ...     inplace=True
        ... )

        Get the same result with providing them as kwargs:

        >>> collection.add_columns(column1=values1, column2=values2, to="header", inplace=True)

        """
        if to not in ["data", "header"]:
            raise ValueError("Invalid table for add_columns, use 'data' or 'header'.")

        merged_columns = {**(columns or {}), **kwargs}

        if to == "data":
            new_data = self.data.assign(**merged_columns)
            if inplace:
                self.data = new_data
                return None
            else:
                return self.__class__(
                    new_data,
                    header=self.header.copy(),
                    vertical_datum=self.vertical_datum,
                    metadata=self.metadata,
                )
        else:
            new_header = self.header.assign(**merged_columns)
            if inplace:
                self.header = new_header
                return None
            else:
                return self.__class__(
                    self.data.copy(),
                    header=new_header,
                    vertical_datum=self.vertical_datum,
                    metadata=self.metadata,
                )

    def add_header_column_to_data(self, column_name: str) -> None:  # No change
        """
        Add a column from the header to the data table. Useful if you e.g. add some data
        to the header table, but would like to add this to each layer (row in the data
        table) as well.

        Parameters
        ----------
        column_name : str
            Name of the column in the header table to add.

        Returns
        -------
        None
            Updates the data table in place by adding the specified column from the header
            to the data table.

        """
        self._data = self._data.merge(self.header[[self._nr, column_name]], on=self._nr)

    def rename_positional_columns(self, mapping: dict, inplace: bool = True) -> None:
        """
        Rename a positional column in both the data and header tables.

        Parameters
        ----------
        mapping : dict
            Dictionary mapping old positional column names to new names.

        Returns
        -------
        None
            Updates the data and header tables in place by renaming the specified positional column.

        """
        new_data = self._data.rename(columns=mapping)
        new_header = self._header.rename(columns=mapping)
        if inplace:
            self._data = new_data
            self._header = new_header
        else:
            return self.__class__(
                new_data,
                header=new_header,
                vertical_datum=self.vertical_datum,
                metadata=self.metadata,
            )

    def get(self, selection_values: str | Iterable, column: str = None) -> Collection:
        """
        Select all survey data by selecting a subset of the header table of the `Collection`
        instance. Can be used to select surveys by ids directly or by information available
        in another column of the header table. Optionally, a different column than the
        survey ID column can be used.

        Parameters
        ----------
        selection_values : str | Iterable
            Survey ID or IDs to select or values in another column of the header table
            to select.
        column : str, optional
            If not selecting by survey IDs, in which column of the header to look for the
            selection values. The default is None, then the survey ID column is used.

        Returns
        -------
        :class:`~geost.base.Collection`
            New Collection instance containing only the selected surveys.

        Examples
        --------
        To select surveys with object IDs "obj1" and "obj2" from the collection, use:

        >>> collection.get(["obj1", "obj2"])

        Suppose we have a collection of boreholes that we have joined with geological
        map units using the method :meth:`~geost.base.PointDataCollection.get_area_labels`,
        which is then available information in the header table. We can use:

        >>> collection.get(["unit1", "unit2"], column="geological_unit")

        which selects all surveys that are located in "unit1" and "unit2" geological map
        areas.

        """
        column = column or self._nr
        selected_header = self.header.gst.select_by_values(column, selection_values)
        selected_data = self.data.gst.select_by_values(
            self._nr, selected_header[self._nr].unique()
        )

        return self.__class__(
            selected_data,
            header=selected_header,
            vertical_datum=self.vertical_datum,
            metadata=self.metadata,
        )

    def rename(self, columns: dict, ignore_errors: bool = False, inplace: bool = False):
        """
        Rename columns in both the header and data tables of the collection.

        Parameters
        ----------
        columns : dict
            Mapping of current column names to new column names. Columns that only exist
            in one of the two tables are renamed in that table only.
        ignore_errors : bool, optional
            If False, a KeyError is raised when column names cannot be found in the
            header and data tables. The default is False.
        inplace : bool, optional
            If True, the collection is updated in place and None is returned. If False,
            a new collection is returned. The default is False.

        Returns
        -------
        :class:`~geost.base.Collection` | None
            New Collection instance with renamed columns, or None if ``inplace`` is True.

        Raises
        ------
        KeyError
            If column names are not found in the header and data tables and
            ``ignore_errors`` is False.

        Examples
        --------
        Rename the "top" column to "upper_boundary" in the collection:

        >>> collection.rename({"top": "upper_boundary"})

        """
        not_in_header = set(columns).difference(self.header.columns)
        not_in_data = set(columns).difference(self.data.columns)

        if not_in_header and not_in_data and not ignore_errors:
            raise KeyError(
                f"{list(not_in_header | not_in_data)} not found in header and data."
            )

        header_renamed = self.header.rename(columns=columns, errors="ignore")
        data_renamed = self.data.rename(columns=columns, errors="ignore")

        if inplace:
            self._header = header_renamed
            self._data = data_renamed
            return None

        return self.__class__(
            data_renamed,
            header=header_renamed,
            has_inclined=self.has_inclined,
            vertical_datum=self.vertical_datum,
            metadata=self.metadata,
        )

    def rename(self, columns: dict, ignore_errors: bool = False, inplace: bool = False):
        """
        Rename columns in both the header and data tables of the collection.

        Parameters
        ----------
        columns : dict
            Mapping of current column names to new column names. Columns that only exist
            in one of the two tables are renamed in that table only.
        ignore_errors : bool, optional
            If False, a KeyError is raised when column names cannot be found in the
            header and data tables. The default is False.
        inplace : bool, optional
            If True, the collection is updated in place and None is returned. If False,
            a new collection is returned. The default is False.

        Returns
        -------
        :class:`~geost.base.Collection` | None
            New Collection instance with renamed columns, or None if ``inplace`` is True.

        Raises
        ------
        KeyError
            If column names are not found in the header and data tables and
            ``ignore_errors`` is False.

        Examples
        --------
        Rename the "top" column to "upper_boundary" in the collection:

        >>> collection.rename({"top": "upper_boundary"})

        """
        not_in_header = set(columns).difference(self.header.columns)
        not_in_data = set(columns).difference(self.data.columns)

        if not_in_header and not_in_data and not ignore_errors:
            raise KeyError(
                f"{list(not_in_header | not_in_data)} not found in header and data."
            )

        header_renamed = self.header.rename(columns=columns, errors="ignore")
        data_renamed = self.data.rename(columns=columns, errors="ignore")

        if inplace:
            self._header = header_renamed
            self._data = data_renamed
            return None

        return self.__class__(
            data_renamed,
            header=header_renamed,
            has_inclined=self.has_inclined,
            vertical_datum=self.vertical_datum,
        )

    @_requires_geometry
    def set_crs(
        self, crs: str | int | CRS, allow_override: bool = False, inplace: bool = True
    ) -> None:
        """
        Set the coordinate reference system (CRS) for the collection's header geometry
        column.

        Parameters
        ----------
        crs : str | int | CRS
            EPSG of the CRS to set. Takes anything that can be interpreted by
            `pyproj.crs.CRS.from_user_input()`.
        allow_override : bool, optional
            If True, allows overriding an existing CRS. The default is False.
        inplace : bool, optional
            If True, updates the collection in place. If False, returns a new collection
            with the updated CRS. The default is True.

        Returns
        -------
        None
            Updates the CRS of the header geometry column in place if ``inplace`` is True.
            Otherwise, returns a new collection with the updated CRS.

        """
        if inplace:
            self.header = self.header.set_crs(
                crs, inplace=True, allow_override=allow_override
            )
            return None

        return self.__class__(
            self.data,
            header=self.header.set_crs(
                crs, inplace=False, allow_override=allow_override
            ),
            vertical_datum=self.vertical_datum,
            metadata=self.metadata,
        )

    @_requires_geometry
    def to_crs(
        self,
        crs: str | int | CRS,
        xbot: str | None = None,
        ybot: str | None = None,
        inplace: bool = True,
    ) -> None:
        """
        Change the horizontal reference (i.e. coordinate reference system, crs) of the
        collection to the given target crs.

        Parameters
        ----------
        crs : str | int | CRS
            EPSG of the target crs. Takes anything that can be interpreted by
            pyproj.crs.CRS.from_user_input().
        xbot, ybot : str | None, optional
            In case data is inclined, specify labels for columns holding the coordinates
            of the bottom of each layer. These coordinates will be then transformed as well.
            The default is None, which means that these coordinates are not transformed.
        inplace : bool, optional
            If True, updates the collection in place. If False, returns a new collection
            with the transformed coordinates. The default is True.

        Returns
        -------
        None
            Updates the header and data of the collection in place if ``inplace`` is True.
            Otherwise, returns a new collection with the transformed coordinates.

        Examples
        --------
        To change the collection's current horizontal reference to WGS 84 UTM zone 31N:

        >>> collection.to_crs(32631) # Updates object in place.

        This would be the same as:

        >>> collection.to_crs("epsg:32631")

        As Pyproj is very flexible, you can even use the CRS's full official name:

        >>> collection.to_crs("WGS 84 / UTM zone 31N")

        In case of inclined layer data, make sure the bottom coordinates of each layer are
        transformed as well by specifying the column labels for these coordinates:

        >>> collection.to_crs(32631, xbot="x_bot", ybot="y_bot")

        You can use inplace=False in case you want to use this method in chained
        assignments:

        >>> new_collection = collection.to_crs(32631, inplace=False)

        """
        if self.crs is None:
            raise ValueError(
                "Cannot transform horizontal reference because the current CRS of the "
                "collection is not set. Use the method 'set_crs' to set the CRS first."
            )
        if self.data.gst.has_xy_columns:
            self.data = self.data.gst.transform_coordinates(
                self.crs, crs, xbot=xbot, ybot=ybot
            )
        if inplace:
            self.header = self.header.gst.to_crs(crs)
            return None

        return self.__class__(
            self.data,
            header=self.header.gst.to_crs(crs),
            vertical_datum=self.vertical_datum,
            metadata=self.metadata,
        )

    @_requires_surface
    def set_vertical_datum(
        self, vertical_datum: str | int | CRS, inplace: bool = True
    ) -> None | Collection:
        """
        Set the vertical datum of the collection's surface levels. This can be used if
        the current vertical datum is None and you want to set the vertical datum
        information of the collection. In case the header has a column for vertical datum,
        it will be used to determine the current vertical datum of each survey and perform
        transformations if required using :meth:`to_vertical_datum`.

        Parameters
        ----------
        vertical_datum : str | int | CRS
            Vertical datum represented by an instance of pyproj.crs.CRS or anything that can be
            interpreted by pyproj.crs.CRS.from_user_input().
        inplace : bool, default True
            If True, updates the collection in place. Otherwise, returns a new collection with the updated vertical datum.

        Returns
        -------
        None or Collection
            Returns None if inplace is True, otherwise returns a new collection with the updated vertical datum.

        """
        vertical_datum = CRS.from_user_input(vertical_datum) if vertical_datum else None

        # If the collection does not have a vertical datum column in the header,
        # set the vertical datum directly on the collection or return a new collection.
        if "vertical_datum" not in self.header.columns:
            if inplace:
                self._vertical_datum = vertical_datum
                return None
            return self.__class__(
                header=self.header,
                data=self.data,
                vertical_datum=vertical_datum,
                metadata=self.metadata,
            )

        # Helper function to convert a datum to a CRS instance.
        def _as_crs(datum):
            if pd.isna(datum):
                return None
            return CRS.from_user_input(datum) if datum else None

        # If however there is a "vertical_datum" column, then we need to handle each
        # unique vertical datum seperately and if neccesary convert from the survey's
        # vertical datum to the desired vertical datum that the user wants to set.
        survey_vdatums = set(self.header["vertical_datum"])
        if len(survey_vdatums) > 1:
            collections = []
            for survey_vdatum in survey_vdatums:
                col = self.get(survey_vdatum, "vertical_datum")
                col._vertical_datum = _as_crs(survey_vdatum)
                if col._vertical_datum != vertical_datum and not pd.isna(survey_vdatum):
                    col.to_vertical_datum(vertical_datum)
                col._vertical_datum = _as_crs(vertical_datum)
                collections.append(col)
            uniform_collection = geost.concat(collections)
        else:
            uniform_collection = self.copy()
            uniform_collection._vertical_datum = vertical_datum

        uniform_collection.header["vertical_datum"] = vertical_datum

        if inplace:
            self._header = uniform_collection.header
            self._data = uniform_collection.data
            self._vertical_datum = uniform_collection._vertical_datum
            self._metadata = uniform_collection.metadata
            return None

        return uniform_collection

    @_requires_geometry
    @_requires_surface
    @_requires_xy
    def to_vertical_datum(self, vertical_datum: str | int | CRS, inplace: bool = True):
        """
        Change the vertical reference of the collection object's surface levels

        Parameters
        ----------
        vertical_datum : str | int | CRS
            Vertical datum represented by an instance of pyproj.crs.CRS or anything that can be
            interpreted by pyproj.crs.CRS.from_user_input(). However, it must be a vertical datum.

            Supported vertical datums are:
            - NAP : 5709
            - MSL : 5714
            - LAT : 5861
            - TAW : 5710

            See epsg.io for more.

        inplace : bool, default True
            If True, the transformation is applied in-place to the current collection.
            If False, a new collection with the updated vertical datum is returned.


        Examples
        --------
        To change the current vertical reference from Ostend height to NAP:

        >>> collection.to_vertical_datum(5709)

        This would be the same as:

        >>> collection.to_vertical_datum("epsg:5709")

        As the Pyproj constructors are very flexible, you can even use the CRS's full
        official name instead of an EPSG number. E.g. for changing to NAP and the
        Belgian Ostend height vertical datums respectively, you can use:

        >>> collection.to_vertical_datum("NAP")

        You can use inplace=False in case you want to use this method in chained
        assignments:

        >>> new_collection = collection.to_vertical_datum("NAP", inplace=False)

        """
        if not self.vertical_datum:
            raise ValueError(
                "Cannot transform vertical datum because this collection has no vertical "
                "datum set. Use the method 'set_vertical_datum' to set the vertical datum "
                "first."
            )

        level_columns = [
            column
            for column in (
                self.positional_columns.get("surface"),
                self.positional_columns.get("end"),
            )
            if column is not None
        ]

        conversion_array = utils.spatial.transform_surface_level(
            self.header["geometry"],
            self.crs,
            self.vertical_datum,
            vertical_datum,
        )
        if any(pd.isna(conversion_array)):
            warnings.warn(
                "Some surface levels are NaN as they could not be transformed because "
                "they fall outside the extent of the conversion raster."
            )

        if inplace:
            header = self.header
            data = self.data
            self._vertical_datum = (
                CRS.from_user_input(vertical_datum) if vertical_datum else None
            )
        else:
            header = self.header.copy()
            data = self.data.copy()

        header[level_columns] += conversion_array.reshape(-1, 1)
        converted_levels = pd.merge(
            data.drop(columns=level_columns, errors="ignore"),
            header[level_columns + [self._nr]],
            on=self._nr,
            how="left",
        )[[*level_columns]]
        data[level_columns] = converted_levels.to_numpy()

        if not inplace:
            return self.__class__(
                data,
                header=header,
                vertical_datum=vertical_datum,
                metadata=self.metadata,
            )

    def reset_header(self):
        """
        Refresh the header based on the loaded data in case the header got messed up.
        """
        self.header = self.data.gst.to_header(
            crs=self.crs, include_columns=list(self.header.columns)
        )

    @_requires_geometry
    def select_within_bbox(
        self,
        xmin: int | float,
        ymin: int | float,
        xmax: int | float,
        ymax: int | float,
        invert: bool = False,
    ):
        """
        Make a selection of the collection based on a bounding box.

        Parameters
        ----------
        xmin : int | float
            Minimum x-coordinate of the bounding box.
        ymin : int | float
            Minimum y-coordinate of the bounding box.
        xmax : int | float
            Maximum x-coordinate of the bounding box.
        ymax : int | float
            Maximum y-coordinate of the bounding box.
        invert : bool, optional
            Invert the selection, then selects all objects outside of the bounding box.
            The default is False.

        Returns
        -------
        :class:`~geost.base.Collection`
            New Collection instance containing only the surveys that are located within
            the bounding box.

        """
        selected_header = self.header.gst.select_within_bbox(
            xmin, ymin, xmax, ymax, invert=invert
        )
        selected_data = self.data.gst.select_by_values(
            self._nr, selected_header[self._nr].unique()
        )
        return self.__class__(
            selected_data,
            header=selected_header,
            vertical_datum=self.vertical_datum,
            metadata=self.metadata,
        )

    @_requires_geometry
    def select_with_points(
        self,
        points: str | Path | gpd.GeoDataFrame | GeometryType,
        max_distance: float | int,
        n_points: int = None,
        invert: bool = False,
    ):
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
            Invert the selection, selects all data that lie outside the specified maximum
            distance from the given point geometries. The default is False.

        Returns
        -------
        :class:`~geost.base.Collection`
            New Collection instance containing only the surveys that are located within
            the specified maximum distance from the given point geometries.
        """
        selected_header = self.header.gst.select_with_points(
            points,
            max_distance,
            n_points=n_points,
            invert=invert,
        )
        selected_data = self.data.gst.select_by_values(
            self._nr, selected_header[self._nr].unique()
        )
        return self.__class__(
            selected_data,
            header=selected_header,
            vertical_datum=self.vertical_datum,
            metadata=self.metadata,
        )

    @_requires_geometry
    def select_with_lines(
        self,
        lines: str | Path | gpd.GeoDataFrame | GeometryType,
        max_distance: float | int,
        invert: bool = False,
    ):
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
        :class:`~geost.base.Collection`
            New Collection instance containing only the surveys that are located within
            the specified maximum distance from the given line geometries.

        """
        selected_header = self.header.gst.select_with_lines(
            lines, max_distance, invert=invert
        )
        selected_data = self.data.gst.select_by_values(
            self._nr, selected_header[self._nr].unique()
        )
        return self.__class__(
            selected_data,
            header=selected_header,
            vertical_datum=self.vertical_datum,
            metadata=self.metadata,
        )

    @_requires_geometry
    def select_within_polygons(
        self,
        polygons: str | Path | gpd.GeoDataFrame | GeometryType,
        buffer: float | int = 0,
        invert: bool = False,
    ):
        """
        Select all data that lie within given polygon geometries.

        Parameters
        ----------
        polygons : str | Path | gpd.GeoDataFrame | PolygonGeometries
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
        :class:`~geost.base.Collection`
            New Collection instance containing only the surveys that are located within
            the given polygon geometries.

        """
        selected_header = self.header.gst.select_within_polygons(
            polygons, buffer=buffer, invert=invert
        )
        selected_data = self.data.gst.select_by_values(
            self._nr, selected_header[self._nr].unique()
        )
        return self.__class__(
            selected_data,
            header=selected_header,
            vertical_datum=self.vertical_datum,
            metadata=self.metadata,
        )

    @_requires_geometry
    def find_point_pairs(
        self,
        points: str | Path | gpd.GeoDataFrame | GeometryType,
        max_distance: float | int,
        n_points: int | None = None,
        return_distance: bool = False,
        include_in_header: bool = False,
    ) -> np.ndarray | None:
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
        n_points : int | None, optional
            Number of nearest points to consider for each point. If None, all points within
            the maximum distance will be considered. The default is None.
        return_distance : bool, optional
            If True, the distances between the paired points will be returned as well. The
            default is False.
        include_in_header : bool, optional
            If True, the found pairs will be included in the header of the Collection instance.
            Only applicable if direction is "data_to_query". The default is False.

        Returns
        -------
        np.ndarray
            Array of shape (n_pairs, 2) containing the dataframe indices of the paired
            points in the data (column 0) and the query points (column 1) within range. If
            ``return_distance`` is True, the array will have shape (n_pairs, 3) with the
            third column containing the distances between the paired points.

        """
        pairs = self.header.gst.find_point_pairs(
            points, max_distance, n_points=n_points, return_distance=return_distance
        )
        if include_in_header:
            df = pd.DataFrame(
                pairs,
                columns=(
                    ["index", "points_in_range"]
                    if not return_distance
                    else ["index", "points_in_range", "distances"]
                ),
            )
            df = df.groupby("index")["points_in_range"].apply(list).to_frame()
            self.header = self.header.join(df)
        else:
            return pairs

    @_requires_geometry
    def spatial_join(
        self,
        geometries: str | Path | gpd.GeoDataFrame,
        label_id: str | list[str],
        drop_label_if_exists: bool = True,
        include_in_header: bool = False,
        **kwargs,
    ) -> gpd.GeoDataFrame | None:
        """
        Join information from another GeoDataFrame by a spatial relationship (e.g. overlap)
        between the geometries in the header table of the Collection with the geometries in
        the other GeoDataFrame.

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
            function. See relevant documentation for more information. Note that the "how"
            parameter is not allowed when `include_in_header` is True (error is raised), as
            the spatial join will always be performed with "how='left'" in that case.

        Returns
        -------
        gpd.GeoDataFrame | None
            GeoDataFrame resulting from the spatial join if `include_in_header` is False.
            Otherwise, returns `None` and the result is included in the header of the
            Collection instance.

        """
        if include_in_header:
            if "how" in kwargs:
                raise ValueError(
                    "The 'how' parameter is not allowed when include_in_header is True."
                )
            self.header = self.header.gst.spatial_join(
                geometries,
                label_id,
                drop_label_if_exists=drop_label_if_exists,
                how="left",
                **kwargs,
            )
        else:
            return self.header.gst.spatial_join(
                geometries,
                label_id,
                drop_label_if_exists=drop_label_if_exists,
                **kwargs,
            )

    @_requires_depth
    def determine_end_depth(self, survey_id_as_index: bool = True) -> pd.Series:
        """
        Determine the end depth of each survey based on the surface and depth columns in
        the data table of the Collection.

        Parameters
        ----------
        survey_id_as_index : bool, optional
            If True, the returned Series will have the survey ID column as its index. The
            default is True.

        Returns
        -------
        pd.Series
            A pandas Series containing the end depth for each survey in the data with the
            same index as the original data table.

        """
        end = self.data.gst.determine_end_depth()
        end.name = "end"
        if survey_id_as_index:
            end.index = self.data[self._nr]
        return end

    def select_by_elevation(
        self,
        top_min: float = None,
        top_max: float = None,
        end_min: float = None,
        end_max: float = None,
    ) -> Collection:
        """
        Select surveys by elevation constraints: e.g. all surveys with their surface level
        and end depths between specified minimum and maximum values. See examples below.

        Parameters
        ----------
        top_min : float, optional
            Minimum elevation of the borehole/cpt top, by default None.
        top_max : float, optional
            Maximum elevation of the borehole/cpt top, by default None.
        end_min : float, optional
            Minimum elevation of the borehole/cpt end, by default None.
        end_max : float, optional
            Maximum elevation of the borehole/cpt end, by default None.

        Returns
        -------
        :class:`~geost.base.Collection`
            New instance of the current object containing only the selection resulting
            from application of this method. e.g. if you are calling this method from a
            Collection, you will get an instance of a Collection back.

        Examples
        --------
        For example, select all surveys with their surface level between 0 and 5 m and end
        depth between -20 and -10 m.

        >>> selection = collection.select_by_elevation(top_min=0, top_max=5, end_min=-20, end_max=-10)

        """
        selected_header = self.header.copy()

        if "end" not in selected_header.columns:
            ends = self.determine_end_depth(survey_id_as_index=True)
            selected_header = selected_header.merge(
                ends[~ends.index.duplicated()], on=self._nr, how="left"
            )

        selected_header = selected_header.gst.select_by_elevation(
            top_min=top_min, top_max=top_max, end_min=end_min, end_max=end_max
        )
        selected_data = self.data.gst.select_by_values(
            self._nr, selected_header[self._nr].unique()
        )
        return self.__class__(
            selected_data,
            header=selected_header,
            vertical_datum=self.vertical_datum,
            metadata=self.metadata,
        )

    def select_by_length(
        self, min_length: float = None, max_length: float = None
    ) -> Collection:
        """
        Select data from length constraints: e.g. all surveys between 50 and 150 m
        long.

        Parameters
        ----------
        min_length : float, optional
            Minimum length of the survey. The default is None.
        max_length : float, optional
            Maximum length of the survey. The default is None.

        Returns
        -------
        :class:`~geost.base.Collection`
            New instance of the current object containing only the selection resulting
            from application of this method. e.g. if you are calling this method from a
            Collection, you will get an instance of a Collection back.

        """
        selected_header = self.header.copy()

        if "end" not in selected_header.columns:
            ends = self.determine_end_depth(survey_id_as_index=True)
            selected_header = selected_header.merge(
                ends[~ends.index.duplicated()], on=self._nr, how="left"
            )

        selected_header = selected_header.gst.select_by_length(
            min_length=min_length, max_length=max_length
        )
        selected_data = self.data.gst.select_by_values(
            self._nr, selected_header[self._nr].unique()
        )
        return self.__class__(
            selected_data,
            header=selected_header,
            vertical_datum=self.vertical_datum,
            metadata=self.metadata,
        )

    def select_by_values(
        self,
        column: str,
        values: str | Iterable | slice,
        how: str = "or",
        invert: bool = False,
        inclusive: str = "both",
    ):
        """
        Select data based on the presence of values in a given column. Can be used for
        example to select boreholes that contain peat in the lithology column.

        Parameters
        ----------
        column : str
            Name of the column to look for the selection values in.
        values : str | Iterable | slice
            Value or array-like set of values to look for in the column. In case of numerical
            values, a slice can be used to select data that contain a specific range of values,
            see example below.
        how : {"and", "or"}, optional
            Either "and" or "or", only used when multiple categorical values are provided.
            "and" requires all selection values to be present in the column for selection. "or"
            will select the data if any one of the values are found in the column. The default
            is "and".
        invert : bool, optional
            If True, the selection is inverted so that data that does not match the selection
            criteria is returned instead. The default is False.
        inclusive : {"both", "neither", "left", "right"}, optional
            When a slice is used for selection to include boundaries or not. The
            default is "both".

        Returns
        -------
        :class:`~geost.base.Collection`
            New Collection instance containing the all data from the selection result. The
            data table contains the entire data for the selected surveys, so not only the
            rows that match the selection. If that is desired, use the method
            :meth:`~geost.base.Collection.slice_by_values` instead.

        Examples
        --------
        To select data where both clay ("K") and peat ("V") are present at the same
        time, use "and" as a selection method:

        >>> data.select_by_values("lith", ["V", "K"], how="and")

        To select data that can have one, or both lithologies, use or as the selection
        method:

        >>> data.select_by_values("lith", ["V", "K"], how="or")

        In case of numerical values, use a slice to select data that contain a specific
        range of values. For example, to select data that contain cone resistances ("qc")
        between 15 and 20 MPa:

        >>> data.select_by_values("qc", slice(15, 20))

        """
        selected_data = self.data.gst.select_by_values(
            column, values, how=how, invert=invert, inclusive=inclusive
        )
        selected_header = self.header.gst.select_by_values(
            self._nr, selected_data[self._nr].unique()
        )
        return self.__class__(
            selected_data,
            header=selected_header,
            vertical_datum=self.vertical_datum,
            metadata=self.metadata,
        )

    @_requires_depth
    def slice_depth_interval(
        self,
        upper_boundary: float | int | xr.DataArray | str | Path = None,
        lower_boundary: float | int | xr.DataArray | str | Path = None,
        relative_to_vertical_reference: bool = False,
        update_layer_boundaries: bool = True,
        drop_missing: bool = True,
    ):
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
        :class:`~geost.base.Collection`
            New Collection instance containing only the data within the specified depth
            boundaries.

        Examples
        --------
        Usage depends on whether the slicing is done with respect to depth below the
        surface or to a vertical reference plane.

        For example, select layers in data that are between 2 and 3 meters below the
        surface:

        >>> data.slice_depth_interval(2, 3)

        By default, the method updates the layer boundaries in sliced object according to
        the upper and lower boundaries. To suppress this behaviour use:

        >>> data.slice_depth_interval(2, 3, update_layer_boundaries=False)

        Slicing can also be done with respect to a vertical reference plane like "NAP".
        For example, to select layers in data that are between -3 and -5 m NAP, use:

        >>> data.slice_depth_interval(-3, -5, relative_to_vertical_reference=True)

        You can also slice data based on spatially varying upper and lower boundaries by
        giving an xarray DataArray or file path to a raster file that serves as the upper
        and/or lower boundary. For example, if you have a grid representing the Holocene-
        Pleistocene boundary height in NAP and you want to select only data in the
        Holocene depth interval but below -2 m NAP you would use:

        >>> data.slice_depth_interval(
        ...     upper_boundary=-2,
        ...     lower_boundary="holocene_pleistocene_boundary.geotiff",
        ...     relative_to_vertical_reference=True,
        ...     update_layer_boundaries=True,
        ... )

        """
        selected_data = self.data.gst.slice_depth_interval(
            upper_boundary=upper_boundary,
            lower_boundary=lower_boundary,
            relative_to_vertical_reference=relative_to_vertical_reference,
            update_layer_boundaries=update_layer_boundaries,
            drop_missing=drop_missing,
        )
        selected_header = self.header.gst.select_by_values(
            self._nr, selected_data[self._nr].unique()
        )
        return self.__class__(
            selected_data,
            header=selected_header,
            vertical_datum=self.vertical_datum,
            metadata=self.metadata,
        )

    def slice_by_values(
        self,
        column: str,
        values: str | Iterable | slice,
        invert: bool = False,
        inclusive: str = "both",
    ):
        """
        Slice rows from data based on matching condition. E.g. only return rows with
        a certain lithology in the collection object.

        Parameters
        ----------
        column : str
            Name of column that contains categorical data to use when looking for
            values.
        values : str | Iterable | slice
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
        :class:`~geost.base.Collection`
            New Collection instance containing only the data that match the slicing condition
            in the data table. The data table contains only the rows that match the slicing
            condition, so not the entire data for the selected surveys. If you want to select
            entire surveys based on the presence of certain values, use the method
            :meth:`~geost.base.Collection.select_by_values` instead.

        Examples
        --------
        Return only rows in borehole data contain sand ("Z") as lithology:

        >>> boreholes.slice_by_values("lith", "Z")

        If you want all the rows that may contain everything but sand, use the "invert"
        option:

        >>> boreholes.slice_by_values("lith", "Z", invert=True)

        In case of numerical values, use a slice object to slice data that contain a specific
        range of values. For example, to slice data that contain cone resistances ("qc")
        between 15 and 20 MPa:

        >>> data.slice_by_values("qc", slice(15, 20))

        """
        selected_data = self.data.gst.slice_by_values(
            column, values, invert=invert, inclusive=inclusive
        )
        selected_header = self.header.gst.select_by_values(
            self._nr, selected_data[self._nr].unique()
        )
        return self.__class__(
            selected_data,
            header=selected_header,
            vertical_datum=self.vertical_datum,
            metadata=self.metadata,
        )

    def select_by_condition(self, condition: Any, invert: bool = False):
        """
        Do a condition-based selection on the data table of the `Collection: return the
        rows in the data where the 'condition' evaluates to True, see examples below.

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
        :class:`~geost.base.Collection`
            New instance containing only the rows obtained by the selection in the data
            table.

        Examples
        --------
        Select rows in data that contain a specific value:

        >>> data.select_by_condition(data["lith"] == "V")

        Select rows in the data that contain a specific (part of) string or strings:

        >>> boreholes.select_by_condition(boreholes["column"].str.contains("foo|bar"))

        Select rows in data where column values are larger than:

        >>> data.select_by_condition(data["column"] > 2)

        Or select rows in the data based on multiple conditions:

        >>> data.select_by_condition((data["column1"] > 2) & (data["column2] < 1))

        """
        selected_data = self.data.gst.select_by_condition(condition, invert)
        selected_header = self.header.gst.select_by_values(
            self._nr, selected_data[self._nr].unique()
        )
        return self.__class__(
            selected_data,
            header=selected_header,
            vertical_datum=self.vertical_datum,
            metadata=self.metadata,
        )

    @_requires_depth
    def calculate_gradient(
        self,
        column: str,
        output_column: str | None = None,
        use_mid_depth: bool = True,
        inplace: bool = False,
    ) -> Collection | None:
        """
        Calculate the rate of change (i.e. "gradient") over depth of a value column per
        survey in the `Collection`'s data table.

        The gradient is computed as the difference between consecutive rows of `column`,
        divided by the difference between the corresponding depths. The first row of each
        survey has no preceding row and is therefore set to 0.0.

        Parameters
        ----------
        column : str
            Name of the numeric column for which to calculate the gradient.
        output_column : str, optional
            Name of the column to store the gradient.
        use_mid_depth : bool, optional
            If True, the gradient is calculated over the mid depth of each interval. If
            False, the bottom depth of each interval is used. The default is True.
        inplace : bool, optional
            If True, add the gradient to the data table of the current ``Collection``. In
            this case, the method returns ``None``. Otherwise, return a new ``Collection``
            instance with the gradient added in the data table. The default is False.

        Returns
        -------
        :class:`~geost.base.Collection` or ``None``
            New ``Collection`` with the gradient added to the data table, or None if
            ``inplace=True``.

        Raises
        ------
        TypeError
            If `column` is not of a numeric dtype.

        Notes
        -----
        This method operates on the data table of the ``Collection`` and assumes that the
        rows are sorted by survey and ascending depth.

        Examples
        --------
        >>> result = collection.calculate_gradient("value") # Creates new Collection
        >>> collection.calculate_gradient("value", use_mid_depth=False, inplace=True) # Modifies the current Collection

        """
        if column not in self.data.columns:
            raise KeyError(f"{column} is not found in `Collection.data`.")

        if output_column is None:
            output_column = f"{column}_gradient"

        gradient = self.data.gst.calculate_gradient(column, use_mid_depth)

        if inplace:
            self._data[output_column] = gradient
            return None

        new_data = self.data.copy()
        new_data[output_column] = gradient
        return self.__class__(
            new_data,
            header=self.header.copy(),
            vertical_datum=self.vertical_datum,
            metadata=self.metadata,
        )

    @_requires_depth
    def segmentize_by_gradient(
        self,
        column: str,
        threshold: float,
        output_column: str | None = None,
        use_mid_depth: bool = True,
        inplace: bool = False,
    ) -> Collection | None:
        """
        Segmentize the data based on gradient changes in a column of the data table. A
        segment is made up of consecutive rows where the gradient of ``column`` is below
        a specified ``threshold`` and a new segment begins when the threshold is exceeded.
        Each segment gets a unique number.

        Parameters
        ----------
        column : str
            Column to determine the segments from.
        threshold : float
            Minimum gradient change to create a new segment.
        output_column : str | None, optional
            Name of the column to store segment numbers. The default is None, then the
            name will that of the column with a "_segment" suffix.
        use_mid_depth : bool, optional
            Whether to use mid-depth for gradient. The default is True.
        inplace : bool, optional
            If True, add the result to the data table of the current ``Collection``. In
            this case, the method returns ``None``. Otherwise, return a new ``Collection``
            instance with the result added in the data table. The default is False.

        Returns
        -------
        :class:`~geost.base.Collection` or ``None``
            New ``Collection`` with the gradient added to the data table, or None if
            ``inplace=True``.

        Raises
        ------
        KeyError
            If the column is not found in the data.
        TypeError
            If `column` is not of a numeric dtype.

        Notes
        -----
        This method operates on the data table of the ``Collection`` and assumes that the
        rows are sorted by survey and ascending depth.

        Examples
        --------
        Suppose we have a ``Collection`` with a "resistance" in MPa for each layer in the
        data table. We want to create segments of consecutive rows where the resistance
        does not change more than 0.5 MPa per meters. First, we calculate the gradient of
        the "resistance" column so we can use this to inspect the result of
        ``segmentize_by_gradient``:

        >>> import geost
        >>> collection = geost.Collection(
        ...     {
        ...         "nr": ["A", "A", "A", "A", "A", "B", "B", "B", "B", "B"],
        ...         "surface": [0.2, 0.2, 0.2, 0.2, 0.2, 0.3, 0.3, 0.3, 0.3, 0.3],
        ...         "top": [0.0, 0.8, 1.5, 2.5, 3.7, 0.0, 0.6, 1.2, 2.5, 3.1],
        ...         "bottom": [0.8, 1.5, 2.5, 3.7, 4.2, 0.6, 1.2, 2.5, 3.1, 3.9],
        ...         "resistance": [0.25, 0.95, 0.19, 0.18, 0.35, 0.23, 0.67, 0.12, 0.9, 0.86],
        ...     }
        ... )
        >>> collection = collection.calculate_gradient("resistance")
        >>> collection.data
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

        We can create the segment column with the desired threshold of 0.5:

        >>> collection = collection.segmentize_by_gradient("resistance", 0.5)
        >>> collection.data
          nr  surface  top  bottom  resistance  gradient  resistance_segment
        0  A      0.2  0.0     0.8        0.25  0.000000                   1
        1  A      0.2  0.8     1.5        0.95  0.933333                   2
        2  A      0.2  1.5     2.5        0.19 -0.894118                   3
        3  A      0.2  2.5     3.7        0.18 -0.009091                   3
        4  A      0.2  3.7     4.2        0.35  0.200000                   3
        5  B      0.3  0.0     0.6        0.23  0.000000                   4
        6  B      0.3  0.6     1.2        0.67  0.733333                   5
        7  B      0.3  1.2     2.5        0.12 -0.578947                   6
        8  B      0.3  2.5     3.1        0.90  0.821053                   7
        9  B      0.3  3.1     3.9        0.86 -0.057143                   7

        Using ``use_mid_depth=False`` changes the result. Also, we can modify the output
        column name and modify the existing ``Collection`` without creating a new one:

        >>> collection.segmentize_by_gradient(
        ...     "resistance", 0.5, use_mid_depth=False, output_column="segment", inplace=True
        ... )
        >>> collection.data
          nr  surface  top  bottom  resistance  gradient  segment
        0  A      0.2  0.0     0.8        0.25  0.000000        1
        1  A      0.2  0.8     1.5        0.95  0.933333        2
        2  A      0.2  1.5     2.5        0.19 -0.894118        3
        3  A      0.2  2.5     3.7        0.18 -0.009091        3
        4  A      0.2  3.7     4.2        0.35  0.200000        3
        5  B      0.3  0.0     0.6        0.23  0.000000        4
        6  B      0.3  0.6     1.2        0.67  0.733333        5
        7  B      0.3  1.2     2.5        0.12 -0.578947        5
        8  B      0.3  2.5     3.1        0.90  0.821053        6
        9  B      0.3  3.1     3.9        0.86 -0.057143        6

        """
        if column not in self.data.columns:
            raise KeyError(f"{column} is not found in `Collection.data`.")

        if output_column is None:
            output_column = f"{column}_segment"

        segments = self.data.gst.segmentize_by_gradient(
            column, threshold, use_mid_depth
        )

        if inplace:
            self._data[output_column] = segments
            return None

        new_data = self.data.copy()
        new_data[output_column] = segments
        return self.__class__(
            new_data,
            header=self.header.copy(),
            vertical_datum=self.vertical_datum,
            metadata=self.metadata,
        )

    @_requires_depth
    def get_cumulative_thickness(
        self, column: str, values: str | list[str], include_in_header: bool = False
    ) -> pd.Series | None:
        """
        Get the cumulative thickness of layers where a column contains a specified search
        value or values.

        Parameters
        ----------
        column : str
            Name of column that must contain the search value or values.
        values : str | list[str]
            Search value or values in the column to find the cumulative thickness for.
        include_in_header : bool, optional
            If True, include the result in the header table of the ``Collection``. In this
            case, the method does not return anything (i.e. `None`). If False, a `pandas.Series`
            is returned. The default is False.

        Returns
        -------
        pd.Series or None
            Borehole ids and cumulative thickness of selected layers if the "include_in_header"
            option is set to False.

        Examples
        --------
        Get the cumulative thickness of the layers with lithology "K" in the column "lith"
        use:

        >>> th = boreholes.get_cumulative_thickness("lith", "K") # Returns a pandas Series

        Or get the cumulative thickness for multiple selection values. In this case, a
        Pandas DataFrame is returned with a column per selection value containing the
        cumulative thicknesses:

        >>> th = boreholes.get_cumulative_thickness("lith", ["K", "Z"]) # Returns a pandas DataFrame

        To include the result in the header object of the collection, use the
        "include_in_header" option:

        >>> boreholes.get_cumulative_thickness("lith", ["K"], include_in_header=True) # Modifies the header and returns None

        """
        thickness = self.data.gst.get_cumulative_thickness(column, values)

        if include_in_header:
            prefix = f"{column}[" if isinstance(values, slice) else ""
            suffix = "]_thickness" if isinstance(values, slice) else "_thickness"
            column_name = utils.columns.column_name_from(
                values, prefix=prefix, suffix=suffix
            )

            thickness.name = column_name
            self.header = self.header.drop(columns=column_name, errors="ignore").merge(
                thickness, on=self._nr, how="left"
            )
        else:
            return thickness

    @_requires_depth
    def get_layer_top(
        self,
        column: str,
        values: str | list[str],
        min_thickness: float = None,
        min_fraction: float = None,
        include_in_header: bool = False,
    ) -> pd.Series | None:
        """
        Find the depth at which a specified layer first occurs, starting at min_depth
        and looking downwards until the first layer of min_thickness is found of the
        specified layer.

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
        include_in_header : bool, optional
            If True, include the result in the header table of the `Collection`. In this
            case, the method does not return anything (i.e. `None`). If False, a `pandas.Series`
            is returned. The default is False.

        Returns
        -------
        pd.Series or None
            Borehole ids and top levels of selected layers in meters below the surface.

        Examples
        --------
        Get the top depth of layers in boreholes where the lithology in the "lith" column
        is sand ("Z"):

        >>> tops = boreholes.get_layer_top("lith", "Z") # Returns a pandas Series

        To include the result in the header object of the collection, use the
        "include_in_header" option:

        >>> boreholes.get_layer_top("lith", "Z", include_in_header=True) # Modifies the header and returns None

        """
        top = self.data.gst.get_layer_top(
            column, values, min_thickness=min_thickness, min_fraction=min_fraction
        )

        if include_in_header:
            prefix = f"{column}[" if isinstance(values, slice) else ""
            suffix = "]_top" if isinstance(values, slice) else "_top"
            column_name = utils.columns.column_name_from(
                values, prefix=prefix, suffix=suffix
            )

            top.name = column_name
            self.header = self.header.drop(columns=column_name, errors="ignore")
            self.header = self.header.merge(top, on=self._nr, how="left")
        else:
            return top

    @_requires_depth
    def get_layer_base(
        self,
        column: str,
        values: str | list[str],
        min_thickness: float = 0,
        include_in_header: bool = False,
    ):
        """
        Find the depth at which a specified layer occurs last, starting at min_depth
        and looking downwards until the first layer of min_thickness is found of the
        specified layer.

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

        Returns
        -------
        pd.DataFrame
            Borehole ids and base levels of selected layers in meters below the surface.

        Examples
        --------
        Get the base depth of layers in boreholes where the lithology in the "lith" column
        is sand ("Z"):

        >>> base = boreholes.get_layer_base("lith", "Z") # Returns a pandas Series

        To include the result in the header object of the collection, use the
        "include_in_header" option:

        >>> boreholes.get_layer_base("lith", "Z", include_in_header=True) # Modifies the header and returns None

        """
        base = self.data.gst.get_layer_base(column, values, min_thickness=min_thickness)

        if include_in_header:
            prefix = f"{column}[" if isinstance(values, slice) else ""
            suffix = "]_base" if isinstance(values, slice) else "_base"
            column_name = utils.columns.column_name_from(
                values, prefix=prefix, suffix=suffix
            )
            base.name = column_name
            self.header = self.header.drop(columns=column_name, errors="ignore")
            self.header = self.header.merge(base, on=self._nr, how="left")
        else:
            return base

    @_requires_depth
    def compute_discretized_fractions(
        self,
        column: str,
        discretization: np.ndarray,
        bins: int | list | np.ndarray = None,
        bin_centers_as_columns: bool = False,
        relative_to_reference: bool = False,
    ) -> Collection:
        """
        Calculate the fraction of each categorical value in the specified column of the
        data table within a given depth discretization. For discretizing continuous values,
        use the `bins` parameter to define the ranges.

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
        bins : int | list | np.ndarray, optional
            Bin definition. A scalar creates two bins (larger than the scalar and smaller
            than or equal to the scalar), while a sequence defines internal bin edges and
            adds open-ended bins at both ends (unless bin_centers_as_columns is True).
        bin_centers_as_columns : bool, optional
            If True, use bin centers as output column labels rather than ranges. Will not
            add open-ended bins at both ends, by default False.
        relative_to_reference : bool, optional
            If True, interpret depths relative to the reference surface,
            by default False.

        Returns
        -------
        :class:`~geost.base.Collection`
            New `Collection` containing the discretized fractions as the data table.

        """
        discretized = self.data.gst.compute_discretized_fractions(
            column=column,
            discretization=discretization,
            relative_to_reference=relative_to_reference,
            bins=bins,
            bin_centers_as_columns=bin_centers_as_columns,
        )
        header = self.header.gst.select_by_values(
            self._nr, discretized[self._nr].unique()
        )
        return self.__class__(
            discretized,
            header=header,
            vertical_datum=self.vertical_datum,
            metadata=self.metadata,
        )

    @_requires_depth
    def aggregate_consecutive_layers(
        self,
        over: str | list[str],
        agg_funcs: dict = None,
        keep_original_index: bool = False,
        inplace: bool = False,
    ) -> pd.DataFrame:
        """
        Aggregate consecutive layers in the data table of a ``Collection`` that have the
        same value in a specified column. The column to use for aggregating layers is
        typically categorical data, such as lithology or soil type. Any other columns can
        be aggregated using the provided aggregation functions.

        Parameters
        ----------
        over : str | list[str]
            Name or names of the column or columns to check for consecutive identical values.
            Typically columns holding categorical data.
        agg_funcs : dict, optional
            Dictionary specifying the aggregation functions to apply to other columns when
            combining layers. Keys are column names, and values are aggregation functions.
            These can be e.g. names such as'first', 'last', 'mean', etc. or actual functions
            such as np.sum, np.mean, etc.
        keep_original_index : bool, optional
            If True, the original index of the ``data`` DataFrame is preserved in the resulting
            DataFrame. If False, the index is reset (recommended). The default is False.
        inplace : bool, optional
            If True, the combination is applied in place and the original Collection is modified.
            If False, a new DataFrame with combined layers is returned. The default is False.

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
        Say we have CPT data which and lithology (column 'lith') for each row. We want to
        aggregate consecutive layers with identical lithology and aggregate the 'qc' and 'fs'
        columns by taking the mean:

        >>> result = collection.aggregate_consecutive_layers(
        ...     'lith', {'qc': 'mean', 'fs': 'mean'}
        ... )

        See :meth:`~geost.accessor.GeostFrame.aggregate_consecutive_layers` for more
        detailed examples.

        """
        combined_data = self.data.gst.aggregate_consecutive_layers(
            over, agg_funcs, keep_original_index=keep_original_index
        )
        if inplace:
            self.data = combined_data
        else:
            return self.__class__(
                combined_data,
                header=self.header,
                vertical_datum=self.vertical_datum,
                metadata=self.metadata,
            )

    def to_geoparquet(self, outfile: str | Path, **kwargs):
        """
        Write header data to geoparquet. You can use the resulting file to display
        borehole locations in GIS for instance. Please note that Geoparquet is supported
        by GDAL >= 3.5. For Qgis this means QGis >= 3.26

        Parameters
        ----------
        outfile : str | Path
            Path to shapefile to be written.
        **kwargs
            gpd.GeoDataFrame.to_parquet kwargs. See relevant Pandas documentation.

        """
        self.header.to_parquet(outfile, **kwargs)

    def to_shape(self, outfile: str | Path, **kwargs):
        """
        Write header data to shapefile. You can use the resulting file to display
        borehole locations in GIS for instance.

        Parameters
        ----------
        outfile : str | Path
            Path to shapefile to be written.
        **kwargs
            gpd.GeoDataFrame.to_file kwargs. See relevant GeoPandas documentation.

        """
        self.header.to_file(outfile, **kwargs)

    def to_geopackage(self, outfile: str | Path):
        """
        Write header and data to a geopackage. You can use the resulting file to display
        borehole locations in GIS for instance.

        Parameters
        ----------
        outfile : str | Path
            Path to geopackage to be written.

        """
        utils.io_helpers._to_geopackage(
            self.header,
            outfile,
            "Header",
            layer="header",
            driver="GPKG",
            index=False,
        )
        utils.io_helpers._to_geopackage(
            gpd.GeoDataFrame(self.data),
            outfile,
            "Data",
            layer="data",
            driver="GPKG",
            index=False,
        )
        utils.io_helpers._to_geopackage(
            gpd.GeoDataFrame(self.attrs),
            outfile,
            "Attributes",
            layer="attributes",
            driver="GPKG",
            index=True,
        )

    def _prepare_data_to_write(self):
        """
        Prepares complete table for exporting parquet and csv files

        Returns
        -------
        pd.DataFrame
            DataFrame containing the merged data and header information, ready for export.
        """
        data_to_write = self.data.copy()
        columns_to_add = list(set(self.header.columns) - set(self.data.columns))
        data_to_write = data_to_write.merge(
            self.header[[self._nr] + columns_to_add], on=self._nr, how="left"
        )
        return data_to_write

    def to_parquet(self, outfile: str | Path, **kwargs):
        """
        Export a Collection including and all its attributes to a parquet file.

        Parameters
        ----------
        outfile : str | Path
            Path to parquet file to be written.
        **kwargs
            pd.DataFrame.to_parquet or GeoDataFrame.to_parquet kwargs. See relevant
            (Geo)Pandas documentation. If a collection contains geometry, it will be
            exported as a GeoDataFrame.

        Examples
        --------
        Export the data table:
        >>> collection.to_parquet("example.parquet")

        Export the header table:
        >>> collection.to_parquet("example.parquet", data_table=False)

        """
        data_to_write = self._prepare_data_to_write()
        data_to_write.attrs = self.attrs
        if "geometry" in data_to_write.columns:
            data_to_write = gpd.GeoDataFrame(data_to_write)
            data_to_write.to_parquet(outfile, write_covering_bbox=True, **kwargs)
        else:
            data_to_write.to_parquet(outfile, engine="pyarrow", **kwargs)

    def to_csv(self, outfile: str | Path, **kwargs):
        """
        Export a Collection including and all its attributes to a csv file.

        Parameters
        ----------
        outfile : str | Path
            Path to csv file to be written.
        **kwargs
            pd.DataFrame.to_csv kwargs. See relevant Pandas documentation.

        Examples
        --------
        Export the data table:
        >>> collection.to_csv("example.csv")

        Export the header table:
        >>> collection.to_csv("example.csv", data_table=False)

        """
        data_to_write = self._prepare_data_to_write()
        data_to_write = data_to_write.drop(columns="geometry", errors="ignore")

        with open(outfile, "w") as f:
            f.write(f"#GEOSTATTRS#{json.dumps(self.attrs, separators=(',', ':'))}\n")
        data_to_write.to_csv(outfile, mode="a", index=False, **kwargs)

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
        return self.data.gst.to_pyvista_cylinders(
            displayed_variables, radius, n_sides, vertical_factor
        )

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
        return self.data.gst.to_pyvista_grid(displayed_variables, radius)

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
        crs : str | int | CRS, optional
            Coordinate reference system to use for the geometries in the output file. If
            None, the horizontal reference of the Collection is used. The default is None.
        x_end : str | None, optional
            Column name for x-coordinates of bottom endpoints in inclined boreholes.
            The default is None.
        y_end : str | None, optional
            Column name for y-coordinates of bottom endpoints in inclined boreholes.
            The default is None.
        **kwargs
            geopandas.GeoDataFrame.to_file kwargs. See relevant Geopandas documentation.

        """

        locations = self.header
        data = self.data

        crs = CRS(crs) if crs is not None else self.crs
        lines_3d = self.data.gst.create_linestrings_3d(crs, x_end=x_end, y_end=y_end)
        data = gpd.GeoDataFrame(data, geometry=lines_3d, crs=crs)

        locations.to_file(outfile, layer="locations", driver="GPKG", **kwargs)
        data.to_file(outfile, layer="3dlines", driver="GPKG", **kwargs)

    def to_kingdom(
        self,
        outfile: str | Path,
        tdstart: int = 1,
        vw: float = 1500.0,
        vs: float = 1600.0,
    ):
        """
        Write 2 csv files for visualisation of data in Kingdom seismic interpretation
        software:
        - interval data: contains the layer boundaries and properties of the layers.
        - time-depth chart: contains the depth and corresponding time values for the layer
        boundaries.

        Parameters
        ----------
        outfile : str | Path
            Path to csv file to be written.
        tdstart : int
            Startindex for TDchart, default is 1
        vw : float
            Sound velocity in water in m/s, default is 1500 m/s
        vs : float
            Sound velocity in sediment in m/s, default is 1600 m/s

        """
        self.data.gst.to_kingdom(outfile, tdstart, vw, vs)

    @_requires_depth
    @_requires_xy
    def add_model_data(
        self,
        model: xr.Dataset | xr.DataArray,
        *,
        data_vars: str | list[str] = None,
        aggregate_vars: dict[str, str] = None,
        suffix: str = None,
    ) -> Collection:
        """
        Add information from one or more variables from a voxelmodel or layermodel as columns
        to the data table.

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
        :class:`~geost.base.Collection`
            New `Collection` containing the added information from the model in the data
            table.

        Examples
        --------
        Add all model variables to the collection.

        >>> result = collection.add_model_data(model)

        To add specific model variables to the collection, use the `data_vars` parameter.

        >>> result = collection.add_model_data(model, data_vars="variable") # This treats consecutive values in "variable" as a layer
        >>> result = collection.add_model_data(
        ...     model, data_vars=["variable1", "variable2"]  # This treats jointly consecutive values in "variable1" and "variable2" as layers
        ... )

        To add specific model variables and aggregate additional ones over the derived layers,
        use the `aggregate_vars` parameter.

        >>> result = collection.add_model_data(
        ...     model, data_vars="variable", aggregate_vars={"other_variable": "mean"}
        ... )

        """
        from geost.analysis.combine import add_model_data
        from geost.models._core import ModelType

        if model.gst.model_type == ModelType.LAYER and data_vars is None:
            data_vars = [model.gst.z_dim]

        positional_columns = self.data.gst.positional_columns

        return add_model_data(
            self,
            model,
            data_vars=data_vars,
            aggregate_vars=aggregate_vars,
            suffix=suffix,
            nr_=self._nr,
            surface_=positional_columns["surface"],
            bottom_=positional_columns["depth"],
        )
