import re
import warnings
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import pyvista as pv
import xarray as xr
from numpy.testing import (
    assert_array_almost_equal,
    assert_array_equal,
    assert_equal,
)
from shapely.geometry import LineString, Point, Polygon

import geost
from geost import config
from geost._warnings import AlignmentWarning
from geost.base import Collection
from geost.exceptions import (
    MissingDepthError,
    MissingGeometryError,
    MissingSurveyIDError,
)


@pytest.fixture
def update_raster():
    x_coors = np.arange(127000, 128500, 500)
    y_coors = np.arange(503000, 501500, -500)
    data = np.ones((3, 3))
    array = xr.DataArray(data, {"x": x_coors, "y": y_coors})
    return array


@pytest.fixture
def misaligned_header():
    return pd.DataFrame({"nr": ["A", "B", "C"], "surface": [0.1, 0.2, 0.3]})


@pytest.fixture
def misaligned_data():
    return pd.DataFrame(
        {
            "nr": ["B", "B", "C", "C", "D", "D"],
            "bottom": [0.5, 1, 0.5, 1, 0.5, 1],
            "lith": ["sand", "clay", "sand", "clay", "sand", "clay"],
        }
    )


class TestCollection:
    @pytest.mark.unittest
    def test_init_misaligned_without_auto_align(
        self, misaligned_header, misaligned_data
    ):
        config.validation.reset_settings()  # Ensure default settings
        config.validation.AUTO_ALIGN = False

        with pytest.warns(AlignmentWarning) as record:
            collection = Collection(misaligned_data, header=misaligned_header)

        assert len(record) == 2
        assert ("Setting the header without an active geometry column.") in str(
            record[0].message
        )
        assert (
            "Misaligned header and data tables but `geost.config.validation.AUTO_ALIGN` is False."
        ) in str(record[1].message)

        assert isinstance(collection, Collection)
        assert isinstance(collection.header, gpd.GeoDataFrame)
        assert isinstance(collection.data, pd.DataFrame)
        assert_array_equal(collection.header["nr"], ["A", "B", "C"])
        assert_array_equal(collection.data["nr"], ["B", "B", "C", "C", "D", "D"])

        config.validation.reset_settings()  # Reset settings after the test

    @pytest.mark.unittest
    def test_init_from_misaligned_header_and_data(
        self, misaligned_header, misaligned_data
    ):
        with pytest.warns(AlignmentWarning) as record:
            collection = Collection(misaligned_data, header=misaligned_header)

        assert len(record) == 3
        assert ("Setting the header without an active geometry column.") in str(
            record[0].message
        )
        assert ("Data table contains entries not present in the header.") in str(
            record[1].message
        )
        assert ("Header table contains entries not present in the data.") in str(
            record[2].message
        )

        assert isinstance(collection, Collection)
        assert isinstance(collection.header, gpd.GeoDataFrame)
        assert isinstance(collection.data, pd.DataFrame)
        assert_array_equal(collection.header["nr"], ["B", "C", "D"])
        assert_array_equal(collection.data["nr"], ["B", "B", "C", "C", "D", "D"])

    @pytest.mark.unittest
    def test_init_from_misaligned_header(self, misaligned_header, misaligned_data):
        misaligned_data = misaligned_data[misaligned_data["nr"] != "D"]
        with pytest.warns(AlignmentWarning) as record:
            collection = Collection(misaligned_data, header=misaligned_header)

        assert len(record) == 2
        assert ("Setting the header without an active geometry column.") in str(
            record[0].message
        )
        assert ("Header table contains entries not present in the data.") in str(
            record[1].message
        )
        assert isinstance(collection, Collection)
        assert isinstance(collection.header, gpd.GeoDataFrame)
        assert isinstance(collection.data, pd.DataFrame)
        assert_array_equal(collection.header["nr"], ["B", "C"])
        assert_array_equal(collection.data["nr"], ["B", "B", "C", "C"])

    @pytest.mark.unittest
    def test_init_from_misaligned_data(self, misaligned_header, misaligned_data):
        misaligned_header = misaligned_header[misaligned_header["nr"] != "A"]
        with pytest.warns(AlignmentWarning) as record:
            collection = Collection(misaligned_data, header=misaligned_header)

        assert len(record) == 2
        assert ("Setting the header without an active geometry column.") in str(
            record[0].message
        )
        assert ("Data table contains entries not present in the header.") in str(
            record[1].message
        )
        assert isinstance(collection, Collection)
        assert isinstance(collection.header, gpd.GeoDataFrame)
        assert isinstance(collection.data, pd.DataFrame)
        assert_array_equal(collection.header["nr"], ["B", "C", "D"])
        assert_array_equal(collection.data["nr"], ["B", "B", "C", "C", "D", "D"])

    @pytest.mark.unittest
    def test_init_from_data_without_geometry(self, borehole_data):
        with pytest.warns() as record:
            collection = Collection(borehole_data.drop(columns=["x", "y"]))

        assert (
            str(record[0].message)
            == "Header is None, setting the header from the given data."
        )
        assert ("Setting the header without an active geometry column.") in str(
            record[1].message
        )

        assert isinstance(collection, Collection)
        assert isinstance(collection.header, gpd.GeoDataFrame)
        assert isinstance(collection.data, pd.DataFrame)
        assert not collection.header_has_geometry
        assert collection.vertical_datum is None
        assert collection._nr == "nr"
        assert_array_equal(collection.header.columns, ["nr", "surface", "end"])
        assert_array_equal(
            collection.data.columns, ["nr", "surface", "end", "top", "bottom", "lith"]
        )

    @pytest.mark.unittest
    def test_init_from_data_with_geometry(self, borehole_data):
        with pytest.warns() as record:
            collection = Collection(borehole_data)

        assert (
            str(record[0].message)
            == "Header is None, setting the header from the given data."
        )

        assert isinstance(collection, Collection)
        assert isinstance(collection.header, gpd.GeoDataFrame)
        assert isinstance(collection.data, pd.DataFrame)
        assert collection.header_has_geometry
        assert collection.vertical_datum is None
        assert collection._nr == "nr"
        assert_array_equal(
            collection.header.columns, ["nr", "x", "y", "surface", "end", "geometry"]
        )
        assert_array_equal(
            collection.data.columns,
            ["nr", "x", "y", "surface", "end", "top", "bottom", "lith"],
        )

    @pytest.mark.unittest
    def test_init_from_data_missing_survey_id_error(self, borehole_data):
        with pytest.raises(
            MissingSurveyIDError,
            match="DataFrame must contain a column identifying survey ID.",
        ):
            Collection(borehole_data.rename(columns={"nr": "invalid"}))

    @pytest.mark.unittest
    def test_init_from_dicts(self):
        data = {
            "nr": ["A", "A", "B", "B"],
            "top": [0, 0.5, 0, 0.5],
            "bottom": [0.5, 1, 0.5, 1],
            "lith": ["sand", "clay", "sand", "clay"],
        }
        header = {
            "nr": ["A", "B"],
            "surface": [0.2, 0.3],
            "geometry": [Point(1, 2), Point(3, 4)],
        }
        metadata = {"source": "test"}

        collection = Collection(data, header=header, metadata=metadata)

        assert isinstance(collection.data, pd.DataFrame)
        assert isinstance(collection.header, gpd.GeoDataFrame)
        assert collection.metadata == metadata
        assert collection.header_has_geometry

    @pytest.mark.unittest
    def test_init_from_header_and_data(self, borehole_data):
        header = borehole_data.drop_duplicates("nr").reset_index(drop=True)
        assert isinstance(
            header, pd.DataFrame
        )  # Just to be sure it is a DataFrame and not a GeoDataFrame

        with pytest.warns() as record:
            col1 = Collection(borehole_data, header=header)

        # TODO: `record[0]` has unexpected validation warning is thrown, check
        assert ("Setting the header without an active geometry column.") in str(
            record[0].message
        )

        assert isinstance(col1, Collection)
        assert isinstance(col1.header, gpd.GeoDataFrame)
        assert isinstance(col1.data, pd.DataFrame)
        assert not col1.header_has_geometry
        assert col1._nr == "nr"

        header = gpd.GeoDataFrame(
            header, geometry=gpd.points_from_xy(header["x"], header["y"]), crs=28992
        )
        col2 = Collection(borehole_data, header=header)
        assert col2.header_has_geometry
        assert (
            not col1.header_has_geometry
        )  # Make sure the attribute is not shared between instances

        with pytest.raises(
            MissingSurveyIDError,
            match="Header table must contain a column identifying the survey IDs",
        ):
            Collection(borehole_data, header=header.rename(columns={"nr": "invalid"}))

        with pytest.warns(
            UserWarning,
            match="Header and data positional columns did not match. Renamed columns in header",
        ):
            col = Collection(
                borehole_data, header=header.rename(columns={"nr": "bro_id"})
            )
            # bro_id is a valid survey ID name, but different names in header and data
            # cause a rename in the header
        assert col.positional_columns["nr"] == "nr"
        assert col.header.columns[0] == "nr"

    @pytest.mark.unittest
    def test_init_empty(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            collection = Collection()  # Should not raise warnings

        assert isinstance(collection, Collection)
        assert collection.header.empty
        assert collection.data.empty
        assert not collection.header_has_geometry
        assert collection._nr is None

        collection = Collection(pd.DataFrame())
        assert isinstance(collection, Collection)
        assert collection.header.empty
        assert collection.data.empty
        assert not collection.header_has_geometry
        assert collection._nr is None

        collection = Collection(pd.DataFrame(), header=pd.DataFrame())
        assert isinstance(collection, Collection)
        assert collection.header.empty
        assert collection.data.empty
        assert not collection.header_has_geometry
        assert collection._nr is None

    @pytest.mark.unittest
    def test_init_only_header(self, borehole_data):
        header = borehole_data.drop_duplicates("nr").reset_index(drop=True)
        with pytest.raises(
            ValueError,
            match="Header was provided but data is None. A header cannot exist without a corresponding data table",
        ):
            Collection(header=header)

    @pytest.mark.unittest
    def test_init_only_metadata(self):
        metadata = {"source": "test"}
        collection = Collection(metadata=metadata)
        assert collection.metadata == metadata
        assert collection.empty

    @pytest.mark.unittest
    def test_repr(self, borehole_collection):
        repr_str = repr(borehole_collection)
        expected = [
            "<geost.Collection>",
            "header (rows, columns)",
            "data (rows, columns)",
            "Positional columns:",
            "nr",
            "surface",
            "end",
            "x",
            "y",
            "top",
            "bottom",
            "geometry",
            "lith",
            "crs:",
            "vertical datum: NAP height",
        ]

        assert isinstance(repr_str, str)
        for line in expected:
            assert line in repr_str

    @pytest.mark.unittest
    def test_empty_collection_repr(self):
        collection = Collection()
        repr_str = repr(collection)
        assert isinstance(repr_str, str)
        assert "Positional columns:\n  <empty>\nData columns:\n  <empty>\n" in repr_str

    @pytest.mark.unittest
    def test_header_setter_with_align(self, borehole_collection):
        config.validation.reset_settings()  # Ensure default settings
        config.validation.AUTO_ALIGN = True

        og_crs = borehole_collection.crs
        og_vertical_datum = borehole_collection.vertical_datum
        header = borehole_collection.header.copy()
        header["nr"] = ["A", "B", "C", "D", "F"]  # F is not in data, E is missing

        with pytest.warns(AlignmentWarning) as record:
            borehole_collection.header = header

        assert len(record) == 1
        assert ("Header table contains entries not present in the data.") in str(
            record[0].message
        )
        assert_array_equal(borehole_collection.header["nr"], ["A", "B", "C", "D"])
        assert_array_equal(
            borehole_collection.data["nr"].unique(), ["A", "B", "C", "D"]
        )
        assert borehole_collection.crs == og_crs
        assert borehole_collection.vertical_datum == og_vertical_datum
        config.validation.reset_settings()  # Reset settings after test

    @pytest.mark.unittest
    def test_header_setter_without_align(self, borehole_collection):
        config.validation.reset_settings()  # Ensure default settings
        config.validation.AUTO_ALIGN = False

        header = borehole_collection.header.copy()
        header["nr"] = ["A", "B", "C", "D", "F"]  # F is not in data, E is missing

        with pytest.warns(AlignmentWarning) as record:
            borehole_collection.header = header

        assert len(record) == 1
        assert (
            "Misaligned header and data tables but `geost.config.validation.AUTO_ALIGN` is False."
        ) in str(record[0].message)

        assert_array_equal(borehole_collection.header["nr"], ["A", "B", "C", "D", "F"])
        assert_array_equal(
            borehole_collection.data["nr"].unique(), ["A", "B", "C", "D", "E"]
        )
        config.validation.reset_settings()  # Reset settings after test

    @pytest.mark.unittest
    def test_data_setter_with_align(self, borehole_collection):
        config.validation.reset_settings()  # Ensure default settings
        config.validation.AUTO_ALIGN = True

        og_crs = borehole_collection.crs
        og_vertical_datum = borehole_collection.vertical_datum
        borehole_collection.header["nr"] = [
            "A",
            "B",
            "C",
            "D",
            "F",
        ]  # F is not in data, E is missing
        data = borehole_collection.data.copy()

        with pytest.warns(AlignmentWarning) as record:
            borehole_collection.data = data

        assert len(record) == 2
        assert ("Data table contains entries not present in the header.") in str(
            record[0].message
        )
        assert ("Header table contains entries not present in the data.") in str(
            record[1].message
        )
        assert_array_equal(borehole_collection.header["nr"], ["A", "B", "C", "D", "E"])
        assert_array_equal(
            borehole_collection.data["nr"].unique(), ["A", "B", "C", "D", "E"]
        )
        assert borehole_collection.crs is not None
        assert borehole_collection.crs == og_crs
        assert borehole_collection.vertical_datum == og_vertical_datum
        config.validation.reset_settings()  # Reset settings after test

    @pytest.mark.unittest
    def test_data_setter_without_align(self, borehole_collection):
        config.validation.reset_settings()  # Ensure default settings
        config.validation.AUTO_ALIGN = False

        borehole_collection.header["nr"] = [
            "A",
            "B",
            "C",
            "D",
            "F",
        ]  # F is not in data, E is missing
        data = borehole_collection.data.copy()

        with pytest.warns(AlignmentWarning) as record:
            borehole_collection.data = data

        assert len(record) == 1
        assert (
            "Misaligned header and data tables but `geost.config.validation.AUTO_ALIGN` is False."
        ) in str(record[0].message)

        assert_array_equal(borehole_collection.header["nr"], ["A", "B", "C", "D", "F"])
        assert_array_equal(
            borehole_collection.data["nr"].unique(), ["A", "B", "C", "D", "E"]
        )
        config.validation.reset_settings()  # Reset settings after test

    @pytest.mark.unittest
    def test_synchronize_tables_inner(self, misaligned_header, misaligned_data):
        config.validation.reset_settings()  # Ensure default settings
        config.validation.AUTO_ALIGN = False

        col = Collection(misaligned_data, header=misaligned_header)
        # Before: misaligned Collection
        assert_array_equal(col.header["nr"], ["A", "B", "C"])
        assert_array_equal(col.data["nr"].unique(), ["B", "C", "D"])

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            col.synchronize_tables(how="inner")

        # After: synchronized Collection
        assert_array_equal(col.header["nr"], ["B", "C"])
        assert_array_equal(col.data["nr"].unique(), ["B", "C"])

    @pytest.mark.unittest
    def test_synchronize_tables_header(self, misaligned_header, misaligned_data):
        config.validation.reset_settings()  # Ensure default settings
        config.validation.AUTO_ALIGN = False

        col = Collection(misaligned_data, header=misaligned_header)
        # Before: misaligned Collection
        assert_array_equal(col.header["nr"], ["A", "B", "C"])
        assert_array_equal(col.data["nr"].unique(), ["B", "C", "D"])

        with pytest.warns(AlignmentWarning) as record:
            col.synchronize_tables(how="header")

        assert len(record) == 1
        assert ("Header table contains entries not present in the data.") in str(
            record[0].message
        )
        # After: synchronized Collection
        assert_array_equal(col.header["nr"], ["B", "C"])
        assert_array_equal(col.data["nr"].unique(), ["B", "C"])

    @pytest.mark.unittest
    def test_synchronize_tables_data(self, misaligned_header, misaligned_data):
        config.validation.reset_settings()  # Ensure default settings
        config.validation.AUTO_ALIGN = False

        col = Collection(misaligned_data, header=misaligned_header)
        # Before: misaligned Collection
        assert_array_equal(col.header["nr"], ["A", "B", "C"])
        assert_array_equal(col.data["nr"].unique(), ["B", "C", "D"])

        with pytest.warns(AlignmentWarning) as record:
            col.synchronize_tables(how="data")

        assert len(record) == 2
        assert ("Data table contains entries not present in the header.") in str(
            record[0].message
        )
        assert ("Header table contains entries not present in the data.") in str(
            record[1].message
        )
        # After: synchronized Collection
        assert_array_equal(col.header["nr"], ["B", "C", "D"])
        assert_array_equal(col.data["nr"].unique(), ["B", "C", "D"])
        config.validation.reset_settings()  # Ensure default settings

    @pytest.mark.unittest
    def test_synchronize_tables_error(self, borehole_collection):
        borehole_collection.synchronize_tables()  # Aligned Collection nothing should happen

        with pytest.raises(ValueError, match="Invalid value"):
            borehole_collection.synchronize_tables(how="invalid")

    @pytest.mark.unittest
    def test_header_to_data_index(self, borehole_collection):
        index_map = borehole_collection.header_to_data_index
        assert isinstance(index_map, pd.Series)
        assert index_map.index.equals(borehole_collection.header.index)
        assert all(
            isinstance(idx, tuple) for idx in index_map.values
        )  # Check that all values are tuples (May become pd.RangeIndex in future versions)

        # Check that the ranges correspond to the correct rows in the data table
        range_check = []
        for header_idx, data_range in index_map.items():
            header_id = borehole_collection.header.loc[header_idx, "nr"]
            data = borehole_collection.data.loc[
                pd.RangeIndex(start=data_range[0], stop=data_range[1]), "nr"
            ]
            range_check.append(len(data))
            assert all(data == header_id)
        assert range_check == [5, 5, 5, 5, 5]  # Each borehole has 5 data points

    @pytest.mark.unittest
    def test_positional_columns(self, borehole_collection):
        positional_columns = borehole_collection.positional_columns
        assert isinstance(positional_columns, dict)
        for key, value in positional_columns.items():
            assert (
                value in borehole_collection.header.columns
                or value in borehole_collection.data.columns
            )

    @pytest.mark.unittest
    def test_rename_positional_columns(self, borehole_collection):
        borehole_collection.rename_positional_columns(
            {"x": "Longitude", "y": "Latitude"}
        )
        positional_columns = borehole_collection.positional_columns
        assert "Longitude" in positional_columns.values()
        assert "Latitude" in positional_columns.values()

    @pytest.mark.unittest
    def test_copy(self, borehole_collection):
        copy_collection = borehole_collection.copy()
        # Checks that memory addresses are different
        assert copy_collection is not borehole_collection
        # But our own __eq__ method should consider them equal
        assert copy_collection == borehole_collection

    @pytest.mark.unittest
    def test_get(self, borehole_collection):
        selection = borehole_collection.get("A")
        assert selection.header.iloc[0, 0] == "A"
        assert_array_equal(selection.data["nr"].unique(), ["A"])

        selection = borehole_collection.get(["A", "B"])
        assert list(selection.header["nr"].unique()) == ["A", "B"]
        assert_array_equal(selection.data["nr"].unique(), ["A", "B"])

    @pytest.mark.unittest
    @pytest.mark.parametrize("missing", [None, np.nan])
    def test_get_missing_values(self, borehole_collection, missing):
        borehole_collection.header["group"] = ["x", "x", None, "y", None]
        selection = borehole_collection.get(missing, column="group")
        assert list(selection.header["nr"]) == ["C", "E"]

    @pytest.mark.unittest
    def test_rename(self, borehole_collection):
        result = borehole_collection.rename({"x": "xco"})
        assert isinstance(result, Collection)
        assert result.positional_columns == {
            "nr": "nr",
            "surface": "surface",
            "end": "end",
            "x": "xco",
            "y": "y",
            "top": "top",
            "depth": "bottom",
        }
        assert_array_equal(
            result.header.columns, ["nr", "xco", "y", "surface", "end", "geometry"]
        )
        assert_array_equal(
            result.data.columns,
            ["nr", "xco", "y", "surface", "end", "top", "bottom", "lith"],
        )

    @pytest.mark.unittest
    def test_rename_inplace(self, borehole_collection):
        assert borehole_collection.rename({"x": "xco"}, inplace=True) is None
        assert borehole_collection.positional_columns == {
            "nr": "nr",
            "surface": "surface",
            "end": "end",
            "x": "xco",
            "y": "y",
            "top": "top",
            "depth": "bottom",
        }
        assert_array_equal(
            borehole_collection.header.columns,
            ["nr", "xco", "y", "surface", "end", "geometry"],
        )
        assert_array_equal(
            borehole_collection.data.columns,
            ["nr", "xco", "y", "surface", "end", "top", "bottom", "lith"],
        )

    @pytest.mark.unittest
    def test_rename_error(self, borehole_collection):
        result = borehole_collection.rename(
            {"not_existing_column": "xco"}, ignore_errors=True
        )
        assert isinstance(result, Collection)
        assert id(result) != id(borehole_collection)
        assert result.positional_columns == borehole_collection.positional_columns
        assert_array_equal(result.header.columns, borehole_collection.header.columns)
        assert_array_equal(result.data.columns, borehole_collection.data.columns)

        with pytest.raises(
            KeyError,
            match=re.escape("['not_existing_column'] not found in header and data."),
        ):
            borehole_collection.rename({"not_existing_column": "xco"})

    @pytest.mark.unittest
    def test_add_header_column_to_data(self, borehole_collection):
        borehole_collection.header["test_data"] = [
            i for i in range(len(borehole_collection.header))
        ]
        borehole_collection.add_header_column_to_data("test_data")
        assert_array_equal(
            borehole_collection.data["test_data"], np.repeat([0, 1, 2, 3, 4], 5)
        )

    # TODO: elaborate testing of vertical datum transformations, including edge cases and error handling
    @pytest.mark.unittest
    def test_set_vertical_datum(
        self, borehole_collection, borehole_collection_mixed_vdat
    ):
        # Uniform vertical datum setting
        borehole_collection.set_vertical_datum(None)
        assert borehole_collection.vertical_datum is None
        borehole_collection.set_vertical_datum(5709)
        assert borehole_collection.vertical_datum == 5709

        # Mixed vertical datum setting
        borehole_collection_mixed_vdat.set_vertical_datum(5709)
        assert borehole_collection_mixed_vdat.vertical_datum == 5709
        # Cant assert with ordered array because a set is used in the function
        assert -2.23 in borehole_collection_mixed_vdat.header["surface"].values
        borehole_collection_mixed_vdat.set_vertical_datum(None)
        assert borehole_collection_mixed_vdat.vertical_datum is None

    @pytest.mark.unittest
    def test_set_vertical_datum_not_inplace(self, borehole_collection):
        borehole_collection.header["vertical_datum"] = "EPSG:5709"
        original = borehole_collection.vertical_datum
        new = borehole_collection.set_vertical_datum(None, inplace=False)
        assert new.vertical_datum is None
        assert borehole_collection.vertical_datum == original
        assert (borehole_collection.header["vertical_datum"] == "EPSG:5709").all()

    @pytest.mark.unittest
    def test_to_vertical_datum(self, borehole_collection):
        original_header = borehole_collection.header.copy()
        original_data = borehole_collection.data.copy()

        # Test not inplace simple transformation of vertical datum
        borehole_collection_t = borehole_collection.to_vertical_datum(
            5710, inplace=False
        )
        assert np.isclose(
            borehole_collection_t.header["surface"] - original_header["surface"], 2.33
        ).all()
        assert np.isclose(
            borehole_collection_t.data["surface"] - original_data["surface"], 2.33
        ).all()
        assert borehole_collection_t.vertical_datum == 5710

        # Test inplace transformation of simple vertical datum
        borehole_collection.to_vertical_datum(5710)
        assert np.isclose(
            borehole_collection.header["surface"] - original_header["surface"], 2.33
        ).all()
        assert np.isclose(
            borehole_collection.data["surface"] - original_data["surface"], 2.33
        ).all()
        assert borehole_collection.vertical_datum == 5710

    @pytest.mark.unittest
    def test_set_crs(self, borehole_collection):
        # Test inplace setting of CRS
        borehole_collection.set_crs(None, allow_override=True)
        assert borehole_collection.crs is None
        borehole_collection.set_crs(28992)
        assert borehole_collection.crs == 28992

        # Test not inplace setting of CRS
        original = borehole_collection.crs
        new = borehole_collection.set_crs(4326, allow_override=True, inplace=False)
        assert new.crs == 4326
        assert borehole_collection.crs == original

    @pytest.mark.unittest
    def test_to_crs(self, borehole_collection):
        # Test inplace transformation of CRS
        assert borehole_collection.crs == 28992
        borehole_collection.to_crs(4326)
        assert borehole_collection.crs == 4326
        assert borehole_collection.header["x"].between(3.31, 3.32).all()
        assert borehole_collection.data["x"].between(3.31, 3.32).all()
        assert borehole_collection.header["y"].between(47.97, 47.98).all()
        assert borehole_collection.data["y"].between(47.97, 47.98).all()

        # Test not inplace transformation of CRS
        original = borehole_collection.crs
        new = borehole_collection.to_crs(28992, inplace=False)
        assert new.crs == 28992
        assert borehole_collection.crs == original

    @pytest.mark.unittest
    def test_to_crs_not_set(self, borehole_collection):
        # Test transformation of CRS when CRS is not set
        borehole_collection.set_crs(None, allow_override=True)
        with pytest.raises(
            ValueError,
            match="Cannot transform horizontal reference because the current CRS of the collection is not set. Use the method 'set_crs' to set the CRS first.",
        ):
            borehole_collection.to_crs(4326)

    @pytest.mark.unittest
    def test_to_crs_with_inclined(self, nlog_borehole_collection):
        cores = nlog_borehole_collection
        assert cores.crs == 28992
        cores.to_crs(4326, xbot="x_bot", ybot="y_bot")
        assert cores.crs == 4326
        assert_array_almost_equal(
            cores.header["x"], [3.51911014, 3.63322396, 3.55927225]
        )
        assert_array_almost_equal(
            cores.header["y"], [55.68101879, 55.53488486, 55.46724899]
        )
        assert cores.data["x"].between(3.51, 3.64).all()
        assert cores.data["y"].between(55.46, 55.69).all()
        assert cores.data["x_bot"].between(3.51, 3.64).all()
        assert cores.data["y_bot"].between(55.46, 55.69).all()

    @pytest.mark.unittest
    def test_reset_header(self, borehole_collection):
        borehole_collection.reset_header()
        assert borehole_collection.crs == 28992

    @pytest.mark.unittest
    def test_select_within_bbox(self, borehole_collection):
        selected = borehole_collection.select_within_bbox(1.5, 1.5, 3.5, 5)
        assert isinstance(selected, Collection)
        assert all(selected.header["nr"].unique() == ["A", "D"])
        assert all(selected.data["nr"].unique() == ["A", "D"])

        with pytest.raises(
            MissingGeometryError,
            match="Method 'select_within_bbox' requires a header with a valid geometry column.",
        ):
            borehole_collection.header = borehole_collection.header.drop(
                columns="geometry"
            )
            borehole_collection.select_within_bbox(1.5, 1.5, 3.5, 5)

    @pytest.mark.unittest
    def test_select_with_points(self, borehole_collection):
        selection_points = [Point(1, 1), Point(4, 4), Point(1, 4), Point(4, 1)]
        selection_gdf = gpd.GeoDataFrame(
            {"id": [0, 1, 2, 3]}, geometry=selection_points
        )
        selection = borehole_collection.select_with_points(selection_gdf, 1.1)
        assert selection.n_points == 3

        selection_inverted = borehole_collection.select_with_points(
            selection_gdf, 1.1, invert=True
        )
        assert selection_inverted.n_points == 2

        with pytest.raises(
            MissingGeometryError,
            match="Method 'select_with_points' requires a header with a valid geometry column.",
        ):
            borehole_collection.header = borehole_collection.header.drop(
                columns="geometry"
            )
            borehole_collection.select_with_points(selection_gdf, 1.1)

    @pytest.mark.unittest
    def test_select_with_lines(self, borehole_collection):
        selection_lines = [LineString([[1, 1], [5, 5]]), LineString([[1, 5], [5, 1]])]
        selection_gdf = gpd.GeoDataFrame({"id": [0, 1]}, geometry=selection_lines)
        selection = borehole_collection.select_with_lines(selection_gdf, 0.6)
        assert selection.n_points == 2
        selection_inverted = borehole_collection.select_with_lines(
            selection_gdf, 0.6, invert=True
        )
        assert selection_inverted.n_points == 3

        with pytest.raises(
            MissingGeometryError,
            match="Method 'select_with_lines' requires a header with a valid geometry column.",
        ):
            borehole_collection.header = borehole_collection.header.drop(
                columns="geometry"
            )
            borehole_collection.select_with_lines(selection_gdf, 0.6)

    @pytest.mark.unittest
    def test_select_within_polygons(self, borehole_collection):
        selection_polygon = [Polygon(((2, 1), (5, 4), (4, 5), (1, 3)))]
        selection_gdf = gpd.GeoDataFrame({"id": [0]}, geometry=selection_polygon)

        selection = borehole_collection.select_within_polygons(selection_gdf)
        assert selection.n_points == 1

        selection_inverted = borehole_collection.select_within_polygons(
            selection_gdf, invert=True
        )
        assert selection_inverted.n_points == 4

        selection_buffer = borehole_collection.select_within_polygons(
            selection_gdf, buffer=0.7
        )
        assert selection_buffer.n_points == 2

        selection_inverted_buffer = borehole_collection.select_within_polygons(
            selection_gdf, buffer=0.7, invert=True
        )
        assert selection_inverted_buffer.n_points == 3

        with pytest.raises(
            MissingGeometryError,
            match="Method 'select_within_polygons' requires a header with a valid geometry column.",
        ):
            borehole_collection.header = borehole_collection.header.drop(
                columns="geometry"
            )
            borehole_collection.select_within_polygons(selection_gdf, 0.6)

    @pytest.mark.unittest
    def test_find_point_pairs(self, borehole_collection):
        selection_points = [Point(1, 1), Point(4, 4), Point(1, 4), Point(4, 1)]
        selection_gdf = gpd.GeoDataFrame(
            {"id": [0, 1, 2, 3]}, geometry=selection_points
        )

        # Return variant
        pairs = borehole_collection.find_point_pairs(
            selection_gdf, 1.1, return_distance=True
        )
        assert len(pairs) == 3

        # In-Place variant
        borehole_collection.find_point_pairs(
            selection_gdf, 1.1, return_distance=True, include_in_header=True
        )
        assert "points_in_range" in borehole_collection.header.columns

    @pytest.mark.unittest
    def test_spatial_join(self, borehole_collection):
        label_gdf = gpd.GeoDataFrame(
            {"id": [1]}, geometry=[Polygon(((2, 1), (5, 4), (4, 5), (1, 4)))], crs=28992
        )
        # Return variant
        output = borehole_collection.spatial_join(label_gdf, "id")
        assert isinstance(output, gpd.GeoDataFrame)
        assert "id" in output.columns
        assert output.shape == (2, 7)

        # In-place variant
        borehole_collection.spatial_join(label_gdf, "id", include_in_header=True)
        assert "id" in borehole_collection.header.columns
        assert borehole_collection.header.shape == (5, 7)

        with pytest.raises(
            ValueError,
            match="The 'how' parameter is not allowed when include_in_header is True.",
        ):
            borehole_collection.spatial_join(
                label_gdf, "id", how="left", include_in_header=True
            )

        with pytest.raises(
            MissingGeometryError,
            match="Method 'spatial_join' requires a header with a valid geometry column.",
        ):
            borehole_collection.header = borehole_collection.header.drop(
                columns="geometry"
            )
            borehole_collection.spatial_join(label_gdf, "id")

    @pytest.mark.unittest
    def test_select_by_elevation(self, borehole_collection):
        selected = borehole_collection.select_by_elevation(top_min=0, top_max=0.25)
        assert isinstance(selected, Collection)
        assert_array_equal(selected.header["nr"], ["A", "C", "D"])
        assert_array_equal(selected.data["nr"].unique(), ["A", "C", "D"])
        assert selected.data.shape == (15, 8)

        selected = borehole_collection.select_by_elevation(end_max=-3, end_min=-4)
        assert_array_equal(selected.header["nr"], ["A", "B", "E"])
        assert_array_equal(selected.data["nr"].unique(), ["A", "B", "E"])
        assert selected.data.shape == (15, 8)

        # Test same selection with end column missing, will be computed from data and added
        # to header, result must be the same.
        selected = borehole_collection.select_by_elevation(end_max=-3, end_min=-4)
        assert_array_equal(selected.header["nr"], ["A", "B", "E"])
        assert_array_equal(selected.data["nr"].unique(), ["A", "B", "E"])
        assert selected.data.shape == (15, 8)

    @pytest.mark.unittest
    def test_select_by_length(self, borehole_collection):
        sel = borehole_collection.select_by_length(min_length=3.5, max_length=5.0)
        assert_array_equal(sel.header["nr"], ["A", "B"])
        assert_array_equal(sel.data["nr"].unique(), ["A", "B"])
        assert sel.data.shape == (10, 8)

        # Test same selection with end column missing, will be computed from data and added
        # to header, result must be the same.
        sel = borehole_collection.select_by_length(min_length=3.5, max_length=5.0)
        assert_array_equal(sel.header["nr"], ["A", "B"])
        assert_array_equal(sel.data["nr"].unique(), ["A", "B"])
        assert sel.data.shape == (10, 8)

    @pytest.mark.unittest
    def test_select_by_values(self, borehole_collection, cpt_collection):
        selected = borehole_collection.select_by_values("lith", ["V", "K"], how="or")
        assert_array_equal(selected.data["nr"].unique(), ["A", "B", "C", "D"])
        assert selected.data.shape == (20, 8)
        selected = borehole_collection.select_by_values("lith", ["V", "K"], how="and")
        assert_array_equal(selected.data["nr"].unique(), ["B", "D"])
        assert selected.data.shape == (10, 8)

        selected = borehole_collection.select_by_values(
            "lith", ["V", "K"], how="and", invert=True
        )
        assert_array_equal(selected.data["nr"].unique(), ["A", "C", "E"])
        assert selected.data.shape == (15, 8)

        selected = cpt_collection.select_by_values("qc", slice(15, 20))
        assert_array_equal(selected.data["nr"].unique(), ["b"])
        assert selected.data.shape == (10, 9)

    @pytest.mark.unittest
    def test_slice_depth_interval(self, borehole_collection, cpt_collection):
        # Test slicing with respect to depth below the surface.
        upper, lower = 0.6, 2.4
        sliced = borehole_collection.slice_depth_interval(upper, lower)
        assert isinstance(sliced, Collection)
        assert sliced.header.shape == (5, 6)
        assert sliced.data.shape == (14, 8)

        # Test slicing with respect to a vertical reference plane.
        nap_upper, nap_lower = -2, -3
        sliced = borehole_collection.slice_depth_interval(
            nap_upper, nap_lower, relative_to_vertical_reference=True
        )
        assert sliced.header.shape == (5, 6)
        assert sliced.data.shape == (11, 8)

        # Test slices that return empty objects.
        empty_slice = borehole_collection.slice_depth_interval(-2, -1)
        assert empty_slice.header.empty
        assert empty_slice.data.empty

        with pytest.raises(
            MissingDepthError,
            match="Method 'slice_depth_interval' requires depth information in the DataFrame.",
        ):
            borehole_collection.data = borehole_collection.data.drop(columns=["bottom"])
            borehole_collection.slice_depth_interval(0.6, 2.4)

        sliced = cpt_collection.slice_depth_interval(0.6, 4.4)
        assert isinstance(sliced, Collection)
        assert sliced.header.shape == (2, 6)
        assert sliced.data.shape == (11, 9)

        with pytest.raises(
            MissingDepthError,
            match="Method 'slice_depth_interval' requires depth information in the DataFrame.",
        ):
            cpt_collection.data = cpt_collection.data.drop(columns=["depth"])
            cpt_collection.slice_depth_interval(0.6, 4.4)

    @pytest.mark.unittest
    def test_slice_by_values(self, borehole_collection, cpt_collection):
        sliced = borehole_collection.slice_by_values("lith", "Z")
        assert_array_equal(sliced.header["nr"], ["A", "C", "D", "E"])
        assert np.all(sliced.data["lith"] == "Z")
        assert sliced.data.shape == (10, 8)
        assert sliced.n_points == 4

        sliced = borehole_collection.slice_by_values("lith", "Z", invert=True)
        assert_array_equal(sliced.header["nr"], ["A", "B", "C", "D"])
        assert ~np.any(sliced.data["lith"] == "Z")
        assert sliced.data.shape == (15, 8)
        assert sliced.n_points == 4

        sliced = cpt_collection.slice_by_values("qc", slice(15, 20))
        assert_array_equal(sliced.header["nr"], ["b"])
        assert sliced.data["qc"].between(15, 20, inclusive="both").all()
        assert sliced.data.shape == (8, 9)

    @pytest.mark.unittest
    def test_select_by_condition(self, borehole_collection):
        # same selection with this method is used in test_data_objects
        selected = borehole_collection.select_by_condition(
            borehole_collection.data["lith"] == "V"
        )
        assert isinstance(selected, Collection)
        assert_array_equal(selected.header["nr"], ["B", "D"])
        assert (selected.data["lith"] == "V").all()
        assert selected.data.shape == (4, 8)

        selected = borehole_collection.select_by_condition(
            borehole_collection.data["lith"] == "V", invert=True
        )
        assert_array_equal(selected.header["nr"], ["A", "B", "C", "D", "E"])
        assert not (selected.data["lith"] == "V").any()
        assert selected.data.shape == (21, 8)

        selected = borehole_collection.select_by_condition(
            (borehole_collection.data["lith"] == "V")
            & (borehole_collection.data["bottom"] <= 2.5)
        )
        assert isinstance(selected, Collection)
        assert_array_equal(selected.header["nr"], ["B", "D"])
        assert (selected.data["lith"] == "V").all()
        assert (selected.data["bottom"] <= 2.5).all()
        assert selected.data.shape == (3, 8)

    @pytest.mark.unittest
    def test_to_geoparquet(self, borehole_collection, tmp_path):
        outfile = tmp_path / r"test_export.geoparquet"
        borehole_collection.to_geoparquet(outfile)
        assert outfile.is_file()

    @pytest.mark.unittest
    def test_to_shape(self, borehole_collection, tmp_path):
        outfile = tmp_path / r"test_export.shp"
        borehole_collection.to_shape(outfile)
        assert outfile.is_file()

    @pytest.mark.unittest
    def test_to_geopackage(self, borehole_collection, tmp_path):
        outfile = tmp_path / r"test_export.gpkg"
        borehole_collection.to_geopackage(outfile)

        # Check that the exported geopackage contains the expected layers and geometry types
        assert outfile.is_file()
        layers = gpd.list_layers(outfile)
        assert_array_equal(layers["name"], ["header", "data", "attributes"])
        assert_equal(layers["geometry_type"][0], "Point")
        assert_array_equal(layers["geometry_type"].isna(), [False, True, True])

    @pytest.mark.unittest
    def test_to_parquet(self, borehole_collection, tmp_path):
        outfile = tmp_path / r"test_export.parquet"

        # Add extra column to header and some metadata
        borehole_collection.header["extra"] = "test"
        borehole_collection.metadata = {"test_key": "test_value"}

        # Export to parquet and reload to check persistence of extra column
        borehole_collection.to_parquet(outfile)
        reloaded = geost.read_table(outfile)
        assert reloaded == borehole_collection

    @pytest.mark.unittest
    def test_to_csv(self, borehole_collection, tmp_path):
        outfile = tmp_path / r"test_export.csv"

        # Add extra column to header and some metadata
        borehole_collection.header["extra"] = "test"
        borehole_collection.metadata = {"test_key": "test_value"}

        # Export to csv and reload to check persistence of extra column
        borehole_collection.to_csv(outfile)
        reloaded = geost.read_table(outfile)
        assert reloaded == borehole_collection

    @pytest.mark.unittest
    def test_to_pyvista_cylinders(self, borehole_collection):
        # More detailed tests are in TestLayeredData in test_data_objects.py
        cylinders = borehole_collection.to_pyvista_cylinders("lith", radius=0.1)
        assert isinstance(cylinders, pv.MultiBlock)

    @pytest.mark.unittest
    def test_to_pyvista_grid(self, borehole_collection):
        # More detailed tests are in TestLayeredData in test_data_objects.py
        grid = borehole_collection.to_pyvista_grid("lith")
        assert isinstance(grid, pv.UnstructuredGrid)

    @pytest.mark.unittest
    def test_calculate_gradient(self, borehole_collection):
        rng = np.random.default_rng(12)
        borehole_collection.data["value"] = rng.random(len(borehole_collection.data))

        result = borehole_collection.calculate_gradient("value")
        assert "value_gradient" not in borehole_collection.data.columns
        assert_array_almost_equal(
            result.data["value_gradient"],
            [
                0.0,
                0.92790465,
                -0.89109713,
                -0.00911725,
                0.20070333,
                0.0,
                0.73317416,
                -0.58459617,
                0.82234736,
                -0.05454126,
                0.0,
                0.59848792,
                -0.57948652,
                0.15110368,
                0.12226237,
                0.0,
                0.02421745,
                0.70672325,
                -1.0288394,
                -0.1181348,
                0.0,
                0.46018038,
                -0.03662743,
                -0.06547827,
                -1.35982384,
            ],
        )

        borehole_collection.calculate_gradient(
            "value", use_mid_depth=False, inplace=True, output_column="gradient"
        )
        assert_array_almost_equal(
            borehole_collection.data["gradient"],
            [
                0.0,
                0.99418355,
                -0.75743256,
                -0.00835748,
                0.34119566,
                0.0,
                0.73317416,
                -0.42720489,
                1.30204999,
                -0.04772361,
                0.0,
                1.34659782,
                -0.39510444,
                0.16789298,
                0.09349475,
                0.0,
                0.02075781,
                0.76561685,
                -0.95535087,
                -0.14176176,
                0.0,
                0.39444033,
                -0.03967971,
                -0.06080125,
                -1.63178861,
            ],
        )
        with pytest.raises(KeyError):
            borehole_collection.calculate_gradient("missing_column")

    @pytest.mark.parametrize(
        "collection, column, value, expected_column, expected_thickness",
        [
            (
                "borehole_collection",
                "lith",
                "Z",
                "Z_thickness",
                [2.2, np.nan, 2.6, 0.5, 3.0],
            ),
            (
                "borehole_collection",
                "lith",
                ["L", "Z"],
                "L,Z_thickness",
                [2.2, np.nan, 2.6, 0.5, 3.0],
            ),
            (
                "cpt_collection",
                "qc",
                slice(0.7, 13),
                "qc[0.7:13]_thickness",
                [2, 1],
            ),
        ],
        ids=["string", "list", "slice"],
    )
    def test_get_cumulative_thickness(
        self, collection, column, value, expected_column, expected_thickness, request
    ):
        collection = request.getfixturevalue(collection)

        thickness = collection.get_cumulative_thickness(column, value)
        assert isinstance(thickness, pd.Series)

        collection.get_cumulative_thickness(column, value, include_in_header=True)
        assert_array_almost_equal(
            collection.header[expected_column], expected_thickness
        )

    @pytest.mark.parametrize(
        "collection, column, value, expected_column, expected_tops",
        [
            (
                "borehole_collection",
                "lith",
                "V",
                "V_top",
                [np.nan, 1.2, np.nan, 0.5, np.nan],
            ),
            (
                "borehole_collection",
                "lith",
                ["Z", "V"],
                "Z,V_top",
                [1.5, 1.2, 2.9, 0.5, 0.0],
            ),
            (
                "cpt_collection",
                "qc",
                slice(0.7, 18),
                "qc[0.7:18]_top",
                [8.0, 0.0],
            ),
        ],
        ids=["string", "list", "slice"],
    )
    def test_get_layer_top(
        self, collection, column, value, expected_column, expected_tops, request
    ):
        collection = request.getfixturevalue(collection)

        tops = collection.get_layer_top(column, value)
        assert isinstance(tops, pd.Series)

        collection.get_layer_top(column, value, include_in_header=True)
        assert_array_almost_equal(collection.header[expected_column], expected_tops)

    @pytest.mark.parametrize(
        "collection, column, value, expected_column, expected_base",
        [
            (
                "borehole_collection",
                "lith",
                "V",
                "V_base",
                [np.nan, 3.1, np.nan, 2.5, np.nan],
            ),
            (
                "borehole_collection",
                "lith",
                ["Z", "V"],
                "Z,V_base",
                [3.7, 3.1, 5.5, 3.0, 3.0],
            ),
            (
                "cpt_collection",
                "qc",
                slice(0.7, 18),
                "qc[0.7:18]_base",
                [10, 5],
            ),
        ],
        ids=["string", "list", "slice"],
    )
    def test_get_layer_base(
        self, collection, column, value, expected_column, expected_base, request
    ):
        collection = request.getfixturevalue(collection)

        base = collection.get_layer_base(column, value)
        assert isinstance(base, pd.Series)

        collection.get_layer_base(column, value, include_in_header=True)
        assert_array_almost_equal(collection.header[expected_column], expected_base)

    @pytest.mark.unittest
    def test_compute_discretized_fractions(self, borehole_collection):
        result = borehole_collection.compute_discretized_fractions(
            column="lith", discretization=[0.5, 1, 2]
        )
        assert isinstance(result, type(borehole_collection))

    @pytest.mark.unittest
    def test_aggregate_consecutive_layers(self, borehole_collection):
        # return variant
        combined = borehole_collection.aggregate_consecutive_layers("lith")

        # inplace variant
        borehole_collection.aggregate_consecutive_layers("lith", inplace=True)
        assert_array_equal(
            borehole_collection.data["lith"],
            ["K", "Z", "K", "K", "V", "K", "K", "Z", "K", "V", "K", "V", "Z", "Z"],
        )
        assert_array_equal(combined.data["lith"], borehole_collection.data["lith"])

        # return variant
        borehole_collection = borehole_collection.get(["A", "B", "C", "D", "E"])
        combined = borehole_collection.aggregate_consecutive_layers("lith")

    @pytest.mark.unittest
    def test_to_geopackage_3d(self, borehole_collection, tmp_path):
        outfile = tmp_path / "test_3d.gpkg"
        borehole_collection.to_geopackage_3d(outfile)
        assert outfile.is_file()

        test_layers = gpd.list_layers(outfile)
        assert_array_equal(test_layers["name"], ["locations", "3dlines"])
        assert_array_equal(test_layers["geometry_type"], ["Point", "LineString Z"])

    @pytest.mark.unittest
    def test_to_kingdom(self, borehole_collection):
        outfile = Path("temp_kingdom.csv")
        tdfile = Path(outfile.parent, f"{outfile.stem}_TDCHART{outfile.suffix}")
        borehole_collection.to_kingdom(outfile)
        assert outfile.is_file()
        assert tdfile.is_file()
        outfile.unlink()
        tdfile.unlink()

    @pytest.mark.unittest
    def test_add_model_data_layered(self, borehole_collection, voxelmodel, layermodel):
        """
        Method uses `geost.analysis.combine.add_model_data` which is tested in detail
        in `tests/analysis/test_combine.py`.

        """
        result = borehole_collection.add_model_data(
            voxelmodel,
            data_vars="strat",
            aggregate_vars={"lith": "mean"},
            suffix="_model",
        )
        assert isinstance(result, Collection)
        assert result.header.shape == borehole_collection.header.shape
        assert result.data.shape == (35, 10)
        assert "strat_model" in result.data.columns
        assert "lith_model" in result.data.columns

        # Not specifying any data_vars with a layermodel should only add the layermodel's z-dimension
        result = borehole_collection.add_model_data(layermodel)
        assert isinstance(result, Collection)
        assert result.header.shape == borehole_collection.header.shape
        assert result.data.shape == (38, 9)
        assert layermodel.gst.z_dim in result.data.columns

        result = borehole_collection.add_model_data(
            layermodel,
            data_vars="layer",
            aggregate_vars={"kh": "mean"},
            suffix="_model",
        )
        assert isinstance(result, Collection)
        assert result.header.shape == borehole_collection.header.shape
        assert result.data.shape == (38, 10)
        assert "layer_model" in result.data.columns
        assert "kh_model" in result.data.columns

    @pytest.mark.unittest
    def test_add_model_data_discrete(self, cpt_collection, voxelmodel, layermodel):
        """
        Method uses `geost.analysis.combine.add_model_data` which is tested in detail
        in `tests/analysis/test_combine.py`.

        """
        result = cpt_collection.add_model_data(
            voxelmodel,
            data_vars="strat",
            aggregate_vars={"lith": "mean"},
            suffix="_model",
        )
        assert isinstance(result, Collection)
        assert result.header.shape == cpt_collection.header.shape
        assert result.data.shape == (24, 11)
        assert "strat_model" in result.data.columns
        assert "lith_model" in result.data.columns

        # Not specifying any data_vars with a layermodel should only add the layermodel's z-dimension
        result = cpt_collection.add_model_data(layermodel)
        assert isinstance(result, Collection)
        assert result.header.shape == cpt_collection.header.shape
        assert result.data.shape == (27, 10)
        assert layermodel.gst.z_dim in result.data.columns

        result = cpt_collection.add_model_data(
            layermodel,
            data_vars="layer",
            aggregate_vars={"kh": "mean"},
            suffix="_model",
        )
        assert isinstance(result, Collection)
        assert result.header.shape == cpt_collection.header.shape
        assert result.data.shape == (27, 11)
        assert "layer_model" in result.data.columns
        assert "kh_model" in result.data.columns

    @pytest.mark.unittest
    def test_segmentize_by_gradient(self, borehole_collection):
        subset = borehole_collection.get(["A", "B"])

        rng = np.random.default_rng(12)
        subset.data["value"] = rng.random(len(subset.data))

        result = subset.segmentize_by_gradient("value", 0.5)
        assert isinstance(result, Collection)
        assert_array_equal(result.data["value_segment"], [1, 2, 3, 3, 3, 4, 5, 6, 7, 7])

        result = subset.segmentize_by_gradient(
            "value", 0.5, use_mid_depth=False, output_column="segment", inplace=True
        )
        assert result is None
        assert_array_equal(subset.data["segment"], [1, 2, 3, 3, 3, 4, 5, 5, 6, 6])

    @pytest.mark.unittest
    def test_add_columns_to_data_with_dict(self, borehole_collection):
        new_column = np.random.rand(len(borehole_collection.data))
        new_column2 = np.random.choice(["a", "b"], len(borehole_collection.data))

        result = borehole_collection.add_columns(
            columns={"new_col": new_column, "new_col2": new_column2}
        )

        assert isinstance(result, Collection)
        assert_array_equal(result.data["new_col"], new_column)
        assert_array_equal(result.data["new_col2"], new_column2)
        assert "new_col" not in borehole_collection.data.columns
        assert "new_col2" not in borehole_collection.data.columns

    @pytest.mark.unittest
    def test_add_columns_to_data_with_kwargs(self, borehole_collection):
        new_column = np.arange(len(borehole_collection.data))

        result = borehole_collection.add_columns(new_col=new_column, to="data")

        assert isinstance(result, Collection)
        assert_array_equal(result.data["new_col"], new_column)
        assert "new_col" not in borehole_collection.data.columns

    @pytest.mark.unittest
    def test_add_columns_to_data_with_dict_and_kwargs(self, borehole_collection):
        new_column = np.random.rand(len(borehole_collection.data))
        new_column2 = np.random.choice(["a", "b"], len(borehole_collection.data))

        result = borehole_collection.add_columns(
            columns={"col1": new_column}, col2=new_column2, to="data"
        )

        assert isinstance(result, Collection)
        assert_array_equal(result.data["col1"], new_column)
        assert_array_equal(result.data["col2"], new_column2)
        assert "col1" not in borehole_collection.data.columns
        assert "col2" not in borehole_collection.data.columns

    @pytest.mark.unittest
    def test_add_columns_to_data_inplace(self, borehole_collection):
        new_column = np.arange(len(borehole_collection.data))

        result = borehole_collection.add_columns(
            new_col=new_column, to="data", inplace=True
        )

        assert result is None
        assert_array_equal(borehole_collection.data["new_col"], new_column)

    @pytest.mark.unittest
    def test_add_columns_to_header_with_dict(self, borehole_collection):
        new_column = np.random.choice(["X", "Y"], len(borehole_collection))

        result = borehole_collection.add_columns(
            columns={"new_header_col": new_column}, to="header"
        )

        assert isinstance(result, Collection)
        assert_array_equal(result.header["new_header_col"], new_column)
        assert "new_header_col" not in borehole_collection.header.columns

    @pytest.mark.unittest
    def test_add_columns_to_header_with_kwargs(self, borehole_collection):
        new_column = np.random.choice(["X", "Y"], len(borehole_collection))

        result = borehole_collection.add_columns(to="header", new_header_col=new_column)

        assert isinstance(result, Collection)
        assert_array_equal(result.header["new_header_col"], new_column)
        assert "new_header_col" not in borehole_collection.header.columns

    @pytest.mark.unittest
    def test_add_columns_to_header_inplace(self, borehole_collection):
        new_column = np.random.choice(["X", "Y"], len(borehole_collection))

        result = borehole_collection.add_columns(
            columns={"new_header_col": new_column}, to="header", inplace=True
        )

        assert result is None
        assert_array_equal(borehole_collection.header["new_header_col"], new_column)

    @pytest.mark.unittest
    def test_add_columns_invalid_to_parameter(self, borehole_collection):
        with pytest.raises(ValueError, match="Invalid table for add_columns"):
            borehole_collection.add_columns(new_col=[1, 2, 3], to="invalid")

    @pytest.mark.unittest
    def test_add_columns_empty_columns(self, borehole_collection):
        result = borehole_collection.add_columns(to="data")
        assert isinstance(result, Collection)
        pd.testing.assert_frame_equal(result.header, borehole_collection.header)
        pd.testing.assert_frame_equal(result.data, borehole_collection.data)
