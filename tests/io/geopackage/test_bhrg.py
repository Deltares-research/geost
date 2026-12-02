import re
import sqlite3
from contextlib import closing
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_array_equal
from shapely.geometry import Point

from geost.base import Collection
from geost.io.pdok_geopackage import bhrg

SCHEMA_FILE = Path(__file__).parents[2] / "data" / "pdok_bhrg_schema.sql"

# Only the data tables are taken from the real schema. GDAL creates the geopackage
# metadata, rtree and sqlite_sequence tables, and borehole_research is written with
# geopandas so it becomes a real geometry layer.
TABLE_DDL = re.compile(r'CREATE TABLE "(?P<name>\w+)" \(.*?\n\);', re.DOTALL)
SKIPPED_TABLES = {"borehole_research"}


def load_table_ddl(schema_file: Path) -> str:
    statements = [
        m.group(0)
        for m in TABLE_DDL.finditer(schema_file.read_text(encoding="utf-8"))
        if m.group("name") not in SKIPPED_TABLES
    ]
    return "\n".join(statements)


# Columns per table;
# BHR2 has no vertical position, so its surface is missing.
DATA = {
    "delivered_location": {
        "borehole_research_fk": [1, 2],
        "horizontal_positioning_method": ["RTK", "RTK"],
    },
    "delivered_vertical_position": {
        "borehole_research_fk": [1],
        "offset": [2.0],
        "vertical_datum": ["NAP"],
        "vertical_positioning_method": ["GPS"],
    },
    "boring": {
        "borehole_research_fk": [1, 2],
        "final_depth_boring": [3.0, 1.0],
        "groundwater_level": [0.5, None],
        "boring_start_date": ["2020-01-01", "2020-02-01"],
        "boring_end_date": ["2020-01-02", "2020-02-02"],
    },
    "borehole_sample_description": {
        "borehole_research_fk": [1, 2],
    },
    "descriptive_borehole_log": {
        "borehole_sample_description_fk": [1, 2],
        "mean_highest_groundwater_level": [1.0, None],
        "mean_lowest_groundwater_level": [2.0, None],
    },
    "layer": {
        "descriptive_borehole_log_fk": [1, 2],
        "upper_boundary": [0.0, 0.0],
        "lower_boundary": [1.0, 1.0],
    },
    "soil": {
        "layer_fk": [1, 2],
        "soil_name_nen5104": ["zwak zandige klei", "zand"],
    },
    "not_described_interval": {
        "descriptive_borehole_log_fk": [1],
        "begin_depth": [1.0],
        "end_depth": [2.0],
        "no_description_reason": ["niet beschreven"],
    },
    "fraction_distribution": {
        "soil_fk": [1],
        "estimated_mass_proportion_organic_matter": [10],
    },
    "fine_fraction_distribution_organic_soil": {
        "fraction_distribution_fk": [1],
        "estimated_mass_proportion_sand": [20],
        "estimated_mass_proportion_silt": [30],
        "estimated_mass_proportion_lutum": [50],
    },
}

# Bounding boxes around BHR1 only (BHR2 lies at 6E, 53N)
BBOX_BHR1 = (4.5, 51.5, 5.5, 52.5)
BBOX_BHR1_RD = (110_000, 430_000, 190_000, 480_000)


@pytest.fixture(scope="module")
def bhrg_gpkg(tmp_path_factory):
    path = tmp_path_factory.mktemp("bhrg") / "bhrg.gpkg"
    boreholes = gpd.GeoDataFrame(
        {
            "borehole_research_pk": [1, 2],
            "bro_id": ["BHR1", "BHR2"],
            "quality_regime": ["IMBRO", "IMBRO"],
            "nitg_code": [None, None],
            "uu_code": ["A", "B"],
        },
        geometry=[Point(5.0, 52.0), Point(6.0, 53.0)],
        crs="EPSG:4258",
    )
    boreholes.to_file(
        path,
        layer="borehole_research",
        driver="GPKG",
        geometry_name="standardized_location",
    )
    with closing(sqlite3.connect(path)) as con:
        con.executescript(load_table_ddl(SCHEMA_FILE))
        for table, columns in DATA.items():
            pd.DataFrame(columns).to_sql(table, con, if_exists="append", index=False)
        con.commit()
    return path


@pytest.mark.unittest
def test_read_header(bhrg_gpkg):
    header = bhrg.read_header(bhrg_gpkg)

    assert_array_equal(header["bro_id"], ["BHR1", "BHR2"])
    assert_array_equal(header["x"], [5.0, 6.0])
    assert_array_equal(header["y"], [52.0, 53.0])
    assert header.loc[0, "end"] == -1.0
    assert np.isnan(header.loc[1, "end"])
    assert "geometry" in header.columns


@pytest.mark.parametrize("drop_all_missing", [True, False])
def test_read_header_drop_all_missing(bhrg_gpkg, drop_all_missing):
    header = bhrg.read_header(bhrg_gpkg, drop_all_missing=drop_all_missing)
    assert ("nitg_code" in header.columns) is not drop_all_missing


@pytest.mark.unittest
def test_read_header_without_geometry(bhrg_gpkg):
    header = bhrg.read_header(bhrg_gpkg, read_geometry=False)
    assert "geometry" not in header.columns


@pytest.mark.parametrize(
    "kwargs",
    [
        {"sql_filter": "br.bro_id = 'BHR1'"},
        {"sql_filter": "WHERE br.bro_id = 'BHR1'"},
        {"bbox": BBOX_BHR1},
        {"bbox": BBOX_BHR1_RD, "bbox_crs": 28992},
    ],
)
def test_read_header_filters(bhrg_gpkg, kwargs):
    header = bhrg.read_header(bhrg_gpkg, **kwargs)
    assert_array_equal(header["bro_id"], ["BHR1"])


@pytest.mark.unittest
def test_read_header_empty_result(bhrg_gpkg):
    header = bhrg.read_header(bhrg_gpkg, sql_filter="br.bro_id = 'other'")
    assert header.empty


@pytest.mark.unittest
def test_read_layers_unions_undescribed(bhrg_gpkg):
    layers = bhrg.read_layers(bhrg_gpkg, sql_filter="br.bro_id = 'BHR1'")

    assert_array_equal(layers["upper_boundary"], [0.0, 1.0])
    assert_array_equal(
        layers["soil_name_nen5104"], ["zwak zandige klei", "niet beschreven"]
    )


@pytest.mark.unittest
def test_read_layers_sorted_by_bro_id_and_upper_boundary(bhrg_gpkg):
    layers = bhrg.read_layers(bhrg_gpkg)

    assert_array_equal(layers["bro_id"], ["BHR1", "BHR1", "BHR2"])
    assert_array_equal(layers["upper_boundary"], [0.0, 1.0, 0.0])


@pytest.mark.unittest
def test_read_layers_fraction_percentages(bhrg_gpkg):
    layers = bhrg.read_layers(bhrg_gpkg)

    cols = ["sand_perc", "silt_perc", "lutum_perc"]
    assert_array_equal(layers.iloc[0][cols], [20, 30, 50])
    assert layers.iloc[0]["organic_matter_perc"] == 10
    assert layers.iloc[1][cols].isna().all()


@pytest.mark.unittest
def test_read_layers_undescribed_only_for_described_boreholes(bhrg_gpkg):
    layers = bhrg.read_layers(bhrg_gpkg, sql_filter="br.bro_id = 'BHR2'")

    assert_array_equal(layers["bro_id"], ["BHR2"])
    assert "niet beschreven" not in layers["soil_name_nen5104"].values


@pytest.mark.parametrize("read_geometry", [True, False])
def test_read_layers_read_geometry(bhrg_gpkg, read_geometry):
    layers = bhrg.read_layers(bhrg_gpkg, read_geometry=read_geometry)
    assert ("geometry" in layers.columns) is read_geometry


@pytest.mark.parametrize("drop_all_missing", [True, False])
def test_read_layers_drop_all_missing(bhrg_gpkg, drop_all_missing):
    layers = bhrg.read_layers(bhrg_gpkg, drop_all_missing=drop_all_missing)
    assert ("anthropogenic" in layers.columns) is not drop_all_missing


@pytest.mark.unittest
@pytest.mark.parametrize(
    "kwargs", [{"bbox": BBOX_BHR1}, {"bbox": BBOX_BHR1_RD, "bbox_crs": 28992}]
)
def test_read_layers_bbox(bhrg_gpkg, kwargs):
    layers = bhrg.read_layers(bhrg_gpkg, **kwargs)
    assert_array_equal(layers["bro_id"].unique(), ["BHR1"])


@pytest.mark.unittest
def test_read_layers_empty_result(bhrg_gpkg):
    layers = bhrg.read_layers(bhrg_gpkg, sql_filter="br.bro_id = 'other'")
    assert layers.empty


@pytest.mark.unittest
def test_read_groundwater_levels(bhrg_gpkg):
    gw = bhrg.read_groundwater_levels(bhrg_gpkg)

    # BHR2 has no groundwater information at all and is dropped
    assert_array_equal(gw["bro_id"], ["BHR1"])
    assert gw.loc[0, "groundwater_level"] == 0.5
    assert gw.loc[0, "ghg"] == 1.0
    assert gw.loc[0, "glg"] == 2.0


@pytest.mark.parametrize("read_geometry", [True, False])
def test_read_groundwater_levels_read_geometry(bhrg_gpkg, read_geometry):
    gw = bhrg.read_groundwater_levels(bhrg_gpkg, read_geometry=read_geometry)
    assert ("geometry" in gw.columns) is read_geometry


@pytest.mark.unittest
def test_read_groundwater_levels_empty_result(bhrg_gpkg):
    gw = bhrg.read_groundwater_levels(bhrg_gpkg, sql_filter="br.bro_id = 'other'")
    assert gw.empty


@pytest.mark.parametrize("kind", ["standard", "limited"])
def test_read_fraction_distributions_without_data_returns_empty(bhrg_gpkg, kind):
    result = bhrg.read_fraction_distributions(bhrg_gpkg, kind=kind)
    assert result.empty


@pytest.mark.unittest
def test_read_fraction_distributions_invalid_kind(bhrg_gpkg):
    with pytest.raises(ValueError, match="kind"):
        bhrg.read_fraction_distributions(bhrg_gpkg, kind="other")


@pytest.mark.unittest
def test_read_bhrg_geopackage_returns_collection(bhrg_gpkg):
    collection = bhrg.read_bhrg_geopackage(bhrg_gpkg)

    assert isinstance(collection, Collection)
    # BHR2 has no surface and is dropped
    assert_array_equal(collection.header["bro_id"], ["BHR1"])
    assert_array_equal(collection.data["bro_id"].unique(), ["BHR1"])


@pytest.mark.parametrize(
    "bro_ids",
    [
        "BHR1",
        ["BHR1"],
        ["BHR1", "BHR2"],
        np.array(["BHR1", "BHR2"]),
        pd.Series(["BHR1", "BHR2"]),
    ],
    ids=["str", "single-element list", "list", "ndarray", "series"],
)
def test_read_bhrg_geopackage_bro_ids(bhrg_gpkg, bro_ids):
    collection = bhrg.read_bhrg_geopackage(bhrg_gpkg, bro_ids=bro_ids)
    assert_array_equal(collection.header["bro_id"], ["BHR1"])


@pytest.mark.unittest
def test_read_bhrg_geopackage_bbox(bhrg_gpkg):
    collection = bhrg.read_bhrg_geopackage(bhrg_gpkg, bbox=BBOX_BHR1_RD, bbox_crs=28992)
    assert_array_equal(collection.header["bro_id"], ["BHR1"])
