import re
import sqlite3
from contextlib import closing
from pathlib import Path

import geopandas as gpd
import numpy as np
import pytest
from numpy.testing import assert_array_equal
from shapely.geometry import Point

from geost.base import Collection
from geost.io.pdok_geopackage import bhrgt

SCHEMA_FILE = Path(__file__).parents[2] / "data" / "pdok_bhrgt_schema.sql"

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


DATA = """
    INSERT INTO delivered_location (borehole_research_fk, horizontal_positioning_method)
        VALUES (1, 'RTK'), (2, 'RTK');
    -- BHR2 has no vertical position, so its surface is missing
    INSERT INTO delivered_vertical_position (
        borehole_research_fk, "offset", vertical_datum, vertical_positioning_method
    ) VALUES (1, 2.0, 'NAP', 'GPS');
    INSERT INTO boring (borehole_research_fk, final_depth_boring)
        VALUES (1, 3.0), (2, 1.0);
    INSERT INTO bored_interval (boring_fk, begin_depth, end_depth, boring_technique)
        VALUES (1, 0.0, 3.0, 'handboring');
    INSERT INTO sampled_interval (boring_fk, begin_depth, end_depth, sampling_method)
        VALUES (1, 0.0, 1.0, 'gutsboor');
    INSERT INTO sampler (sampled_interval_fk, sampler_type) VALUES (1, 'edelman');

    INSERT INTO borehole_sample_description (borehole_research_fk) VALUES (1), (2);
    INSERT INTO descriptive_borehole_log (borehole_sample_description_fk)
        VALUES (1), (2);
    INSERT INTO layer (descriptive_borehole_log_fk, upper_boundary, lower_boundary)
        VALUES (1, 0.0, 1.0), (2, 0.0, 1.0);
    INSERT INTO soil (layer_fk, soil_name_nen5104)
        VALUES (1, 'zwak zandige klei'), (2, 'zand');
    INSERT INTO grainshape (soil_fk, size_fraction, angularity)
        VALUES (1, 'grind', 'hoekig'), (1, 'zand', 'afgerond');
    INSERT INTO not_described_interval (
        descriptive_borehole_log_fk, begin_depth, end_depth, no_description_reason
    ) VALUES (1, 1.0, 2.0, 'niet beschreven');

    INSERT INTO borehole_sample_analysis (borehole_research_fk) VALUES (1);
    INSERT INTO investigated_interval (borehole_sample_analysis_fk, begin_depth, end_depth)
        VALUES (1, 0.0, 1.0);
    INSERT INTO water_content_determination (investigated_interval_fk) VALUES (1);
    INSERT INTO determination_result (water_content_determination_fk, water_content)
        VALUES (1, 25.0);
    INSERT INTO particle_size_distribution_determination (
        investigated_interval_fk, determination_method
    ) VALUES (1, 'laser');
    INSERT INTO basic_particle_size_distribution (
        particle_size_distribution_determination_fk, fraction_smaller63um, fraction_larger63um
    ) VALUES (1, 60.0, 40.0);
    INSERT INTO standard_distribution_fraction_smaller63um (
        basic_particle_size_distribution_fk, fraction0to2um
    ) VALUES (1, 10.0);
    INSERT INTO standard_distribution_fraction_larger63um (
        basic_particle_size_distribution_fk, fraction63to90um
    ) VALUES (1, 5.0);
    INSERT INTO detailed_distribution_fraction_smaller63um (
        basic_particle_size_distribution_fk, fraction4to8um
    ) VALUES (1, 7.0);
    INSERT INTO detailed_distribution_fraction_larger63um (
        basic_particle_size_distribution_fk, fraction63to75um
    ) VALUES (1, 3.0);
"""

# Bounding boxes around BHR1 only (BHR2 lies at 6E, 53N)
BBOX_BHR1 = (4.5, 51.5, 5.5, 52.5)
BBOX_BHR1_RD = (110_000, 430_000, 190_000, 480_000)


@pytest.fixture(scope="module")
def bhrgt_gpkg(tmp_path_factory):
    path = tmp_path_factory.mktemp("bhrgt") / "bhrgt.gpkg"
    boreholes = gpd.GeoDataFrame(
        {
            "borehole_research_pk": [1, 2],
            "bro_id": ["BHR1", "BHR2"],
            "quality_regime": ["IMBRO", "IMBRO"],
            "survey_purpose": [None, None],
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
        con.executescript(DATA)
        con.commit()
    return path


@pytest.mark.unittest
def test_read_header(bhrgt_gpkg):
    header = bhrgt.read_header(bhrgt_gpkg)
    assert_array_equal(
        header.columns,
        [
            "bro_id",
            "surface",
            "vertical_datum",
            "final_depth_boring",
            "quality_regime",
            "horizontal_positioning_method",
            "vertical_positioning_method",
            "geometry",
            "x",
            "y",
            "end",
        ],
    )
    assert_array_equal(header["bro_id"], ["BHR1", "BHR2"])
    assert_array_equal(header["x"], [5.0, 6.0])
    assert_array_equal(header["y"], [52.0, 53.0])
    assert_array_equal(header["end"], [-1.0, np.nan])


@pytest.mark.unittest
def test_read_header_options(bhrgt_gpkg):
    header = bhrgt.read_header(
        bhrgt_gpkg, bbox=BBOX_BHR1_RD, bbox_crs=28992, read_geometry=False
    )
    assert_array_equal(header["bro_id"], ["BHR1"])
    assert "geometry" not in header.columns

    header = bhrgt.read_header(bhrgt_gpkg, sql_filter="br.bro_id = 'BHR1'")
    assert_array_equal(header["bro_id"], ["BHR1"])


@pytest.mark.parametrize("drop_all_missing", [True, False])
def test_read_header_drop_all_missing(bhrgt_gpkg, drop_all_missing):
    header = bhrgt.read_header(bhrgt_gpkg, drop_all_missing=drop_all_missing)
    assert ("horizontal_positioning_method" in header.columns) is True
    assert ("boring_start_date" in header.columns) is not drop_all_missing


@pytest.mark.unittest
def test_read_header_empty(bhrgt_gpkg):
    assert bhrgt.read_header(bhrgt_gpkg, sql_filter="br.bro_id = 'X'").empty


@pytest.mark.unittest
def test_read_layers(bhrgt_gpkg):
    layers = bhrgt.read_layers(bhrgt_gpkg, read_geometry=False)

    # BHR1 has 2 grainshapes on its soil + 1 undescribed interval, BHR2 has 1 layer
    assert_array_equal(layers["bro_id"], ["BHR1", "BHR1", "BHR1", "BHR2"])
    assert_array_equal(layers["upper_boundary"], [0.0, 0.0, 1.0, 0.0])
    assert_array_equal(
        layers["grainshape_size_fraction"].to_numpy(dtype=object)[:2], ["grind", "zand"]
    )
    assert layers.loc[2, "soil_name_nen5104"] == "niet beschreven"
    assert "geometry" not in layers.columns


@pytest.mark.unittest
def test_read_layers_bbox(bhrgt_gpkg):
    layers = bhrgt.read_layers(bhrgt_gpkg, bbox=BBOX_BHR1)
    assert set(layers["bro_id"]) == {"BHR1"}
    assert "geometry" in layers.columns


@pytest.mark.unittest
def test_read_interval_data(bhrgt_gpkg):
    intervals = bhrgt.read_interval_data(bhrgt_gpkg, read_geometry=False)

    assert set(intervals) == set(bhrgt.INTERVAL_QUERIES)
    assert intervals["bored"].loc[0, "boring_technique"] == "handboring"
    assert intervals["sampled"].loc[0, "sampler_type"] == "edelman"
    assert intervals["water_content"].loc[0, "water_content"] == 25.0
    assert intervals["contaminated"].empty
    assert "geometry" not in intervals["bored"].columns


@pytest.mark.unittest
def test_read_particle_distributions(bhrgt_gpkg):
    standard = bhrgt.read_particle_distributions(bhrgt_gpkg, "standard")
    assert standard.loc[0, "fraction0to2um"] == 10.0
    assert standard.loc[0, "fraction63to90um"] == 5.0
    assert standard.loc[0, "determination_method"] == "laser"

    detailed = bhrgt.read_particle_distributions(
        bhrgt_gpkg, "detailed", read_geometry=False
    )
    assert detailed.loc[0, "fraction4to8um"] == 7.0
    assert detailed.loc[0, "fraction63to75um"] == 3.0
    assert "geometry" not in detailed.columns


@pytest.mark.unittest
def test_read_particle_distributions_invalid_kind(bhrgt_gpkg):
    with pytest.raises(ValueError, match="kind must be"):
        bhrgt.read_particle_distributions(bhrgt_gpkg, "other")


@pytest.mark.unittest
def test_read_bhrgt_geopackage(bhrgt_gpkg):
    collection = bhrgt.read_bhrgt_geopackage(bhrgt_gpkg)

    assert isinstance(collection, Collection)
    # BHR2 has no surface level and is dropped
    assert_array_equal(collection.header["bro_id"], ["BHR1"])
    assert set(collection.data["bro_id"]) == {"BHR1"}


@pytest.mark.parametrize("bro_ids", ["BHR1", ["BHR1"], ["BHR1", "BHR2"]])
def test_read_bhrgt_geopackage_bro_ids(bhrgt_gpkg, bro_ids):
    collection = bhrgt.read_bhrgt_geopackage(bhrgt_gpkg, bro_ids=bro_ids)
    assert_array_equal(collection.header["bro_id"], ["BHR1"])
