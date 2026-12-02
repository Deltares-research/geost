import re
import sqlite3
from contextlib import closing
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_array_almost_equal, assert_array_equal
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


# Columns per table; primary keys are autoincremented so foreign keys refer to row order.
# - BHR1: surface from the offset, layers 0-0.4, 0.4-1.2 (peat) and 1.2-2.5 and a not
#   described interval 2.5-3.0. Has groundwater information.
# - BHR2: surface from the water depth (no offset), layers 0-1.0 and 1.0-2.0.
# - BHR3: lies outside the bounding boxes and has no vertical position, so its surface is
#   missing.
# Values follow the real BHR-G data (e.g. camelCase classes, lutum more often than silt).
DATA = {
    "delivered_location": {
        "borehole_research_fk": [1, 2, 3],
        "horizontal_positioning_method": [
            "DGPS0tot100cm",
            "kaartGrootschalig",
            "onbekend",
        ],
    },
    "delivered_vertical_position": {
        "borehole_research_fk": [1, 2],
        "local_vertical_reference_point": ["maaiveld", "waterbodem"],
        "offset": [1.2, None],
        "water_depth": [None, 0.8],
        "vertical_datum": ["NAP", "NAP"],
        "vertical_positioning_method": ["AHN3", "onbekend"],
    },
    "boring": {
        "borehole_research_fk": [1, 2, 3],
        "final_depth_boring": [3.0, 2.0, 1.0],
        "groundwater_level": [0.5, None, None],
        "boring_start_date": ["2020-01-15", "1998", None],
    },
    "borehole_sample_description": {
        "borehole_research_fk": [1, 2, 3],
    },
    "descriptive_borehole_log": {
        "borehole_sample_description_fk": [1, 2, 3],
        "mean_highest_groundwater_level": [0.8, None, None],
        "mean_lowest_groundwater_level": [1.9, None, None],
    },
    "layer": {
        "descriptive_borehole_log_fk": [1, 1, 1, 2, 2, 3],
        "upper_boundary": [0.0, 0.4, 1.2, 0.0, 1.0, 0.0],
        "lower_boundary": [0.4, 1.2, 2.5, 1.0, 2.0, 1.0],
        "anthropogenic": [
            "ja",
            "onbekend",
            "onbekend",
            "onbekend",
            "onbekend",
            "onbekend",
        ],
    },
    "soil": {
        "layer_fk": [1, 2, 3, 4, 5, 6],
        "soil_name_nen5104": [
            "zwakZandigeKlei",
            "veenNietGespecificeerd",
            "matigSiltigeKlei",
            "zwakSiltigZand",
            "zandNietGespecificeerd",
            "zwakSiltigZand",
        ],
        "gravel_content_class": ["nietGrindig"] * 5 + ["onbekend"],
        "organic_matter_content_class_nen5104": [
            "zwakHumeus",
            "sterkHumeus",
            "nietHumeus",
            "nietHumeus",
            "onbekend",
            "onbekend",
        ],
        "carbonate_content_class": [
            "kalkarmNEN5104",
            "kalkloosNEN5104",
            "kalkrijkNEN5104",
            "kalkarmNEN5104",
            "onbekend",
            "onbekend",
        ],
        "colour": [
            "donkerbruin",
            "zwart",
            "grijs",
            "lichtgrijs",
            "lichtgrijs",
            "lichtbruin",
        ],
    },
    "not_described_interval": {
        "descriptive_borehole_log_fk": [1],
        "begin_depth": [2.5],
        "end_depth": [3.0],
        "no_description_reason": ["geenMonster"],
    },
    # Only some soils have a fraction distribution. Lutum is more common than silt.
    "fraction_distribution": {
        "soil_fk": [1, 2, 3],
        "fraction_distribution_complete": ["nee", "nee", "nee"],
        "estimated_mass_proportion_organic_matter": [None, 60, None],
    },
    "fine_fraction_distribution_non_gravelly_mineral_soil": {
        "fraction_distribution_fk": [1, 3],
        "estimated_mass_proportion_sand": [60, None],
        "estimated_mass_proportion_silt": [15, 40],
        "estimated_mass_proportion_lutum": [25, 60],
    },
    "fine_fraction_distribution_organic_soil": {
        "fraction_distribution_fk": [2],
        "estimated_mass_proportion_sand": [20],
        "estimated_mass_proportion_silt": [30],
        "estimated_mass_proportion_lutum": [50],
    },
}

# Bounding boxes around BHR1 and BHR2 (BHR3 lies at 6E, 53N)
BBOX_BHR12 = (4.5, 51.5, 5.5, 52.5)
BBOX_BHR12_RD = (110_000, 430_000, 190_000, 480_000)


@pytest.fixture(scope="module")
def bhrg_gpkg(tmp_path_factory):
    path = tmp_path_factory.mktemp("bhrg") / "bhrg.gpkg"
    boreholes = gpd.GeoDataFrame(
        {
            "borehole_research_pk": [1, 2, 3],
            "bro_id": ["BHR1", "BHR2", "BHR3"],
            "quality_regime": ["IMBRO/A", "IMBRO/A", "IMBRO/A"],
            "nitg_code": ["B25A0001", "B25A0002", "B25B0003"],
            "uu_code": [None, None, None],
        },
        geometry=[Point(5.0, 52.0), Point(5.1, 52.1), Point(6.0, 53.0)],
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

    assert_array_equal(
        header.columns,
        [
            "bro_id",
            "surface",
            "vertical_datum",
            "final_depth_boring",
            "quality_regime",
            "nitg_code",
            "horizontal_positioning_method",
            "vertical_positioning_method",
            "boring_start_date",
            "geometry",
            "x",
            "y",
            "end",
        ],
    )
    assert_array_equal(header["bro_id"], ["BHR1", "BHR2", "BHR3"])
    assert_array_equal(header["surface"], [1.2, 0.8, np.nan])
    assert_array_equal(header["final_depth_boring"], [3.0, 2.0, 1.0])
    assert_array_equal(header["x"], [5.0, 5.1, 6.0])
    assert_array_equal(header["y"], [52.0, 52.1, 53.0])
    assert_array_almost_equal(header["end"], [-1.8, -1.2, np.nan])
    assert_array_equal(header["boring_start_date"].dropna(), ["2020-01-15", "1998"])
    assert_array_equal(header["boring_start_date"].isna(), [False, False, True])
    assert_array_equal(
        header["horizontal_positioning_method"],
        ["DGPS0tot100cm", "kaartGrootschalig", "onbekend"],
    )


@pytest.mark.unittest
def test_read_header_options(bhrg_gpkg):
    header = bhrg.read_header(
        bhrg_gpkg, bbox=BBOX_BHR12_RD, bbox_crs=28992, read_geometry=False
    )
    assert_array_equal(header["bro_id"], ["BHR1", "BHR2"])
    assert "geometry" not in header.columns

    header = bhrg.read_header(bhrg_gpkg, bbox=BBOX_BHR12)
    assert_array_equal(header["bro_id"], ["BHR1", "BHR2"])


@pytest.mark.parametrize(
    "sql_filter", ["br.bro_id = 'BHR1'", "WHERE br.bro_id = 'BHR1'"]
)
def test_read_header_sql_filter(bhrg_gpkg, sql_filter):
    header = bhrg.read_header(bhrg_gpkg, sql_filter=sql_filter)
    assert_array_equal(header["bro_id"], ["BHR1"])


@pytest.mark.parametrize("drop_all_missing", [True, False])
def test_read_header_drop_all_missing(bhrg_gpkg, drop_all_missing):
    header = bhrg.read_header(bhrg_gpkg, drop_all_missing=drop_all_missing)
    assert ("uu_code" in header.columns) is not drop_all_missing
    assert ("boring_end_date" in header.columns) is not drop_all_missing
    assert "nitg_code" in header.columns


@pytest.mark.unittest
def test_read_header_empty_result(bhrg_gpkg):
    header = bhrg.read_header(bhrg_gpkg, sql_filter="br.bro_id = 'other'")
    assert header.empty


@pytest.mark.unittest
def test_read_layers(bhrg_gpkg):
    layers = bhrg.read_layers(bhrg_gpkg, read_geometry=False)

    assert_array_equal(
        layers.columns,
        [
            "bro_id",
            "surface",
            "upper_boundary",
            "lower_boundary",
            "anthropogenic",
            "soil_name_nen5104",
            "lutum_perc",
            "silt_perc",
            "sand_perc",
            "organic_matter_perc",
            "fraction_distribution_co",
            "gravel_content_class",
            "organic_matter_content_class_nen5104",
            "carbonate_content_class",
            "colour",
        ],
    )
    assert_array_equal(
        layers["bro_id"], ["BHR1", "BHR1", "BHR1", "BHR1", "BHR2", "BHR2", "BHR3"]
    )
    assert_array_equal(layers["surface"], [1.2, 1.2, 1.2, 1.2, 0.8, 0.8, np.nan])
    assert_array_equal(layers["upper_boundary"], [0.0, 0.4, 1.2, 2.5, 0.0, 1.0, 0.0])
    assert_array_equal(layers["lower_boundary"], [0.4, 1.2, 2.5, 3.0, 1.0, 2.0, 1.0])
    # The not described interval has the reason as soil name
    assert_array_equal(
        layers["soil_name_nen5104"],
        [
            "zwakZandigeKlei",
            "veenNietGespecificeerd",
            "matigSiltigeKlei",
            "geenMonster",
            "zwakSiltigZand",
            "zandNietGespecificeerd",
            "zwakSiltigZand",
        ],
    )
    assert_array_equal(
        layers["colour"].to_list(),
        [
            "donkerbruin",
            "zwart",
            "grijs",
            np.nan,
            "lichtgrijs",
            "lichtgrijs",
            "lichtbruin",
        ],
    )


@pytest.mark.unittest
def test_numeric_columns_are_numeric(bhrg_gpkg):
    header = bhrg.read_header(bhrg_gpkg)
    layers = bhrg.read_layers(bhrg_gpkg)

    for result in (header, layers):
        cols = [col for col in bhrg.NUMERIC_COLS if col in result.columns]
        assert cols
        assert all(pd.api.types.is_numeric_dtype(result[col]) for col in cols)


@pytest.mark.unittest
def test_read_layers_fraction_percentages(bhrg_gpkg):
    layers = bhrg.read_layers(bhrg_gpkg, read_geometry=False)

    assert_array_equal(
        layers["lutum_perc"], [25, 50, 60, np.nan, np.nan, np.nan, np.nan]
    )
    assert_array_equal(
        layers["silt_perc"], [15, 30, 40, np.nan, np.nan, np.nan, np.nan]
    )
    assert_array_equal(
        layers["sand_perc"], [60, 20, np.nan, np.nan, np.nan, np.nan, np.nan]
    )
    assert_array_equal(
        layers["organic_matter_perc"],
        [np.nan, 60, np.nan, np.nan, np.nan, np.nan, np.nan],
    )


@pytest.mark.unittest
def test_read_layers_all_columns(bhrg_gpkg):
    layers = bhrg.read_layers(bhrg_gpkg, drop_all_missing=False)

    assert_array_equal(
        layers.columns,
        [
            "bro_id",
            "surface",
            "upper_boundary",
            "lower_boundary",
            "anthropogenic",
            "horizon_code",
            "geological_origin",
            "soil_name_nen5104",
            "geological_soil_name",
            "geotechnical_soil_name",
            "lutum_perc",
            "silt_perc",
            "sand_perc",
            "gravel_perc",
            "shell_matter_perc",
            "shell_perc",
            "organic_matter_perc",
            "fraction_distribution_co",
            "gravel_content_class",
            "organic_matter_content_class",
            "organic_matter_content_class_nen5104",
            "shell_matter_content_class",
            "carbonate_content_class",
            "colour",
            "geometry",
        ],
    )


@pytest.mark.unittest
def test_read_layers_filter(bhrg_gpkg):
    # Not described intervals are only added for boreholes in the described result
    layers = bhrg.read_layers(bhrg_gpkg, sql_filter="br.bro_id = 'BHR2'")
    assert_array_equal(layers["bro_id"], ["BHR2", "BHR2"])
    assert_array_equal(layers["upper_boundary"], [0.0, 1.0])


@pytest.mark.parametrize("read_geometry", [True, False])
def test_read_layers_read_geometry(bhrg_gpkg, read_geometry):
    layers = bhrg.read_layers(bhrg_gpkg, read_geometry=read_geometry)
    assert ("geometry" in layers.columns) is read_geometry


@pytest.mark.unittest
@pytest.mark.parametrize(
    "kwargs", [{"bbox": BBOX_BHR12}, {"bbox": BBOX_BHR12_RD, "bbox_crs": 28992}]
)
def test_read_layers_bbox(bhrg_gpkg, kwargs):
    layers = bhrg.read_layers(bhrg_gpkg, **kwargs)
    assert_array_equal(layers["bro_id"].unique(), ["BHR1", "BHR2"])


@pytest.mark.unittest
def test_read_layers_empty_result(bhrg_gpkg):
    layers = bhrg.read_layers(bhrg_gpkg, sql_filter="br.bro_id = 'other'")
    assert layers.empty


@pytest.mark.unittest
def test_read_groundwater_levels(bhrg_gpkg):
    gw = bhrg.read_groundwater_levels(bhrg_gpkg, read_geometry=False)

    # BHR2 and BHR3 have no groundwater information at all and are dropped
    assert_array_equal(gw.columns, ["bro_id", "groundwater_level", "ghg", "glg"])
    assert_array_equal(gw["bro_id"], ["BHR1"])
    assert_array_equal(gw["groundwater_level"], [0.5])
    assert_array_equal(gw["ghg"], [0.8])
    assert_array_equal(gw["glg"], [1.9])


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
def test_read_bhrg_geopackage(bhrg_gpkg):
    collection = bhrg.read_bhrg_geopackage(bhrg_gpkg)

    assert isinstance(collection, Collection)
    # BHR3 has no surface and is dropped
    assert_array_equal(collection.header["bro_id"], ["BHR1", "BHR2"])
    assert_array_equal(collection.header["surface"], [1.2, 0.8])
    assert_array_equal(
        collection.data["bro_id"], ["BHR1", "BHR1", "BHR1", "BHR1", "BHR2", "BHR2"]
    )
    assert_array_equal(
        collection.data["upper_boundary"], [0.0, 0.4, 1.2, 2.5, 0.0, 1.0]
    )
    assert_array_equal(
        collection.data["lower_boundary"], [0.4, 1.2, 2.5, 3.0, 1.0, 2.0]
    )


@pytest.mark.parametrize(
    "bro_ids, expected",
    [
        ("BHR1", ["BHR1"]),
        (["BHR2"], ["BHR2"]),
        (["BHR1", "BHR2"], ["BHR1", "BHR2"]),
        (["BHR1", "BHR3"], ["BHR1"]),
        (np.array(["BHR1", "BHR2"]), ["BHR1", "BHR2"]),
        (pd.Series(["BHR1", "BHR2"]), ["BHR1", "BHR2"]),
    ],
    ids=["str", "single-element list", "list", "BHR3 dropped", "ndarray", "series"],
)
def test_read_bhrg_geopackage_bro_ids(bhrg_gpkg, bro_ids, expected):
    collection = bhrg.read_bhrg_geopackage(bhrg_gpkg, bro_ids=bro_ids)
    assert_array_equal(collection.header["bro_id"], expected)
    assert set(collection.data["bro_id"]) == set(expected)


@pytest.mark.unittest
def test_read_bhrg_geopackage_bbox(bhrg_gpkg):
    collection = bhrg.read_bhrg_geopackage(
        bhrg_gpkg, bbox=BBOX_BHR12_RD, bbox_crs=28992
    )
    assert_array_equal(collection.header["bro_id"], ["BHR1", "BHR2"])


@pytest.mark.unittest
def test_read_bhrg_geopackage_bbox_and_bro_ids(bhrg_gpkg):
    collection = bhrg.read_bhrg_geopackage(
        bhrg_gpkg, bro_ids=["BHR2", "BHR3"], bbox=BBOX_BHR12
    )
    assert_array_equal(collection.header["bro_id"], ["BHR2"])
    assert set(collection.data["bro_id"]) == {"BHR2"}


@pytest.mark.unittest
def test_empty_bbox_returns_empty(bhrg_gpkg):
    far_away = (0.0, 40.0, 0.1, 40.1)
    assert bhrg.read_header(bhrg_gpkg, bbox=far_away).empty
    assert bhrg.read_layers(bhrg_gpkg, bbox=far_away).empty
    with pytest.raises(ValueError, match="No boreholes found"):
        bhrg.read_bhrg_geopackage(bhrg_gpkg, bbox=far_away)
