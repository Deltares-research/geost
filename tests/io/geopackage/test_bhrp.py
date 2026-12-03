import re
import sqlite3
import warnings
from contextlib import closing
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_array_almost_equal, assert_array_equal
from shapely.geometry import Point

from geost.base import Collection
from geost.io.pdok_geopackage import bhrp

SCHEMA_FILE = Path(__file__).parents[2] / "data" / "pdok_bhrp_schema.sql"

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
# - BHR1: soil layer 0-0.3 with two components (A and Cw) and soil layer 0.3-1.0 with one
#   component (C). It has two feature bottoms, sample analyses and a complete fraction
#   distribution (first component) or an incomplete fraction specification (second).
# - BHR2: one soil layer 0-0.5 with one component.
# - BHR3: lies outside the bounding boxes and has no vertical position, so its surface is
#   missing.
DATA = {
    "delivered_location": {
        "borehole_research_fk": [1, 2, 3],
        "horizontal_positioning_method": ["RTK", "RTK", "RTK"],
    },
    "delivered_vertical_position": {
        "borehole_research_fk": [1, 2],
        "offset": [1.083, 0.903],
        "vertical_datum": ["NAP", "NAP"],
        "vertical_positioning_method": ["GPS", "GPS"],
    },
    "boring": {
        "borehole_research_fk": [1, 2, 3],
        "boring_start_date": ["2020-01", "2020-02", None],
        "stop_criterion": ["einddiepte", "einddiepte", "einddiepte"],
    },
    "site_characteristic": {
        "borehole_research_fk": [1, 2, 3],
        "land_use": ["grasland", "akkerMais", "bos"],
    },
    "borehole_sample_description": {
        "borehole_research_fk": [1, 2, 3],
        "description_method": ["AlterraTD19A", "AlterraTD19A", "AlterraTD19A"],
    },
    "descriptive_borehole_log": {
        "borehole_sample_description_fk": [1, 2, 3],
        "root_penetrable_depth": [0.6, 0.4, None],
        "mean_highest_groundwater_level": [0.1, 0.2, None],
    },
    "soil_classification": {
        "borehole_sample_description_fk": [1, 2, 3],
        "code_group": ["kleigrond", "zandgrond", "zandgrond"],
        "classification_code": [
            "  R5x  315  b   ",
            "  Y21  230      ",
            "  Y21  230      ",
        ],
        "soil_class": ["ooivaaggrondRivierklei", "beekeerdgrond", "beekeerdgrond"],
    },
    # Unordered on purpose: the header orders the feature bottoms by depth
    "feature_bottom": {
        "soil_classification_fk": [1, 1, 2],
        "feature": ["zandPleistoceen", "grofZandGrind", "geen"],
        "begin_depth": [1.5, 0.7, None],
    },
    "soil_layer": {
        "descriptive_borehole_log_fk": [1, 1, 2, 3],
        "upper_boundary": [0.0, 0.3, 0.0, 0.0],
        "lower_boundary": [0.3, 1.0, 0.5, 1.0],
        "anthropogenic": ["nee", "nee", "nee", "nee"],
        "number_of_layer_components": [2, 1, 1, 1],
    },
    "layer_component": {
        "soil_layer_fk": [1, 1, 2, 3, 4],
        "horizon_code": ["A", "Cw", "C", "A", "A"],
        "volume_percentage": [60, 40, 100, 100, 100],
        "depositional_characteristic": [
            "fluviatielRijnHoloceen",
            "fluviatielRijnHoloceen",
            "fluviatielRijnHoloceen",
            "dekzandLaatWeichselien",
            "dekzandLaatWeichselien",
        ],
    },
    "soil_type": {
        "layer_component_fk": [1, 2, 3, 4, 5],
        "standard_soil_name": [
            "sterkSiltigeKlei",
            "zwakZandigeKlei",
            "zwakZandigeKlei",
            "zwakSiltigZand",
            "zwakSiltigZand",
        ],
        "organic_matter_class": ["matigHumeus", "zwakHumeus", None, None, None],
        "sand_median": [None, None, None, "fijn", "fijn"],
    },
    "fraction_distribution": {
        "soil_type_fk": [1],
        "gravel_content": [0.0],
        "shell_matter_content": [0.0],
        "organic_matter_content": [5.0],
        "fine_fraction_content": [95.0],
    },
    "fine_fraction_distribution": {
        "fraction_distribution_fk": [1],
        "clay_content": [30],
        "silt_content": [50],
        "sand_content": [20],
    },
    "incomplete_fraction_specification": {
        "soil_type_fk": [2],
        "organic_matter_content": [3.5],
        "clay_content": [27],
    },
    "borehole_sample_analysis": {
        "borehole_research_fk": [1, 2],
        "analysis_type": ["nietGespecificeerd", "nietGespecificeerd"],
    },
    "investigated_interval": {
        "borehole_sample_analysis_fk": [1, 1, 2],
        "begin_depth": [0.0, 0.3, 0.1],
        "end_depth": [0.2, 0.5, 0.4],
        "location_specific": ["ja", "ja", "ja"],
    },
    "dry_bulk_density_determination": {
        "investigated_interval_fk": [1],
        "determination_method": ["ring"],
        "dry_bulk_density": [1.25],
    },
    "organic_matter_content_determination": {
        "investigated_interval_fk": [2],
        "determination_method": ["gloeiverlies"],
        "organic_matter_content": [8.5],
    },
    "phdetermination": {
        "investigated_interval_fk": [1],
        "determination_method": ["KCl"],
        "p_h": [5.6],
    },
    "particle_size_distribution_determination": {
        "investigated_interval_fk": [2],
        "determination_method": ["laser"],
    },
    "basic_particle_size_distribution": {
        "particle_size_distribution_determination_fk": [1],
        "fraction_smaller50um": [30.0],
        "fraction50to63um": [10.0],
        "fraction63to2000um": [60.0],
    },
    "standard_distribution_fraction_smaller50um": {
        "basic_particle_size_distribution_fk": [1],
        "fraction0to2um": [10.0],
        "fraction2to16um": [12.0],
        "fraction16to50um": [8.0],
    },
    "standard_distribution_fraction63to2000um": {
        "basic_particle_size_distribution_fk": [1],
        "fraction63to105um": [10.0],
        "fraction105to210um": [30.0],
        "fraction210to420um": [15.0],
        "fraction420to2000um": [5.0],
    },
    "detailed_distribution_fraction_smaller50um": {
        "basic_particle_size_distribution_fk": [1],
        "fraction0to2um": [10.0],
        "fraction2to4um": [2.0],
        "fraction4to8um": [3.0],
        "fraction8to16um": [7.0],
        "fraction16to25um": [3.0],
        "fraction25to35um": [3.0],
        "fraction35to50um": [2.0],
    },
    "detailed_distribution_fraction63to2000um": {
        "basic_particle_size_distribution_fk": [1],
        "fraction63to105um": [10.0],
        "fraction105to210um": [30.0],
        "fraction210to300um": [8.0],
        "fraction300to420um": [7.0],
        "fraction420to600um": [2.0],
        "fraction600to850um": [1.0],
        "fraction850to1200um": [1.0],
        "fraction1200to1700um": [1.0],
        "fraction1700to2000um": [0.0],
    },
}

# Bounding boxes around BHR1 and BHR2 (BHR3 lies at 6E, 53N)
BBOX_BHR12 = (4.5, 51.5, 5.5, 52.5)
BBOX_BHR12_RD = (110_000, 430_000, 190_000, 480_000)


@pytest.fixture(scope="module")
def bhrp_gpkg(tmp_path_factory):
    path = tmp_path_factory.mktemp("bhrp") / "bhrp.gpkg"
    boreholes = gpd.GeoDataFrame(
        {
            "borehole_research_pk": [1, 2, 3],
            "bro_id": ["BHR1", "BHR2", "BHR3"],
            "quality_regime": ["IMBRO/A", "IMBRO/A", "IMBRO/A"],
            "survey_purpose": [None, None, None],
            "discipline": ["bodemkunde", "bodemkunde", "bodemkunde"],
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
def test_read_header(bhrp_gpkg):
    header = bhrp.read_header(bhrp_gpkg)
    assert_array_equal(
        header.columns,
        [
            "bro_id",
            "surface",
            "vertical_datum",
            "quality_regime",
            "boring_start_date",
            "stop_criterion",
            "root_penetrable_depth",
            "ghg",
            "soil_code_group",
            "soil_class",
            "soil_classification_code",
            "land_use",
            "geometry",
            "x",
            "y",
        ],
    )
    assert "end" not in header.columns
    assert_array_equal(header["bro_id"], ["BHR1", "BHR2", "BHR3"])
    assert_array_equal(header["surface"], [1.083, 0.903, np.nan])
    assert_array_equal(header["root_penetrable_depth"], [0.6, 0.4, np.nan])
    assert_array_equal(header["land_use"], ["grasland", "akkerMais", "bos"])
    assert_array_equal(
        header["soil_classification_code"], ["R5x  315  b", "Y21  230", "Y21  230"]
    )
    assert_array_equal(header["x"], [5.0, 5.1, 6.0])
    assert_array_equal(header["y"], [52.0, 52.1, 53.0])


@pytest.mark.unittest
def test_read_header_options(bhrp_gpkg):
    header = bhrp.read_header(
        bhrp_gpkg, bbox=BBOX_BHR12_RD, bbox_crs=28992, read_geometry=False
    )
    assert_array_equal(header["bro_id"], ["BHR1", "BHR2"])
    assert "geometry" not in header.columns

    header = bhrp.read_header(bhrp_gpkg, sql_filter="br.bro_id = 'BHR1'")
    assert_array_equal(header["bro_id"], ["BHR1"])


@pytest.mark.parametrize("drop_all_missing", [True, False])
def test_read_header_drop_all_missing(bhrp_gpkg, drop_all_missing):
    header = bhrp.read_header(bhrp_gpkg, drop_all_missing=drop_all_missing)
    assert ("boring_start_date" in header.columns) is True
    assert ("boring_end_date" in header.columns) is not drop_all_missing


@pytest.mark.unittest
def test_read_header_empty(bhrp_gpkg):
    assert bhrp.read_header(bhrp_gpkg, sql_filter="br.bro_id = 'X'").empty


@pytest.mark.unittest
def test_read_layers(bhrp_gpkg):
    layers = bhrp.read_layers(bhrp_gpkg, read_geometry=False)
    assert_array_equal(
        layers.columns,
        [
            "bro_id",
            "surface",
            "upper_boundary",
            "lower_boundary",
            "horizon_code",
            "standard_soil_name",
            "sand_median",
            "organic_matter_class",
            "fine_fraction_perc",
            "gravel_perc",
            "organic_matter_perc",
            "shell_matter_perc",
            "lutum_perc",
            "silt_perc",
            "sand_perc",
            "incomplete_organic_matter_perc",
            "incomplete_lutum_perc",
            "volume_percentage",
            "depositional_characteristic",
            "anthropogenic",
        ],
    )
    # Layer components with identical boundaries are returned as separate rows
    assert_array_equal(layers["bro_id"], ["BHR1", "BHR1", "BHR1", "BHR2", "BHR3"])
    assert_array_equal(layers["surface"], [1.083, 1.083, 1.083, 0.903, np.nan])
    assert_array_equal(layers["upper_boundary"], [0.0, 0.0, 0.3, 0.0, 0.0])
    assert_array_equal(layers["lower_boundary"], [0.3, 0.3, 1.0, 0.5, 1.0])
    assert_array_equal(layers["horizon_code"], ["A", "Cw", "C", "A", "A"])
    assert_array_equal(layers["volume_percentage"], [60, 40, 100, 100, 100])
    assert_array_equal(
        layers["standard_soil_name"],
        [
            "sterkSiltigeKlei",
            "zwakZandigeKlei",
            "zwakZandigeKlei",
            "zwakSiltigZand",
            "zwakSiltigZand",
        ],
    )
    assert_array_equal(layers["lutum_perc"], [30, np.nan, np.nan, np.nan, np.nan])
    assert_array_equal(
        layers["incomplete_lutum_perc"], [np.nan, 27, np.nan, np.nan, np.nan]
    )


@pytest.mark.unittest
def test_collapse_horizons(bhrp_gpkg):
    layers = bhrp.read_layers(bhrp_gpkg, read_geometry=False)
    with pytest.warns(UserWarning, match="collapsed into one layer"):
        collapsed = bhrp._collapse_horizons(layers)

    assert_array_equal(collapsed["bro_id"], ["BHR1", "BHR1", "BHR2", "BHR3"])
    assert_array_equal(collapsed["upper_boundary"], [0.0, 0.3, 0.0, 0.0])
    assert_array_equal(collapsed["lower_boundary"], [0.3, 1.0, 0.5, 1.0])
    assert collapsed["horizon_code"].to_list() == [("A", "Cw"), "C", "A", "A"]
    assert collapsed["volume_percentage"].to_list() == [(60, 40), 100, 100, 100]
    assert collapsed["standard_soil_name"].to_list()[0] == str(
        ("sterkSiltigeKlei", "zwakZandigeKlei")
    )
    assert_array_equal(collapsed["lutum_perc"], [30, np.nan, np.nan, np.nan])
    assert_array_equal(collapsed["incomplete_lutum_perc"], [27, np.nan, np.nan, np.nan])
    assert list(collapsed.columns) == list(layers.columns)


@pytest.mark.unittest
def test_collapse_horizons_no_duplicates_no_warning(bhrp_gpkg):
    layers = bhrp.read_layers(bhrp_gpkg, read_geometry=False)
    layers = layers[layers["bro_id"] != "BHR1"]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        collapsed = bhrp._collapse_horizons(layers)
    assert len(collapsed) == len(layers)


@pytest.mark.unittest
def test_read_layers_all_columns(bhrp_gpkg):
    layers = bhrp.read_layers(bhrp_gpkg, drop_all_missing=False)
    assert "saturated_permeability" in layers.columns
    assert "geometry" in layers.columns
    assert layers["saturated_permeability"].isna().all()


@pytest.mark.unittest
def test_read_layers_bbox(bhrp_gpkg):
    layers = bhrp.read_layers(bhrp_gpkg, bbox=BBOX_BHR12)
    assert set(layers["bro_id"]) == {"BHR1", "BHR2"}
    assert "geometry" in layers.columns


@pytest.mark.unittest
def test_read_interval_data(bhrp_gpkg):
    intervals = bhrp.read_interval_data(bhrp_gpkg, read_geometry=False)
    assert set(intervals) == set(bhrp.INTERVAL_QUERIES)

    investigated = intervals["investigated"]
    assert_array_equal(
        investigated.columns,
        [
            "bro_id",
            "upper_boundary",
            "lower_boundary",
            "analysis_type",
            "location_specific",
        ],
    )
    assert_array_equal(investigated["bro_id"], ["BHR1", "BHR1", "BHR2"])
    assert_array_equal(investigated["upper_boundary"], [0.0, 0.3, 0.1])
    assert_array_equal(investigated["lower_boundary"], [0.2, 0.5, 0.4])

    density = intervals["dry_bulk_density"]
    assert_array_equal(density["bro_id"], ["BHR1"])
    assert_array_equal(density["upper_boundary"], [0.0])
    assert_array_equal(density["dry_bulk_density"], [1.25])

    organic_matter = intervals["organic_matter_content"]
    assert_array_equal(organic_matter["bro_id"], ["BHR1"])
    assert_array_equal(organic_matter["upper_boundary"], [0.3])
    assert_array_equal(organic_matter["organic_matter_content"], [8.5])

    ph = intervals["ph"]
    assert_array_equal(ph["bro_id"], ["BHR1"])
    assert_array_equal(ph["ph"], [5.6])


@pytest.mark.unittest
def test_read_interval_data_without_records(bhrp_gpkg):
    intervals = bhrp.read_interval_data(bhrp_gpkg)
    assert intervals["organic_carbon_content"].empty


@pytest.mark.unittest
def test_read_interval_data_bbox_and_filter(bhrp_gpkg):
    intervals = bhrp.read_interval_data(
        bhrp_gpkg, bbox=BBOX_BHR12, sql_filter="br.bro_id = 'BHR2'"
    )
    assert_array_equal(intervals["investigated"]["bro_id"], ["BHR2"])
    assert "geometry" in intervals["investigated"].columns

    outside = bhrp.read_interval_data(bhrp_gpkg, bbox=(5.5, 52.5, 6.5, 53.5))
    assert all(data.empty for data in outside.values())


@pytest.mark.unittest
def test_read_particle_distributions_standard(bhrp_gpkg):
    standard = bhrp.read_particle_distributions(
        bhrp_gpkg, "standard", read_geometry=False
    )
    assert_array_equal(
        standard.columns,
        [
            "bro_id",
            "upper_boundary",
            "lower_boundary",
            "determination_method",
            "fraction_smaller50um",
            "fraction50to63um",
            "fraction63to2000um",
            "fraction0to2um",
            "fraction2to16um",
            "fraction16to50um",
            "fraction63to105um",
            "fraction105to210um",
            "fraction210to420um",
            "fraction420to2000um",
        ],
    )
    assert_array_equal(standard["bro_id"], ["BHR1"])
    assert_array_equal(standard.iloc[0, 1:3], [0.3, 0.5])
    assert_array_equal(standard.iloc[0, 4:7], [30.0, 10.0, 60.0])
    assert_array_equal(standard.iloc[0, 7:10], [10.0, 12.0, 8.0])
    assert_array_equal(standard.iloc[0, 10:], [10.0, 30.0, 15.0, 5.0])


@pytest.mark.unittest
def test_read_particle_distributions_detailed(bhrp_gpkg):
    detailed = bhrp.read_particle_distributions(bhrp_gpkg, "detailed")
    assert "geometry" in detailed.columns
    assert "fraction16to25um" in detailed.columns
    assert "fraction1700to2000um" in detailed.columns

    # Fractions below 50 um and above 63 um both add up to their basic fraction
    assert detailed.iloc[0, 7:14].sum() == detailed.loc[0, "fraction_smaller50um"]
    assert detailed.iloc[0, 14:23].sum() == detailed.loc[0, "fraction63to2000um"]


@pytest.mark.unittest
def test_read_particle_distributions_bbox(bhrp_gpkg):
    outside = bhrp.read_particle_distributions(bhrp_gpkg, bbox=(5.5, 52.5, 6.5, 53.5))
    assert outside.empty


@pytest.mark.unittest
def test_read_particle_distributions_invalid_kind(bhrp_gpkg):
    with pytest.raises(ValueError, match="kind must be"):
        bhrp.read_particle_distributions(bhrp_gpkg, "other")


@pytest.mark.unittest
@pytest.mark.filterwarnings("ignore:Layers with identical boundaries:UserWarning")
def test_read_bhrp_geopackage(bhrp_gpkg):
    collection = bhrp.read_bhrp_geopackage(bhrp_gpkg)

    assert isinstance(collection, Collection)
    # BHR3 has no surface level and is dropped
    assert_array_equal(collection.header["bro_id"], ["BHR1", "BHR2"])
    assert_array_equal(collection.data["bro_id"], ["BHR1"] * 2 + ["BHR2"])
    assert_array_equal(collection.data["upper_boundary"], [0.0, 0.3, 0.0])
    assert_array_equal(collection.data["lower_boundary"], [0.3, 1.0, 0.5])


@pytest.mark.parametrize(
    "bro_ids, expected",
    [
        ("BHR1", ["BHR1"]),
        (["BHR2"], ["BHR2"]),
        (["BHR1", "BHR2"], ["BHR1", "BHR2"]),
        (["BHR1", "BHR3"], ["BHR1"]),
    ],
)
@pytest.mark.filterwarnings("ignore:Layers with identical boundaries:UserWarning")
def test_read_bhrp_geopackage_bro_ids(bhrp_gpkg, bro_ids, expected):
    collection = bhrp.read_bhrp_geopackage(bhrp_gpkg, bro_ids=bro_ids)
    assert_array_equal(collection.header["bro_id"], expected)
    assert set(collection.data["bro_id"]) == set(expected)


@pytest.mark.unittest
def test_read_bhrp_geopackage_bbox_and_bro_ids(bhrp_gpkg):
    collection = bhrp.read_bhrp_geopackage(
        bhrp_gpkg, bro_ids=["BHR2", "BHR3"], bbox=BBOX_BHR12
    )
    assert_array_equal(collection.header["bro_id"], ["BHR2"])
    assert set(collection.data["bro_id"]) == {"BHR2"}


@pytest.mark.unittest
def test_empty_bbox_returns_empty(bhrp_gpkg):
    far_away = (0.0, 40.0, 0.1, 40.1)
    assert bhrp.read_header(bhrp_gpkg, bbox=far_away).empty
    assert bhrp.read_layers(bhrp_gpkg, bbox=far_away).empty
    with pytest.raises(ValueError, match="No boreholes found"):
        bhrp.read_bhrp_geopackage(bhrp_gpkg, bbox=far_away)
