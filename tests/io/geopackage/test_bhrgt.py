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


# Columns per table; primary keys are autoincremented so foreign keys refer to row order.
# - BHR1: layers 0-0.9 and 0.9-3.0 and a not described interval 3.0-5.0.
# - BHR2: layers 0-0.4 and 0.4-3.0.
# - BHR3: lies outside the bounding boxes and has no vertical position, so its surface is
#   missing.
# - BHR4: lies outside the bounding boxes and has three descriptive logs (log 4: "lab",
#   log 5: "veld", log 6: "lab"), so its bro_id is suffixed per log. Log 6 has a layer
#   1.0-3.0 and a not described interval 3.0-4.0.
DATA = {
    "delivered_location": {
        "borehole_research_fk": [1, 2, 3, 4],
        "horizontal_positioning_method": ["RTK", "RTK", "RTK", "RTK"],
    },
    "delivered_vertical_position": {
        "borehole_research_fk": [1, 2, 4],
        "offset": [1.083, 0.903, 2.0],
        "vertical_datum": ["NAP", "NAP", "NAP"],
        "vertical_positioning_method": ["GPS", "GPS", "GPS"],
    },
    "boring": {
        "borehole_research_fk": [1, 2, 3, 4],
        "final_depth_boring": [5.0, 3.0, 1.0, 4.0],
        "boring_start_date": ["2020-01-01", "2020-01-02", None, None],
    },
    "bored_interval": {
        "boring_fk": [1, 1, 2],
        "begin_depth": [0.0, 3.0, 0.0],
        "end_depth": [3.0, 5.0, 3.0],
        "boring_technique": ["handboring", "pulsboring", "handboring"],
        "bored_diameter": [62, 90, 62],
    },
    "sampled_interval": {
        "boring_fk": [1, 1, 2],
        "begin_depth": [0.0, 1.0, 0.0],
        "end_depth": [1.0, 2.0, 1.0],
        "sampling_method": ["handmatig", "handmatig", "handmatig"],
    },
    "sampler": {
        "sampled_interval_fk": [1],
        "sampler_type": ["gutsboor"],
    },
    "completed_interval": {
        "boring_fk": [1, 2],
        "begin_depth": [0.0, 0.0],
        "end_depth": [5.0, 3.0],
        "backfill_material": ["bentoniet", "bentoniet"],
    },
    "borehole_sample_description": {
        "borehole_research_fk": [1, 2, 3, 4],
    },
    "descriptive_borehole_log": {
        "borehole_sample_description_fk": [1, 2, 3, 4, 4, 4],
        "description_location": ["veld", "veld", "veld", "lab", "veld", "lab"],
    },
    "layer": {
        "descriptive_borehole_log_fk": [1, 1, 2, 2, 3, 4, 5, 5, 6],
        "upper_boundary": [0.0, 0.9, 0.0, 0.4, 0.0, 0.0, 0.0, 2.0, 1.0],
        "lower_boundary": [0.9, 3.0, 0.4, 3.0, 1.0, 1.0, 2.0, 4.0, 3.0],
    },
    # The organic matter class is in the NEN5104 column or in the general column
    "soil": {
        "layer_fk": [1, 2, 3, 4, 5, 6, 7, 8, 9],
        "geotechnical_soil_name": [
            "klei",
            "zand",
            "sterkZandigeKlei",
            "zand",
            "zand",
            "klei",
            "zand",
            "zand",
            "klei",
        ],
        "sand_median_class": [
            None,
            "middelgrof",
            None,
            "fijn",
            "fijn",
            None,
            "fijn",
            "fijn",
            None,
        ],
        "organic_matter_content_class_nen5104": [
            "zwakOrganisch",
            None,
            "nietOrganisch",
            None,
            None,
            None,
            None,
            None,
            None,
        ],
        "organic_matter_content_class": [
            None,
            "nietOrganisch",
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        ],
        "colour": [
            "donkerbruin",
            "standaardGrijs",
            "standaardBruin",
            "standaardGrijs",
            "standaardGrijs",
            "donkerbruin",
            "standaardGrijs",
            "standaardGrijs",
            "standaardBruin",
        ],
    },
    "grainshape": {
        "soil_fk": [2],
        "size_fraction": ["zand"],
        "angularity": ["subrond"],
        "sphericity": ["bol"],
    },
    "not_described_interval": {
        "descriptive_borehole_log_fk": [1, 6],
        "begin_depth": [3.0, 3.0],
        "end_depth": [5.0, 4.0],
        "no_description_reason": ["nietBeschreven", "beschrijvingOnvoldoende"],
    },
    "borehole_sample_analysis": {
        "borehole_research_fk": [1, 2],
    },
    "investigated_interval": {
        "borehole_sample_analysis_fk": [1, 1, 2],
        "begin_depth": [0.0, 1.0, 0.2],
        "end_depth": [0.5, 1.5, 0.6],
    },
    "investigated_material": {
        "investigated_interval_fk": [1, 3],
        "geotechnical_soil_name": ["klei", "sterkZandigeKlei"],
        "colour": ["donkerbruin", "standaardBruin"],
    },
    "water_content_determination": {
        "investigated_interval_fk": [1, 3],
        "determination_method": ["droogstoof", "droogstoof"],
    },
    "determination_result": {
        "water_content_determination_fk": [1, 2],
        "water_content": [45.2, 28.7],
        "drying_temperature": ["105", "105"],
    },
    "organic_matter_content_determination": {
        "investigated_interval_fk": [1],
        "determination_method": ["gloeiverlies"],
        "organic_matter_content": [8.5],
    },
    "volumetric_mass_density_determination": {
        "investigated_interval_fk": [2],
        "determination_method": ["volumetrisch"],
        "volumetric_mass_density": [1850.0],
    },
    "particle_size_distribution_determination": {
        "investigated_interval_fk": [2],
        "determination_method": ["laser"],
    },
    "basic_particle_size_distribution": {
        "particle_size_distribution_determination_fk": [1],
        "fraction_smaller63um": [20.0],
        "fraction_larger63um": [80.0],
    },
    "standard_distribution_fraction_smaller63um": {
        "basic_particle_size_distribution_fk": [1],
        "fraction0to2um": [5.0],
        "fraction2to32um": [10.0],
        "fraction32to50um": [3.0],
        "fraction50to63um": [2.0],
    },
    "standard_distribution_fraction_larger63um": {
        "basic_particle_size_distribution_fk": [1],
        "fraction63to90um": [8.0],
        "fraction90to125um": [12.0],
        "fraction125to180um": [20.0],
        "fraction180to250um": [25.0],
        "fraction250to355um": [15.0],
    },
    "detailed_distribution_fraction_smaller63um": {
        "basic_particle_size_distribution_fk": [1],
        "fraction0to2um": [3.0],
        "fraction2to4um": [2.0],
        "fraction4to8um": [4.0],
        "fraction8to16um": [5.0],
        "fraction16to32um": [3.0],
        "fraction32to50um": [2.0],
        "fraction50to63um": [1.0],
    },
    "detailed_distribution_fraction_larger63um": {
        "basic_particle_size_distribution_fk": [1],
        "fraction63to75um": [3.0],
        "fraction75to90um": [5.0],
        "fraction90to106um": [5.0],
        "fraction106to125um": [7.0],
        "fraction125to150um": [8.0],
        "fraction150to180um": [12.0],
        "fraction180to212um": [12.0],
        "fraction212to250um": [13.0],
        "fraction250to355um": [15.0],
    },
}

# Bounding boxes around BHR1 and BHR2 (BHR3 lies at 6E, 53N)
BBOX_BHR12 = (4.5, 51.5, 5.5, 52.5)
BBOX_BHR12_RD = (110_000, 430_000, 190_000, 480_000)


@pytest.fixture(scope="module")
def bhrgt_gpkg(tmp_path_factory):
    path = tmp_path_factory.mktemp("bhrgt") / "bhrgt.gpkg"
    boreholes = gpd.GeoDataFrame(
        {
            "borehole_research_pk": [1, 2, 3, 4],
            "bro_id": ["BHR1", "BHR2", "BHR3", "BHR4"],
            "quality_regime": ["IMBRO", "IMBRO", "IMBRO", "IMBRO"],
            "survey_purpose": [None, None, None, None],
        },
        geometry=[
            Point(5.0, 52.0),
            Point(5.1, 52.1),
            Point(6.0, 53.0),
            Point(7.0, 53.0),
        ],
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
            "boring_start_date",
            "geometry",
            "x",
            "y",
            "end",
        ],
    )
    assert_array_equal(
        header["bro_id"],
        ["BHR1", "BHR2", "BHR3", "BHR4_lab_4", "BHR4_lab_6", "BHR4_veld_5"],
    )
    assert_array_equal(header["surface"], [1.083, 0.903, np.nan, 2.0, 2.0, 2.0])
    assert_array_equal(header["final_depth_boring"], [5.0, 3.0, 1.0, 4.0, 4.0, 4.0])
    assert_array_equal(
        header["boring_start_date"].dropna(), ["2020-01-01", "2020-01-02"]
    )
    assert_array_equal(
        header["boring_start_date"].isna(), [False, False, True, True, True, True]
    )
    assert_array_equal(header["x"], [5.0, 5.1, 6.0, 7.0, 7.0, 7.0])
    assert_array_equal(header["y"], [52.0, 52.1, 53.0, 53.0, 53.0, 53.0])
    assert_array_almost_equal(header["end"], [-3.917, -2.097, np.nan, -2.0, -2.0, -2.0])


@pytest.mark.unittest
def test_read_header_options(bhrgt_gpkg):
    header = bhrgt.read_header(
        bhrgt_gpkg, bbox=BBOX_BHR12_RD, bbox_crs=28992, read_geometry=False
    )
    assert_array_equal(header["bro_id"], ["BHR1", "BHR2"])
    assert "geometry" not in header.columns

    header = bhrgt.read_header(bhrgt_gpkg, sql_filter="br.bro_id = 'BHR1'")
    assert_array_equal(header["bro_id"], ["BHR1"])


@pytest.mark.parametrize("drop_all_missing", [True, False])
def test_read_header_drop_all_missing(bhrgt_gpkg, drop_all_missing):
    header = bhrgt.read_header(bhrgt_gpkg, drop_all_missing=drop_all_missing)
    assert ("boring_start_date" in header.columns) is True
    assert ("boring_end_date" in header.columns) is not drop_all_missing


@pytest.mark.unittest
def test_read_header_empty(bhrgt_gpkg):
    assert bhrgt.read_header(bhrgt_gpkg, sql_filter="br.bro_id = 'X'").empty


@pytest.mark.unittest
def test_read_layers(bhrgt_gpkg):
    layers = bhrgt.read_layers(bhrgt_gpkg, read_geometry=False)
    assert_array_equal(
        layers.columns,
        [
            "bro_id",
            "surface",
            "upper_boundary",
            "lower_boundary",
            "soil_name_nen5104",
            "geotechnical_soil_name",
            "sand_median_class",
            "grainshape_size_fraction",
            "grainshape_angularity",
            "grainshape_sphericity",
            "organic_matter",
            "colour",
        ],
    )
    assert_array_equal(
        layers["bro_id"],
        [
            "BHR1",
            "BHR1",
            "BHR1",
            "BHR2",
            "BHR2",
            "BHR3",
            "BHR4_lab_4",
            "BHR4_lab_6",
            "BHR4_lab_6",
            "BHR4_veld_5",
            "BHR4_veld_5",
        ],
    )
    assert_array_equal(
        layers["surface"], [1.083] * 3 + [0.903] * 2 + [np.nan] + [2.0] * 5
    )
    assert_array_equal(
        layers["upper_boundary"],
        [0.0, 0.9, 3.0, 0.0, 0.4, 0.0, 0.0, 1.0, 3.0, 0.0, 2.0],
    )
    assert_array_equal(
        layers["lower_boundary"],
        [0.9, 3.0, 5.0, 0.4, 3.0, 1.0, 1.0, 3.0, 4.0, 2.0, 4.0],
    )
    # Undescribed intervals only belong to the log they were described in
    assert_array_equal(
        layers["soil_name_nen5104"].to_list(),
        [np.nan, np.nan, "nietBeschreven"]
        + [np.nan] * 5
        + ["beschrijvingOnvoldoende", np.nan, np.nan],
    )
    assert_array_equal(
        layers["geotechnical_soil_name"].to_list(),
        ["klei", "zand", np.nan, "sterkZandigeKlei", "zand", "zand"]
        + ["klei", "klei", np.nan, "zand", "zand"],
    )
    assert_array_equal(
        layers["sand_median_class"].to_list(),
        [np.nan, "middelgrof", np.nan, np.nan, "fijn", "fijn"]
        + [np.nan, np.nan, np.nan, "fijn", "fijn"],
    )
    assert_array_equal(
        layers["grainshape_size_fraction"].to_list(),
        [np.nan, "zand"] + [np.nan] * 9,
    )
    assert_array_equal(
        layers["organic_matter"].to_list(),
        ["zwakOrganisch", "nietOrganisch", np.nan, "nietOrganisch"] + [np.nan] * 7,
    )
    assert_array_equal(
        layers["colour"].to_list(),
        [
            "donkerbruin",
            "standaardGrijs",
            np.nan,
            "standaardBruin",
            "standaardGrijs",
            "standaardGrijs",
            "donkerbruin",
            "standaardBruin",
            np.nan,
            "standaardGrijs",
            "standaardGrijs",
        ],
    )


@pytest.mark.unittest
def test_read_layers_all_columns(bhrgt_gpkg):
    layers = bhrgt.read_layers(bhrgt_gpkg, drop_all_missing=False)
    assert_array_equal(
        layers.columns,
        [
            "bro_id",
            "surface",
            "upper_boundary",
            "lower_boundary",
            "soil_name_nen5104",
            "geotechnical_soil_name",
            "sand_median_class",
            "sand_sorting_nen5104",
            "grainshape_size_fraction",
            "grainshape_angularity",
            "grainshape_sphericity",
            "grainshape_roughness",
            "layer_special_material",
            "gravel_median_class",
            "gravel_content_class_nen5104",
            "organic_matter",
            "colour",
            "carbonate_content_class",
            "fine_soil_consistency",
            "peat_type",
            "organic_soil_texture",
            "organic_soil_consistency",
            "peat_tensile_strength",
            "bedded",
            "bedding",
            "interbedding",
            "mottled",
            "geotechnical_depositional_characteristic",
            "depositional_age",
            "tertiary_constituent",
            "dispersed_inhomogeneity",
            "anthropogenic",
            "geometry",
        ],
    )


@pytest.mark.unittest
def test_read_layers_bbox(bhrgt_gpkg):
    layers = bhrgt.read_layers(bhrgt_gpkg, bbox=BBOX_BHR12)
    assert set(layers["bro_id"]) == {"BHR1", "BHR2"}
    assert "geometry" in layers.columns


@pytest.mark.unittest
def test_read_interval_data(bhrgt_gpkg):
    intervals = bhrgt.read_interval_data(bhrgt_gpkg, read_geometry=False)
    assert set(intervals) == set(bhrgt.INTERVAL_QUERIES)

    bored = intervals["bored"]
    assert_array_equal(
        bored.columns,
        [
            "bro_id",
            "upper_boundary",
            "lower_boundary",
            "boring_technique",
            "bored_diameter",
        ],
    )
    assert_array_equal(bored["bro_id"], ["BHR1", "BHR1", "BHR2"])
    assert_array_equal(bored["upper_boundary"], [0.0, 3.0, 0.0])
    assert_array_equal(bored["lower_boundary"], [3.0, 5.0, 3.0])
    assert_array_equal(
        bored["boring_technique"], ["handboring", "pulsboring", "handboring"]
    )
    assert_array_equal(bored["bored_diameter"], [62, 90, 62])

    sampled = intervals["sampled"]
    assert_array_equal(
        sampled.columns,
        [
            "bro_id",
            "upper_boundary",
            "lower_boundary",
            "sampling_method",
            "sampler_type",
        ],
    )
    assert_array_equal(sampled["bro_id"], ["BHR1", "BHR1", "BHR2"])
    assert_array_equal(sampled["upper_boundary"], [0.0, 1.0, 0.0])
    assert_array_equal(sampled["lower_boundary"], [1.0, 2.0, 1.0])
    assert_array_equal(sampled["sampler_type"].to_list(), ["gutsboor", np.nan, np.nan])

    completed = intervals["completed"]
    assert_array_equal(
        completed.columns,
        ["bro_id", "upper_boundary", "lower_boundary", "backfill_material"],
    )
    assert_array_equal(completed["bro_id"], ["BHR1", "BHR2"])
    assert_array_equal(completed["lower_boundary"], [5.0, 3.0])


@pytest.mark.unittest
def test_read_interval_data_analysis(bhrgt_gpkg):
    intervals = bhrgt.read_interval_data(bhrgt_gpkg, read_geometry=False)

    investigated = intervals["investigated"]
    assert_array_equal(
        investigated.columns,
        [
            "bro_id",
            "upper_boundary",
            "lower_boundary",
            "geotechnical_soil_name",
            "colour",
        ],
    )
    assert_array_equal(investigated["bro_id"], ["BHR1", "BHR1", "BHR2"])
    assert_array_equal(investigated["upper_boundary"], [0.0, 1.0, 0.2])
    assert_array_equal(investigated["lower_boundary"], [0.5, 1.5, 0.6])
    assert_array_equal(
        investigated["geotechnical_soil_name"].to_list(),
        ["klei", np.nan, "sterkZandigeKlei"],
    )

    water_content = intervals["water_content"]
    assert_array_equal(
        water_content.columns,
        [
            "bro_id",
            "upper_boundary",
            "lower_boundary",
            "determination_method",
            "water_content",
            "drying_temperature",
        ],
    )
    assert_array_equal(water_content["bro_id"], ["BHR1", "BHR2"])
    assert_array_equal(water_content["upper_boundary"], [0.0, 0.2])
    assert_array_equal(water_content["water_content"], [45.2, 28.7])

    organic_matter = intervals["organic_matter_content"]
    assert_array_equal(organic_matter["bro_id"], ["BHR1"])
    assert_array_equal(organic_matter["organic_matter_content"], [8.5])

    density = intervals["volumetric_mass_density"]
    assert_array_equal(density["upper_boundary"], [1.0])
    assert_array_equal(density["volumetric_mass_density"], [1850.0])


@pytest.mark.unittest
@pytest.mark.parametrize(
    "key",
    [
        "contaminated",
        "excavated",
        "carbonate_content",
        "volumetric_mass_density_solids",
    ],
)
def test_read_interval_data_without_records(bhrgt_gpkg, key):
    intervals = bhrgt.read_interval_data(bhrgt_gpkg)
    assert intervals[key].empty


@pytest.mark.unittest
def test_read_interval_data_bbox_and_filter(bhrgt_gpkg):
    intervals = bhrgt.read_interval_data(
        bhrgt_gpkg, bbox=BBOX_BHR12, sql_filter="br.bro_id = 'BHR2'"
    )
    assert_array_equal(intervals["bored"]["bro_id"], ["BHR2"])
    assert "geometry" in intervals["bored"].columns


@pytest.mark.unittest
def test_read_particle_distributions_standard(bhrgt_gpkg):
    collection = bhrgt.read_particle_distributions(bhrgt_gpkg, "standard")
    assert isinstance(collection, Collection)
    assert_array_equal(collection.header["bro_id"], ["BHR1"])
    standard = collection.data
    assert_array_equal(
        standard.columns,
        [
            "bro_id",
            "upper_boundary",
            "lower_boundary",
            "determination_method",
            "fraction_smaller63um",
            "fraction_larger63um",
            "fraction0to2um",
            "fraction2to32um",
            "fraction32to50um",
            "fraction50to63um",
            "fraction63to90um",
            "fraction90to125um",
            "fraction125to180um",
            "fraction180to250um",
            "fraction250to355um",
        ],
    )
    assert_array_equal(standard["bro_id"], ["BHR1"])
    assert_array_equal(standard.iloc[0, 1:3], [1.0, 1.5])
    assert_array_equal(standard.iloc[0, 4:6], [20.0, 80.0])
    assert_array_equal(standard.iloc[0, 6:10], [5.0, 10.0, 3.0, 2.0])
    assert_array_equal(standard.iloc[0, 10:], [8.0, 12.0, 20.0, 25.0, 15.0])


@pytest.mark.unittest
def test_read_particle_distributions_detailed(bhrgt_gpkg):
    collection = bhrgt.read_particle_distributions(bhrgt_gpkg, "detailed")
    assert isinstance(collection, Collection)
    detailed = collection.data
    assert_array_equal(
        detailed.columns,
        [
            "bro_id",
            "upper_boundary",
            "lower_boundary",
            "determination_method",
            "fraction_smaller63um",
            "fraction_larger63um",
            "fraction0to2um",
            "fraction2to4um",
            "fraction4to8um",
            "fraction8to16um",
            "fraction16to32um",
            "fraction32to50um",
            "fraction50to63um",
            "fraction63to75um",
            "fraction75to90um",
            "fraction90to106um",
            "fraction106to125um",
            "fraction125to150um",
            "fraction150to180um",
            "fraction180to212um",
            "fraction212to250um",
            "fraction250to355um",
        ],
    )
    # Fractions below and above 63 um both add up to their basic fraction
    assert detailed.iloc[0, 6:13].sum() == detailed.loc[0, "fraction_smaller63um"]
    assert detailed.iloc[0, 13:22].sum() == detailed.loc[0, "fraction_larger63um"]


@pytest.mark.unittest
def test_read_particle_distributions_bbox(bhrgt_gpkg):
    with pytest.raises(ValueError, match="No distributions found"):
        bhrgt.read_particle_distributions(bhrgt_gpkg, bbox=(5.5, 52.5, 6.5, 53.5))


@pytest.mark.unittest
def test_read_particle_distributions_no_match(bhrgt_gpkg):
    with pytest.raises(ValueError, match="No distributions found"):
        bhrgt.read_particle_distributions(bhrgt_gpkg, sql_filter="br.bro_id = 'none'")


@pytest.mark.unittest
def test_read_particle_distributions_invalid_kind(bhrgt_gpkg):
    with pytest.raises(ValueError, match="kind must be"):
        bhrgt.read_particle_distributions(bhrgt_gpkg, "other")


@pytest.mark.unittest
def test_read_bhrgt_geopackage(bhrgt_gpkg):
    collection = bhrgt.read_bhrgt_geopackage(bhrgt_gpkg)

    assert isinstance(collection, Collection)
    # BHR3 has no surface level and is dropped
    assert_array_equal(
        collection.header["bro_id"],
        ["BHR1", "BHR2", "BHR4_lab_4", "BHR4_lab_6", "BHR4_veld_5"],
    )
    assert_array_equal(
        collection.data["bro_id"],
        ["BHR1"] * 3
        + ["BHR2"] * 2
        + ["BHR4_lab_4"]
        + ["BHR4_lab_6"] * 2
        + ["BHR4_veld_5"] * 2,
    )
    assert_array_equal(
        collection.data["upper_boundary"],
        [0.0, 0.9, 3.0, 0.0, 0.4, 0.0, 1.0, 3.0, 0.0, 2.0],
    )
    assert_array_equal(
        collection.data["lower_boundary"],
        [0.9, 3.0, 5.0, 0.4, 3.0, 1.0, 3.0, 4.0, 2.0, 4.0],
    )


@pytest.mark.parametrize(
    "bro_ids, expected",
    [
        ("BHR1", ["BHR1"]),
        (["BHR2"], ["BHR2"]),
        (["BHR1", "BHR2"], ["BHR1", "BHR2"]),
        (["BHR1", "BHR3"], ["BHR1"]),
    ],
)
def test_read_bhrgt_geopackage_bro_ids(bhrgt_gpkg, bro_ids, expected):
    collection = bhrgt.read_bhrgt_geopackage(bhrgt_gpkg, bro_ids=bro_ids)
    assert_array_equal(collection.header["bro_id"], expected)
    assert set(collection.data["bro_id"]) == set(expected)


@pytest.mark.unittest
def test_read_bhrgt_geopackage_bro_ids_with_multiple_logs(bhrgt_gpkg):
    collection = bhrgt.read_bhrgt_geopackage(bhrgt_gpkg, bro_ids="BHR4")
    assert sorted(collection.header["bro_id"]) == [
        "BHR4_lab_4",
        "BHR4_lab_6",
        "BHR4_veld_5",
    ]
    assert set(collection.data["bro_id"]) == set(collection.header["bro_id"])


@pytest.mark.unittest
def test_read_bhrgt_geopackage_bbox_and_bro_ids(bhrgt_gpkg):
    collection = bhrgt.read_bhrgt_geopackage(
        bhrgt_gpkg, bro_ids=["BHR2", "BHR3"], bbox=BBOX_BHR12
    )
    assert_array_equal(collection.header["bro_id"], ["BHR2"])
    assert set(collection.data["bro_id"]) == {"BHR2"}


@pytest.mark.unittest
def test_empty_bbox_returns_empty(bhrgt_gpkg):
    far_away = (0.0, 40.0, 0.1, 40.1)
    assert bhrgt.read_header(bhrgt_gpkg, bbox=far_away).empty
    assert bhrgt.read_layers(bhrgt_gpkg, bbox=far_away).empty
    with pytest.raises(ValueError, match="No boreholes found"):
        bhrgt.read_bhrgt_geopackage(bhrgt_gpkg, bbox=far_away)
