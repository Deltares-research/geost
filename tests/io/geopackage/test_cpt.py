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
from geost.io.pdok_geopackage import cpt

SCHEMA_FILE = Path(__file__).parents[2] / "data" / "pdok_cpt_schema.sql"

# Only the data tables are taken from the real schema. GDAL creates the geopackage
# metadata, rtree and sqlite_sequence tables, and geotechnical_cpt_survey is written
# with geopandas so it becomes a real geometry layer.
TABLE_DDL = re.compile(r'CREATE TABLE "(?P<name>\w+)" \(.*?\n\);', re.DOTALL)
SKIPPED_TABLES = {"geotechnical_cpt_survey"}


def load_table_ddl(schema_file: Path) -> str:
    statements = [
        m.group(0)
        for m in TABLE_DDL.finditer(schema_file.read_text(encoding="utf-8"))
        if m.group("name") not in SKIPPED_TABLES
    ]
    return "\n".join(statements)


# Columns per table;
# CPT2 has no vertical position, so its surface is missing. The second row of CPT1 has no
# penetration length, so the depth is used.
DATA = {
    "delivered_location": {
        "geotechnical_cpt_survey_fk": [1, 2],
    },
    "delivered_vertical_position": {
        "geotechnical_cpt_survey_fk": [1],
        "offset": [2.0],
        "vertical_datum": ["NAP"],
    },
    "cone_penetrometer_survey": {
        "geotechnical_cpt_survey_fk": [1, 2],
        "cpt_method": ["electrical", "electrical"],
        "dissipation_test_performed": ["yes", "no"],
    },
    "trajectory": {
        "cone_penetrometer_survey_fk": [1, 2],
        "final_depth": [3.0, 1.0],
    },
    "cone_penetration_test": {
        "cone_penetrometer_survey_fk": [1, 2],
        "start_time": ["2020-01-01T10:00:00Z", "2020-02-01T10:00:00Z"],
    },
    "cone_penetration_test_result": {
        "cone_penetration_test_fk": [1, 1, 2],
        "penetration_length": [2.0, None, 1.0],
        "depth": [1.9, 1.0, 1.0],
        "cone_resistance": [5.0, 3.0, 4.0],
    },
    "parameters": {
        "cone_penetrometer_survey_fk": [1, 2],
        "cone_resistance": ["ja", "ja"],
        "friction_ratio": ["ja", "nee"],
        "pore_pressure_u2": ["nee", "ja"],
    },
    "cone_penetrometer": {
        "cone_penetrometer_survey_fk": [1, 2],
    },
    "zero_load_measurement": {
        "cone_penetrometer_fk": [1],
        "cone_resistance_before": [0.1],
        "cone_resistance_after": [0.2],
        "inclination_ewbefore": [1],
        "pore_pressure_u2after": [0.3],
    },
    "dissipation_test": {
        "cone_penetrometer_survey_fk": [1],
        "penetration_length": [2.0],
        "start_time": ["2020-01-01T11:00:00Z"],
    },
    "dissipation_test_result": {
        "dissipation_test_fk": [1, 1],
        "elapsed_time": [20.0, 10.0],
        "cone_resistance": [1.0, 1.0],
        "pore_pressure_u2": [0.2, 0.1],
    },
}

# Bounding boxes around CPT1 only (CPT2 lies at 6E, 53N)
BBOX_CPT1 = (4.5, 51.5, 5.5, 52.5)
BBOX_CPT1_RD = (110_000, 430_000, 190_000, 480_000)


@pytest.fixture(scope="module")
def cpt_gpkg(tmp_path_factory):
    path = tmp_path_factory.mktemp("cpt") / "cpt.gpkg"
    surveys = gpd.GeoDataFrame(
        {
            "geotechnical_cpt_survey_pk": [1, 2],
            "bro_id": ["CPT1", "CPT2"],
            "quality_regime": ["IMBRO", "IMBRO"],
            "cpt_standard": [None, None],
            "applied_transformation": [None, None],
        },
        geometry=[Point(5.0, 52.0), Point(6.0, 53.0)],
        crs="EPSG:4258",
    )
    surveys.to_file(
        path,
        layer="geotechnical_cpt_survey",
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
def test_read_header(cpt_gpkg):
    header = cpt.read_header(cpt_gpkg)
    assert_array_equal(
        header.columns,
        [
            "bro_id",
            "surface",
            "vertical_datum",
            "final_depth",
            "quality_regime",
            "cpt_method",
            "dissipation_test_performed",
            "geometry",
            "x",
            "y",
            "end",
        ],
    )
    assert_array_equal(header["bro_id"], ["CPT1", "CPT2"])
    assert_array_equal(header["x"], [5.0, 6.0])
    assert_array_equal(header["y"], [52.0, 53.0])
    assert_array_equal(header["end"], [-1.0, np.nan])


@pytest.mark.parametrize("drop_all_missing", [True, False])
def test_read_header_drop_all_missing(cpt_gpkg, drop_all_missing):
    header = cpt.read_header(cpt_gpkg, drop_all_missing=drop_all_missing)
    assert ("cpt_standard" in header.columns) is not drop_all_missing


@pytest.mark.unittest
def test_read_header_without_geometry(cpt_gpkg):
    header = cpt.read_header(cpt_gpkg, read_geometry=False)
    assert "geometry" not in header.columns


@pytest.mark.parametrize(
    "kwargs",
    [
        {"sql_filter": "gcs.bro_id = 'CPT1'"},
        {"sql_filter": "WHERE gcs.bro_id = 'CPT1'"},
        {"bbox": BBOX_CPT1},
        {"bbox": BBOX_CPT1_RD, "bbox_crs": 28992},
    ],
)
def test_read_header_filters(cpt_gpkg, kwargs):
    header = cpt.read_header(cpt_gpkg, **kwargs)
    assert_array_equal(header["bro_id"], ["CPT1"])


@pytest.mark.unittest
def test_read_header_empty_result(cpt_gpkg):
    header = cpt.read_header(cpt_gpkg, sql_filter="gcs.bro_id = 'other'")
    assert header.empty


@pytest.mark.unittest
def test_read_header_bbox_combined_with_sql_filter(cpt_gpkg):
    header = cpt.read_header(cpt_gpkg, bbox=BBOX_CPT1, sql_filter="gcs.bro_id = 'CPT1'")
    assert_array_equal(header["bro_id"], ["CPT1"])

    header = cpt.read_header(cpt_gpkg, bbox=BBOX_CPT1, sql_filter="gcs.bro_id = 'CPT2'")
    assert header.empty


@pytest.mark.unittest
def test_read_bbox_without_cpts_returns_empty(cpt_gpkg):
    bbox = (0.0, 0.0, 1.0, 1.0)
    assert cpt.read_header(cpt_gpkg, bbox=bbox).empty
    assert cpt.read_data(cpt_gpkg, bbox=bbox).empty
    with pytest.raises(ValueError, match="No CPTs found"):
        cpt.read_cpt_geopackage(cpt_gpkg, bbox=bbox)


@pytest.mark.unittest
def test_read_data_sorted_with_depth(cpt_gpkg):
    data = cpt.read_data(cpt_gpkg)
    assert_array_equal(
        data.columns,
        ["bro_id", "surface", "depth", "start_time", "cone_resistance", "geometry"],
    )
    assert_array_equal(data["bro_id"], ["CPT1", "CPT1", "CPT2"])
    assert_array_equal(data["depth"], [1.0, 2.0, 1.0])
    assert_array_equal(data["cone_resistance"], [3.0, 5.0, 4.0])


@pytest.mark.unittest
def test_read_data_sorted_with_depth_not_drop_missing(cpt_gpkg):
    data = cpt.read_data(cpt_gpkg, drop_all_missing=False)
    assert_array_equal(
        data.columns,
        [
            "bro_id",
            "surface",
            "depth",
            "start_time",
            "elapsed_time",
            "cone_resistance",
            "corrected_cone_resistance",
            "net_cone_resistance",
            "magnetic_field_strength_x",
            "magnetic_field_strength_y",
            "magnetic_field_strength_z",
            "magnetic_field_strength_total",
            "electrical_conductivity",
            "inclination_ew",
            "inclination_ns",
            "inclination_x",
            "inclination_y",
            "inclination_resultant",
            "magnetic_inclination",
            "magnetic_declination",
            "local_friction",
            "pore_ratio",
            "temperature",
            "pore_pressure_u1",
            "pore_pressure_u2",
            "pore_pressure_u3",
            "friction_ratio",
            "geometry",
        ],
    )
    assert_array_equal(data["bro_id"], ["CPT1", "CPT1", "CPT2"])
    assert_array_equal(data["depth"], [1.0, 2.0, 1.0])
    assert_array_equal(data["cone_resistance"], [3.0, 5.0, 4.0])


@pytest.mark.parametrize("read_geometry", [True, False])
def test_read_data_read_geometry(cpt_gpkg, read_geometry):
    data = cpt.read_data(cpt_gpkg, read_geometry=read_geometry)
    assert ("geometry" in data.columns) is read_geometry


@pytest.mark.parametrize("drop_all_missing", [True, False])
def test_read_data_drop_all_missing(cpt_gpkg, drop_all_missing):
    data = cpt.read_data(cpt_gpkg, drop_all_missing=drop_all_missing)
    assert ("friction_ratio" in data.columns) is not drop_all_missing


@pytest.mark.unittest
@pytest.mark.parametrize(
    "kwargs", [{"bbox": BBOX_CPT1}, {"bbox": BBOX_CPT1_RD, "bbox_crs": 28992}]
)
def test_read_data_bbox(cpt_gpkg, kwargs):
    data = cpt.read_data(cpt_gpkg, **kwargs)
    assert set(data["bro_id"]) == {"CPT1"}


@pytest.mark.unittest
def test_read_data_empty_result(cpt_gpkg):
    data = cpt.read_data(cpt_gpkg, sql_filter="gcs.bro_id = 'other'")
    assert data.empty


@pytest.mark.unittest
def test_read_zero_load_measurements(cpt_gpkg):
    result = cpt.read_zero_load_measurements(cpt_gpkg, read_geometry=False)

    assert_array_equal(result["bro_id"], ["CPT1"])
    assert result.loc[0, "cone_resistance_before"] == 0.1
    assert result.loc[0, "inclination_ew_before"] == 1
    assert result.loc[0, "pore_pressure_u2_after"] == 0.3
    assert "geometry" not in result.columns


@pytest.mark.unittest
def test_read_dissipation_test_result(cpt_gpkg):
    result = cpt.read_dissipation_test_result(cpt_gpkg)
    assert_array_equal(
        result.columns,
        [
            "bro_id",
            "penetration_length",
            "start_time",
            "elapsed_time",
            "cone_resistance",
            "pore_pressure_u2",
            "geometry",
        ],
    )
    assert_array_equal(result["bro_id"], ["CPT1", "CPT1"])
    assert_array_equal(result["elapsed_time"], [20.0, 10.0])
    assert_array_equal(result["penetration_length"], [2.0, 2.0])


@pytest.mark.unittest
def test_list_available_parameters(cpt_gpkg):
    parameters = cpt.list_available_parameters(cpt_gpkg)
    assert "cone_resistance" in parameters
    assert "pore_pressure_u2" in parameters
    assert not {"parameters_pk", "cone_penetrometer_survey_fk", "depth"} & set(
        parameters
    )


@pytest.mark.unittest
def test_read_cpt_geopackage(cpt_gpkg):
    collection = cpt.read_cpt_geopackage(cpt_gpkg)

    assert isinstance(collection, Collection)
    # CPT2 has no surface and is dropped
    assert_array_equal(collection.header["bro_id"], ["CPT1"])
    assert set(collection.data["bro_id"]) == {"CPT1"}


@pytest.mark.unittest
@pytest.mark.parametrize("bro_ids", ["CPT1", ["CPT1"], ["CPT1", "CPT2"]])
def test_read_cpt_geopackage_bro_ids(cpt_gpkg, bro_ids):
    collection = cpt.read_cpt_geopackage(cpt_gpkg, bro_ids=bro_ids)
    assert_array_equal(collection.header["bro_id"], ["CPT1"])


@pytest.mark.unittest
@pytest.mark.parametrize(
    "with_parameters, match",
    [
        ("friction_ratio", "all"),
        (["cone_resistance", "friction_ratio"], "all"),
        (["pore_pressure_u2", "friction_ratio"], "any"),
    ],
)
def test_read_cpt_geopackage_with_parameters(cpt_gpkg, with_parameters, match):
    collection = cpt.read_cpt_geopackage(
        cpt_gpkg, with_parameters=with_parameters, parameter_match=match
    )
    assert_array_equal(collection.header["bro_id"], ["CPT1"])
    assert set(collection.data["bro_id"]) == {"CPT1"}


@pytest.mark.unittest
def test_read_cpt_geopackage_with_parameters_and_bro_ids(cpt_gpkg):
    with pytest.raises(ValueError, match="No CPTs found"):
        cpt.read_cpt_geopackage(
            cpt_gpkg, bro_ids="CPT1", with_parameters="pore_pressure_u2"
        )


@pytest.mark.unittest
def test_read_cpt_geopackage_with_parameters_no_match(cpt_gpkg):
    with pytest.raises(ValueError, match="No CPTs found"):
        cpt.read_cpt_geopackage(
            cpt_gpkg, with_parameters=["pore_pressure_u2", "friction_ratio"]
        )


@pytest.mark.unittest
@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"with_parameters": "bogus"}, "Invalid parameter"),
        ({"with_parameters": []}, "at least one"),
        ({"with_parameters": "friction_ratio", "parameter_match": "x"}, "all' or 'any"),
    ],
)
def test_read_cpt_geopackage_with_parameters_invalid(cpt_gpkg, kwargs, match):
    with pytest.raises(ValueError, match=match):
        cpt.read_cpt_geopackage(cpt_gpkg, **kwargs)
