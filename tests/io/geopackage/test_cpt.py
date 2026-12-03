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
from geost.io.pdok_geopackage import cpt

SCHEMA_FILE = Path(__file__).parents[2] / "data" / "pdok_cpt_schema.sql"

# Only the data tables are taken from the real schema. GDAL creates the geopackage
# metadata, rtree and sqlite_sequence tables, and geotechnical_cpt_survey is written
# with geopandas so it becomes a real geometry layer.
TABLE_DDL = re.compile(r'CREATE TABLE "(?P<name>\w+)" \(.*?\n\);', re.DOTALL)
SKIPPED_TABLES = {"geotechnical_cpt_survey"}

PARAMETER_COLUMNS = [
    "penetration_length",
    "depth",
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
]

RESULT_COLUMNS = [
    "cone_penetration_test_fk",
    "penetration_length",
    "depth",
    "elapsed_time",
    "cone_resistance",
    "corrected_cone_resistance",
    "inclination_ew",
    "inclination_ns",
    "inclination_x",
    "inclination_y",
    "inclination_resultant",
    "local_friction",
    "pore_pressure_u2",
    "friction_ratio",
]


def load_table_ddl(schema_file: Path) -> str:
    statements = [
        m.group(0)
        for m in TABLE_DDL.finditer(schema_file.read_text(encoding="utf-8"))
        if m.group("name") not in SKIPPED_TABLES
    ]
    return "\n".join(statements)


def parameters_table(measured: list[list[str]]) -> dict[str, list[str]]:
    """The "parameters" table with "ja" for the measured parameters and "nee" otherwise."""
    table = {"cone_penetrometer_survey_fk": list(range(1, len(measured) + 1))}
    for column in PARAMETER_COLUMNS:
        table[column] = ["ja" if column in m else "nee" for m in measured]
    return table


nan = None

# Downsampled results of four real CPTs. Primary keys are autoincremented so foreign
# keys refer to row order.
# - CPT1: modern electrical CPT with dissipation tests, zero load measurements,
#   inclination (ew/ns/resultant) and pore pressure. The first row is an empty start row.
# - CPT2: old CPT (1997, NEN5140) with only penetration length, cone resistance and local
#   friction. The rows are not stored in depth order.
# - CPT3: discontinuous CPT with corrected cone resistance, inclination (x/y/resultant),
#   pore pressure and a dissipation test. No zero load measurements.
# - CPT4: has no vertical position, so its surface is missing. Zero load measurements but
#   no dissipation tests. The fourth row has no penetration length, so the depth is used.
RESULTS = pd.DataFrame(
    [
        # CPT1
        (1, 1.00, 1.000, nan, nan, nan, nan, nan, nan, nan, nan, nan, nan, nan),
        (1, 1.02, 1.019, 353, 1.034, nan, 0, 0, nan, nan, 0, 0.045, 0.000, 4.4),
        (1, 1.04, 1.039, 353, 1.554, nan, 0, 0, nan, nan, 0, 0.051, 0.000, 3.2),
        (1, 1.06, 1.059, 354, 1.532, nan, 0, 0, nan, nan, 1, 0.056, 0.015, 3.6),
        (1, 6.74, 6.739, 3101, 3.399, nan, 0, 0, nan, nan, 1, 0.021, 0.070, 0.6),
        (1, 12.48, 12.477, 3424, 12.973, nan, 1, 0, nan, nan, 2, nan, nan, nan),
        # CPT2
        (2, 12.50, nan, nan, 0.00, nan, nan, nan, nan, nan, nan, 0.041, nan, nan),
        (2, 12.55, nan, nan, 5.33, nan, nan, nan, nan, nan, nan, 0.055, nan, nan),
        (2, 12.60, nan, nan, 4.88, nan, nan, nan, nan, nan, nan, 0.071, nan, nan),
        (2, 12.65, nan, nan, 6.35, nan, nan, nan, nan, nan, nan, 0.093, nan, nan),
        (2, 24.15, nan, nan, 46.63, nan, nan, nan, nan, nan, nan, 0.654, nan, nan),
        (2, 18.35, nan, nan, 1.37, nan, nan, nan, nan, nan, nan, 0.023, nan, nan),
        # CPT3
        (3, 0.00, 0.000, nan, 0.010, nan, nan, nan, 0, 0, 1, 0.008, 0.000, 7.1),
        (3, 0.01, 0.010, nan, 0.127, 0.127, nan, nan, 0, 0, 0, 0.008, 0.000, 6.4),
        (3, 0.03, 0.030, nan, 0.159, 0.160, nan, nan, 0, 0, 0, 0.008, 0.002, 5.8),
        (3, 0.05, 0.050, nan, 0.167, 0.167, nan, nan, 0, 0, 0, 0.008, 0.000, 5.3),
        (3, 12.53, 12.529, nan, 0.829, 0.852, nan, nan, -1, 1, 1, 0.010, 0.112, 1.2),
        (3, 25.05, 25.037, nan, 10.974, 11.014, nan, nan, -3, 2, 4, nan, 0.202, nan),
        # CPT4
        (4, 0.02, 0.020, 4, 0.000, nan, 0, 0, nan, nan, 0, 0.000, 0.000, 0.4),
        (4, 0.04, 0.039, 28, 0.070, nan, 0, 0, nan, nan, 0, 0.000, 0.000, 0.4),
        (4, 0.06, 0.059, 30, 0.165, nan, 0, 0, nan, nan, 0, 0.001, 0.000, 0.5),
        (4, nan, 2.259, 192, 2.115, nan, 0, 0, nan, nan, 0, 0.017, 0.001, 0.8),
        (4, 4.50, 4.498, 353, 0.487, nan, 2, -1, nan, nan, 3, nan, nan, nan),
    ],
    columns=RESULT_COLUMNS,
)

# Columns per table
DATA = {
    "delivered_location": {
        "geotechnical_cpt_survey_fk": [1, 2, 3, 4],
        "horizontal_positioning_method": [
            "RTKGPS5tot10cm",
            "onbekend",
            "RTKGPS0tot2cm",
            "RTKGPS5tot10cm",
        ],
    },
    "delivered_vertical_position": {
        "geotechnical_cpt_survey_fk": [1, 2, 3],
        "offset": [0.4, -0.38, -0.36],
        "vertical_datum": ["NAP", "NAP", "NAP"],
        "vertical_positioning_method": ["RTKGPS4tot10cm", "onbekend", "RTKGPS0tot4cm"],
    },
    "cone_penetrometer_survey": {
        "geotechnical_cpt_survey_fk": [1, 2, 3, 4],
        "cpt_method": [
            "elektrischContinu",
            "onbekend",
            "elektrischDiscontinu",
            "elektrischContinu",
        ],
        "quality_class": ["klasse1", "onbekend", "klasse2", "klasse2"],
        "stop_criterion": ["einddiepte", "onbekend", "einddiepte", "einddiepte"],
        "dissipation_test_performed": ["ja", "nee", "ja", "nee"],
    },
    "trajectory": {
        "cone_penetrometer_survey_fk": [1, 2, 3, 4],
        "final_depth": [12.477, 24.15, 25.04, 4.498],
        "predrilled_depth": [1.0, None, 0.0, 0.0],
    },
    "cone_penetration_test": {
        "cone_penetrometer_survey_fk": [1, 2, 3, 4],
        "start_time": [
            "2025-07-15T11:33:55+02:00",
            "1997-03-24",
            "2024-10-10T10:56:06+02:00",
            "2024-03-22T09:12:50+01:00",
        ],
    },
    "cone_penetration_test_result": RESULTS,
    "parameters": parameters_table(
        [
            [
                "penetration_length",
                "depth",
                "elapsed_time",
                "cone_resistance",
                "inclination_ew",
                "inclination_ns",
                "inclination_resultant",
                "local_friction",
                "pore_pressure_u2",
                "friction_ratio",
            ],
            ["penetration_length", "cone_resistance", "local_friction"],
            [
                "penetration_length",
                "depth",
                "cone_resistance",
                "corrected_cone_resistance",
                "inclination_x",
                "inclination_y",
                "inclination_resultant",
                "local_friction",
                "pore_pressure_u2",
                "friction_ratio",
            ],
            [
                "penetration_length",
                "depth",
                "elapsed_time",
                "cone_resistance",
                "inclination_ew",
                "inclination_ns",
                "inclination_resultant",
                "local_friction",
                "pore_pressure_u2",
                "friction_ratio",
            ],
        ]
    ),
    "cone_penetrometer": {"cone_penetrometer_survey_fk": [1, 2, 3, 4]},
    "zero_load_measurement": {
        "cone_penetrometer_fk": [1, 4],
        "cone_resistance_before": [0.577, 1.123],
        "cone_resistance_after": [0.569, 1.106],
        "inclination_ewbefore": [0, 0],
        "inclination_ewafter": [0, 0],
        "inclination_nsbefore": [0, 0],
        "inclination_nsafter": [2, 0],
        "inclination_resultant_before": [0, 0],
        "inclination_resultant_after": [0, 0],
        "local_friction_before": [-0.009, 0.007],
        "local_friction_after": [-0.010, 0.007],
        "pore_pressure_u2before": [-0.006, -0.030],
        "pore_pressure_u2after": [0.001, -0.018],
    },
    # The test at the largest penetration length is stored first
    "dissipation_test": {
        "cone_penetrometer_survey_fk": [1, 1, 3],
        "penetration_length": [12.48, 1.4, 25.05],
        "start_time": [
            "2025-07-15T11:48:30+02:00",
            "2025-07-15T11:33:55+02:00",
            "2024-10-10T11:14:14+02:00",
        ],
    },
    "dissipation_test_result": {
        "dissipation_test_fk": [1, 1, 1, 2, 2, 2, 3, 3, 3],
        "elapsed_time": [0.0, 1.0, 2.0, 1.0, 2.0, 3.0, 0.0, 1.0, 2.0],
        "cone_resistance": [
            12.973,
            12.100,
            11.850,
            0.626,
            0.584,
            0.560,
            9.46,
            9.30,
            9.21,
        ],
        "pore_pressure_u2": [
            0.350,
            0.340,
            0.330,
            0.276,
            0.258,
            0.245,
            0.202,
            0.202,
            0.202,
        ],
    },
}

# Bounding boxes in the geopackage CRS (EPSG:4258) and in RD (EPSG:28992)
BBOX_CPT3 = (4.4, 51.8, 4.6, 52.0)
BBOX_CPT3_RD = (90_000, 435_000, 100_000, 445_000)
BBOX_CPT1_CPT4 = (5.0, 52.3, 5.2, 52.8)


@pytest.fixture(scope="module")
def cpt_gpkg(tmp_path_factory):
    path = tmp_path_factory.mktemp("cpt") / "cpt.gpkg"
    surveys = gpd.GeoDataFrame(
        {
            "geotechnical_cpt_survey_pk": [1, 2, 3, 4],
            "bro_id": ["CPT1", "CPT2", "CPT3", "CPT4"],
            "quality_regime": ["IMBRO", "IMBRO/A", "IMBRO", "IMBRO"],
            "cpt_standard": ["ISO22476D1", "NEN5140", "ISO22476D1", "ISO22476D1"],
            "applied_transformation": [
                "RDNAPTRANS2018",
                "RDNAPTRANS2008",
                "RDNAPTRANS2018",
                "RDNAPTRANS2018",
            ],
        },
        geometry=[
            Point(5.1439, 52.7421),
            Point(4.9227, 52.3779),
            Point(4.5090, 51.9458),
            Point(5.0112, 52.3540),
        ],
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

    assert isinstance(header, gpd.GeoDataFrame)
    assert header.crs == "EPSG:4258"
    assert_array_equal(
        header.columns,
        [
            "bro_id",
            "surface",
            "vertical_datum",
            "final_depth",
            "predrilled_depth",
            "quality_regime",
            "cpt_standard",
            "applied_transformation",
            "cpt_method",
            "quality_class",
            "stop_criterion",
            "dissipation_test_performed",
            "horizontal_positioning_method",
            "vertical_positioning_method",
            "geometry",
            "x",
            "y",
            "end",
        ],
    )
    assert_array_equal(header["bro_id"], ["CPT1", "CPT2", "CPT3", "CPT4"])
    assert_array_equal(header["x"], [5.1439, 4.9227, 4.5090, 5.0112])
    assert_array_equal(header["y"], [52.7421, 52.3779, 51.9458, 52.3540])
    assert_array_equal(header["surface"], [0.4, -0.38, -0.36, np.nan])
    assert_array_equal(header["vertical_datum"][:3], ["NAP", "NAP", "NAP"])
    assert_array_equal(header["vertical_datum"].isna(), [False, False, False, True])
    assert_array_equal(header["final_depth"], [12.477, 24.15, 25.04, 4.498])
    assert_array_equal(header["predrilled_depth"], [1.0, np.nan, 0.0, 0.0])
    assert_array_almost_equal(header["end"], [-12.077, -24.53, -25.40, np.nan])
    assert_array_equal(
        header["cpt_method"],
        ["elektrischContinu", "onbekend", "elektrischDiscontinu", "elektrischContinu"],
    )
    assert_array_equal(header["dissipation_test_performed"], ["ja", "nee", "ja", "nee"])
    assert_array_equal(
        header["vertical_positioning_method"][:3],
        ["RTKGPS4tot10cm", "onbekend", "RTKGPS0tot4cm"],
    )
    assert pd.isna(header.loc[3, "vertical_positioning_method"])


@pytest.mark.unittest
def test_read_header_drop_all_missing(cpt_gpkg):
    # CPT2 has no predrilled depth
    sql_filter = "gcs.bro_id = 'CPT2'"
    header = cpt.read_header(cpt_gpkg, sql_filter=sql_filter, drop_all_missing=False)
    assert_array_equal(
        header.columns,
        [
            "bro_id",
            "surface",
            "vertical_datum",
            "final_depth",
            "predrilled_depth",
            "quality_regime",
            "cpt_standard",
            "applied_transformation",
            "cpt_method",
            "quality_class",
            "stop_criterion",
            "dissipation_test_performed",
            "horizontal_positioning_method",
            "vertical_positioning_method",
            "geometry",
            "x",
            "y",
            "end",
        ],
    )

    header = cpt.read_header(cpt_gpkg, sql_filter=sql_filter, drop_all_missing=True)
    assert "predrilled_depth" not in header.columns


@pytest.mark.unittest
def test_read_header_without_geometry(cpt_gpkg):
    header = cpt.read_header(cpt_gpkg, read_geometry=False)
    assert not isinstance(header, gpd.GeoDataFrame)
    assert "geometry" not in header.columns
    assert_array_equal(header["x"], [5.1439, 4.9227, 4.5090, 5.0112])


@pytest.mark.unittest
@pytest.mark.parametrize(
    "kwargs, expected",
    [
        ({"sql_filter": "gcs.bro_id = 'CPT2'"}, ["CPT2"]),
        ({"sql_filter": "WHERE gcs.bro_id = 'CPT2'"}, ["CPT2"]),
        ({"sql_filter": "gcs.cpt_standard = 'ISO22476D1'"}, ["CPT1", "CPT3", "CPT4"]),
        ({"bbox": BBOX_CPT3}, ["CPT3"]),
        ({"bbox": BBOX_CPT3_RD, "bbox_crs": 28992}, ["CPT3"]),
        ({"bbox": BBOX_CPT1_CPT4}, ["CPT1", "CPT4"]),
    ],
)
def test_read_header_filters(cpt_gpkg, kwargs, expected):
    header = cpt.read_header(cpt_gpkg, **kwargs)
    assert_array_equal(header["bro_id"], expected)


@pytest.mark.unittest
def test_read_header_bbox_combined_with_sql_filter(cpt_gpkg):
    header = cpt.read_header(
        cpt_gpkg, bbox=BBOX_CPT1_CPT4, sql_filter="gcs.bro_id = 'CPT4'"
    )
    assert_array_equal(header["bro_id"], ["CPT4"])

    header = cpt.read_header(cpt_gpkg, bbox=BBOX_CPT3, sql_filter="gcs.bro_id = 'CPT1'")
    assert header.empty


@pytest.mark.unittest
def test_read_header_empty_result(cpt_gpkg):
    header = cpt.read_header(cpt_gpkg, sql_filter="gcs.bro_id = 'other'")
    assert header.empty


@pytest.mark.unittest
def test_read_bbox_without_cpts_returns_empty(cpt_gpkg):
    bbox = (0.0, 0.0, 1.0, 1.0)
    assert cpt.read_header(cpt_gpkg, bbox=bbox).empty
    assert cpt.read_data(cpt_gpkg, bbox=bbox).empty
    assert cpt.read_zero_load_measurements(cpt_gpkg, bbox=bbox).empty
    assert cpt.read_dissipation_test_result(cpt_gpkg, bbox=bbox).empty
    with pytest.raises(ValueError, match="No CPTs found"):
        cpt.read_cpt_geopackage(cpt_gpkg, bbox=bbox)


@pytest.mark.unittest
def test_read_data(cpt_gpkg):
    data = cpt.read_data(cpt_gpkg)

    assert isinstance(data, gpd.GeoDataFrame)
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
            "inclination_ew",
            "inclination_ns",
            "inclination_x",
            "inclination_y",
            "inclination_resultant",
            "local_friction",
            "pore_pressure_u2",
            "friction_ratio",
            "geometry",
        ],
    )
    assert_array_equal(
        data["bro_id"], ["CPT1"] * 6 + ["CPT2"] * 6 + ["CPT3"] * 6 + ["CPT4"] * 5
    )
    assert_array_equal(
        data["surface"], [0.4] * 6 + [-0.38] * 6 + [-0.36] * 6 + [np.nan] * 5
    )
    assert_array_equal(
        data["start_time"],
        ["2025-07-15T11:33:55+02:00"] * 6
        + ["1997-03-24"] * 6
        + ["2024-10-10T10:56:06+02:00"] * 6
        + ["2024-03-22T09:12:50+01:00"] * 5,
    )


@pytest.mark.unittest
def test_read_data_sorted_by_depth_with_penetration_length_or_depth(cpt_gpkg):
    data = cpt.read_data(cpt_gpkg)
    assert_array_equal(
        data["depth"],
        [1.0, 1.02, 1.04, 1.06, 6.74, 12.48]
        + [12.5, 12.55, 12.6, 12.65, 18.35, 24.15]
        + [0.0, 0.01, 0.03, 0.05, 12.53, 25.05]
        # The fourth row of CPT4 has no penetration length so its depth is used
        + [0.02, 0.04, 0.06, 2.259, 4.5],
    )
    assert_array_equal(
        data["cone_resistance"],
        [np.nan, 1.034, 1.554, 1.532, 3.399, 12.973]
        + [0.0, 5.33, 4.88, 6.35, 1.37, 46.63]
        + [0.010, 0.127, 0.159, 0.167, 0.829, 10.974]
        + [0.0, 0.070, 0.165, 2.115, 0.487],
    )
    assert_array_equal(
        data["local_friction"],
        [np.nan, 0.045, 0.051, 0.056, 0.021, np.nan]
        + [0.041, 0.055, 0.071, 0.093, 0.023, 0.654]
        + [0.008, 0.008, 0.008, 0.008, 0.010, np.nan]
        + [0.0, 0.0, 0.001, 0.017, np.nan],
    )


@pytest.mark.unittest
def test_read_data_pore_pressure_and_friction_ratio(cpt_gpkg):
    data = cpt.read_data(cpt_gpkg)
    assert_array_equal(
        data["pore_pressure_u2"],
        [np.nan, 0.0, 0.0, 0.015, 0.070, np.nan]
        + [np.nan] * 6
        + [0.0, 0.0, 0.002, 0.0, 0.112, 0.202]
        + [0.0, 0.0, 0.0, 0.001, np.nan],
    )
    assert_array_equal(
        data["friction_ratio"],
        [np.nan, 4.4, 3.2, 3.6, 0.6, np.nan]
        + [np.nan] * 6
        + [7.1, 6.4, 5.8, 5.3, 1.2, np.nan]
        + [0.4, 0.4, 0.5, 0.8, np.nan],
    )


@pytest.mark.unittest
def test_read_data_inclination_and_elapsed_time(cpt_gpkg):
    data = cpt.read_data(cpt_gpkg)
    cpt1 = data[data["bro_id"] == "CPT1"]
    cpt3 = data[data["bro_id"] == "CPT3"]
    cpt4 = data[data["bro_id"] == "CPT4"]

    assert_array_equal(cpt1["elapsed_time"], [np.nan, 353, 353, 354, 3101, 3424])
    assert_array_equal(cpt1["inclination_ew"], [np.nan, 0, 0, 0, 0, 1])
    assert_array_equal(cpt1["inclination_ns"], [np.nan, 0, 0, 0, 0, 0])
    assert_array_equal(cpt1["inclination_resultant"], [np.nan, 0, 0, 1, 1, 2])
    assert_array_equal(cpt3["inclination_x"], [0, 0, 0, 0, -1, -3])
    assert_array_equal(cpt3["inclination_y"], [0, 0, 0, 0, 1, 2])
    assert_array_equal(cpt3["inclination_resultant"], [1, 0, 0, 0, 1, 4])
    assert_array_equal(
        cpt3["corrected_cone_resistance"], [np.nan, 0.127, 0.160, 0.167, 0.852, 11.014]
    )
    assert_array_equal(cpt4["elapsed_time"], [4, 28, 30, 192, 353])
    assert_array_equal(cpt4["inclination_ew"], [0, 0, 0, 0, 2])
    assert_array_equal(cpt4["inclination_ns"], [0, 0, 0, 0, -1])


@pytest.mark.unittest
def test_read_data_not_drop_all_missing(cpt_gpkg):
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
    assert data["net_cone_resistance"].isna().all()


@pytest.mark.unittest
def test_read_data_without_geometry(cpt_gpkg):
    data = cpt.read_data(cpt_gpkg, read_geometry=False)
    assert not isinstance(data, gpd.GeoDataFrame)
    assert "geometry" not in data.columns


@pytest.mark.unittest
@pytest.mark.parametrize(
    "kwargs, expected",
    [
        ({"bbox": BBOX_CPT3}, ["CPT3"] * 6),
        ({"bbox": BBOX_CPT3_RD, "bbox_crs": 28992}, ["CPT3"] * 6),
        ({"bbox": BBOX_CPT1_CPT4}, ["CPT1"] * 6 + ["CPT4"] * 5),
        ({"sql_filter": "gcs.bro_id = 'CPT2'"}, ["CPT2"] * 6),
    ],
)
def test_read_data_filters(cpt_gpkg, kwargs, expected):
    data = cpt.read_data(cpt_gpkg, **kwargs)
    assert_array_equal(data["bro_id"], expected)


@pytest.mark.unittest
def test_read_data_empty_result(cpt_gpkg):
    data = cpt.read_data(cpt_gpkg, sql_filter="gcs.bro_id = 'other'")
    assert data.empty


@pytest.mark.unittest
def test_read_zero_load_measurements(cpt_gpkg):
    result = cpt.read_zero_load_measurements(cpt_gpkg, read_geometry=False)

    assert_array_equal(
        result.columns,
        [
            "bro_id",
            "cone_resistance_before",
            "cone_resistance_after",
            "inclination_ew_before",
            "inclination_ew_after",
            "inclination_ns_before",
            "inclination_ns_after",
            "inclination_resultant_before",
            "inclination_resultant_after",
            "local_friction_before",
            "local_friction_after",
            "pore_pressure_u2_before",
            "pore_pressure_u2_after",
        ],
    )
    # Only CPT1 and CPT4 have zero load measurements
    assert_array_equal(result["bro_id"], ["CPT1", "CPT4"])
    assert_array_equal(result["cone_resistance_before"], [0.577, 1.123])
    assert_array_equal(result["cone_resistance_after"], [0.569, 1.106])
    assert_array_equal(result["inclination_ns_after"], [2, 0])
    assert_array_equal(result["local_friction_before"], [-0.009, 0.007])
    assert_array_equal(result["pore_pressure_u2_before"], [-0.006, -0.030])
    assert_array_equal(result["pore_pressure_u2_after"], [0.001, -0.018])


@pytest.mark.unittest
def test_read_zero_load_measurements_with_geometry(cpt_gpkg):
    result = cpt.read_zero_load_measurements(cpt_gpkg)
    assert isinstance(result, gpd.GeoDataFrame)
    assert_array_equal(result.geometry.x, [5.1439, 5.0112])
    assert_array_equal(result.geometry.y, [52.7421, 52.3540])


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
    # Sorted by bro_id and penetration length, CPT1 has two tests
    assert_array_equal(result["bro_id"], ["CPT1"] * 6 + ["CPT3"] * 3)
    assert_array_equal(
        result["penetration_length"], [1.4] * 3 + [12.48] * 3 + [25.05] * 3
    )
    assert_array_equal(
        result["start_time"],
        ["2025-07-15T11:33:55+02:00"] * 3
        + ["2025-07-15T11:48:30+02:00"] * 3
        + ["2024-10-10T11:14:14+02:00"] * 3,
    )
    assert_array_equal(result["elapsed_time"], [1, 2, 3, 0, 1, 2, 0, 1, 2])
    assert_array_equal(
        result["cone_resistance"],
        [0.626, 0.584, 0.560, 12.973, 12.100, 11.850, 9.46, 9.30, 9.21],
    )
    assert_array_equal(
        result["pore_pressure_u2"],
        [0.276, 0.258, 0.245, 0.350, 0.340, 0.330, 0.202, 0.202, 0.202],
    )


@pytest.mark.unittest
def test_read_dissipation_test_result_filter(cpt_gpkg):
    result = cpt.read_dissipation_test_result(
        cpt_gpkg, bbox=BBOX_CPT3, read_geometry=False
    )
    assert_array_equal(result["bro_id"], ["CPT3"] * 3)
    assert "geometry" not in result.columns


@pytest.mark.unittest
def test_list_available_parameters(cpt_gpkg):
    parameters = cpt.list_available_parameters(cpt_gpkg)
    assert parameters == [
        p for p in PARAMETER_COLUMNS if p not in ("penetration_length", "depth")
    ]


@pytest.mark.unittest
def test_read_cpt_geopackage(cpt_gpkg):
    collection = cpt.read_cpt_geopackage(cpt_gpkg)

    assert isinstance(collection, Collection)
    # CPT4 has no surface and is dropped
    assert_array_equal(collection.header["bro_id"], ["CPT1", "CPT2", "CPT3"])
    assert_array_equal(collection.header["surface"], [0.4, -0.38, -0.36])
    assert_array_equal(
        collection.data["bro_id"], ["CPT1"] * 6 + ["CPT2"] * 6 + ["CPT3"] * 6
    )
    assert_array_equal(
        collection.data["depth"],
        [1.0, 1.02, 1.04, 1.06, 6.74, 12.48]
        + [12.5, 12.55, 12.6, 12.65, 18.35, 24.15]
        + [0.0, 0.01, 0.03, 0.05, 12.53, 25.05],
    )
    assert "geometry" not in collection.data.columns


@pytest.mark.unittest
@pytest.mark.parametrize(
    "bro_ids, expected",
    [
        ("CPT1", ["CPT1"]),
        (["CPT3"], ["CPT3"]),
        (["CPT1", "CPT2"], ["CPT1", "CPT2"]),
        # CPT4 is dropped because it has no surface
        (["CPT3", "CPT4", "other"], ["CPT3"]),
    ],
)
def test_read_cpt_geopackage_bro_ids(cpt_gpkg, bro_ids, expected):
    collection = cpt.read_cpt_geopackage(cpt_gpkg, bro_ids=bro_ids)
    assert_array_equal(collection.header["bro_id"], expected)
    assert_array_equal(np.unique(collection.data["bro_id"]), expected)


@pytest.mark.unittest
def test_read_cpt_geopackage_bro_ids_not_found(cpt_gpkg):
    with pytest.raises(ValueError, match="No CPTs found"):
        cpt.read_cpt_geopackage(cpt_gpkg, bro_ids="other")


@pytest.mark.unittest
@pytest.mark.parametrize(
    "kwargs, expected",
    [
        ({"bbox": BBOX_CPT3}, ["CPT3"]),
        ({"bbox": BBOX_CPT3_RD, "bbox_crs": 28992}, ["CPT3"]),
        ({"bbox": BBOX_CPT1_CPT4}, ["CPT1"]),
        ({"bbox": BBOX_CPT1_CPT4, "bro_ids": ["CPT1", "CPT3"]}, ["CPT1"]),
    ],
)
def test_read_cpt_geopackage_bbox(cpt_gpkg, kwargs, expected):
    collection = cpt.read_cpt_geopackage(cpt_gpkg, **kwargs)
    assert_array_equal(collection.header["bro_id"], expected)
    assert_array_equal(np.unique(collection.data["bro_id"]), expected)


@pytest.mark.unittest
@pytest.mark.parametrize(
    "with_parameters, match, expected",
    [
        ("pore_pressure_u2", "all", ["CPT1", "CPT3"]),
        ("inclination_x", "all", ["CPT3"]),
        (["inclination_ew", "pore_pressure_u2"], "all", ["CPT1"]),
        (["inclination_x", "elapsed_time"], "any", ["CPT1", "CPT3"]),
        (["cone_resistance"], "all", ["CPT1", "CPT2", "CPT3"]),
    ],
)
def test_read_cpt_geopackage_with_parameters(
    cpt_gpkg, with_parameters, match, expected
):
    collection = cpt.read_cpt_geopackage(
        cpt_gpkg, with_parameters=with_parameters, parameter_match=match
    )
    assert_array_equal(collection.header["bro_id"], expected)
    assert_array_equal(np.unique(collection.data["bro_id"]), expected)


@pytest.mark.unittest
def test_read_cpt_geopackage_with_parameters_and_bro_ids(cpt_gpkg):
    collection = cpt.read_cpt_geopackage(
        cpt_gpkg, bro_ids=["CPT1", "CPT2"], with_parameters="friction_ratio"
    )
    assert_array_equal(collection.header["bro_id"], ["CPT1"])

    with pytest.raises(ValueError, match="No CPTs found"):
        cpt.read_cpt_geopackage(
            cpt_gpkg, bro_ids="CPT2", with_parameters="pore_pressure_u2"
        )


@pytest.mark.unittest
def test_read_cpt_geopackage_with_parameters_no_match(cpt_gpkg):
    with pytest.raises(ValueError, match="No CPTs found"):
        cpt.read_cpt_geopackage(
            cpt_gpkg, with_parameters=["inclination_x", "elapsed_time"]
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
