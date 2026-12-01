import sqlite3
from contextlib import closing

import pytest

from geost.io.pdok_geopackage import bhrg


@pytest.fixture
def bhrg_gpkg(tmp_path):
    path = tmp_path / "bhrg.gpkg"
    with closing(sqlite3.connect(path)) as con:
        con.executescript("""
            CREATE TABLE borehole_research (
                borehole_research_pk INTEGER PRIMNOARY KEY,
                bro_id TEXT
            );
            CREATE TABLE borehole_sample_description (
                borehole_sample_description_pk INTEGER PRIMARY KEY,
                borehole_research_fk INTEGER
            );
            CREATE TABLE descriptive_borehole_log (
                descriptive_borehole_log_pk INTEGER PRIMARY KEY,
                borehole_sample_description_fk INTEGER,
                mean_highest_groundwater_level REAL,
                mean_lowest_groundwater_level REAL
            );
            CREATE TABLE boring (
                boring_pk INTEGER PRIMARY KEY,
                borehole_research_fk INTEGER,
                groundwater_level REAL
            );
            CREATE TABLE not_described_interval (
                not_described_interval_pk INTEGER PRIMARY KEY,
                descriptive_borehole_log_fk INTEGER,
                begin_depth REAL,
                end_depth REAL,
                no_description_reason TEXT
            );
            CREATE TABLE layer (
                layer_pk INTEGER PRIMARY KEY,
                descriptive_borehole_log_fk INTEGER,
                upper_boundary REAL,
                upper_boundary_determination TEXT,
                lower_boundary REAL,
                lower_boundary_determination TEXT,
                anthropogenic TEXT,
                horizon_code TEXT,
                geological_origin TEXT
            );
            CREATE TABLE soil (
                soil_pk INTEGER PRIMARY KEY,
                layer_fk INTEGER,
                soil_name_nen5104 TEXT,
                geological_soil_name TEXT,
                geotechnical_soil_name TEXT,
                gravel_content_class TEXT,
                organic_matter_content_class TEXT,
                organic_matter_content_class_nen5104 TEXT,
                shell_matter_content_class TEXT,
                carbonate_content_class TEXT,
                colour TEXT
            );
            CREATE TABLE fraction_distribution (
                fraction_distribution_pk INTEGER PRIMARY KEY,
                soil_fk INTEGER,
                estimated_mass_proportion_organic_matter INTEGER
            );
            CREATE TABLE fine_fraction_distribution_non_gravelly_mineral_soil (
                fine_fraction_distribution_non_gravelly_mineral_soil_pk
                    INTEGER PRIMARY KEY,
                fraction_distribution_fk INTEGER,
                estimated_mass_proportion_sand INTEGER,
                estimated_mass_proportion_silt INTEGER,
                estimated_mass_proportion_lutum INTEGER
            );
            CREATE TABLE fine_fraction_distribution_gravelly_mineral_soil (
                fine_fraction_distribution_gravelly_mineral_soil_pk INTEGER PRIMARY KEY,
                fraction_distribution_fk INTEGER,
                estimated_mass_proportion_sand INTEGER,
                estimated_mass_proportion_silt INTEGER,
                estimated_mass_proportion_lutum INTEGER
            );
            CREATE TABLE fine_fraction_distribution_organic_soil (
                fine_fraction_distribution_organic_soil_pk INTEGER PRIMARY KEY,
                fraction_distribution_fk INTEGER,
                estimated_mass_proportion_sand INTEGER,
                estimated_mass_proportion_silt INTEGER,
                estimated_mass_proportion_lutum INTEGER
            );
            CREATE TABLE fine_fraction_distribution_shelly_soil_archive (
                fine_fraction_distribution_shelly_soil_archive_pk INTEGER PRIMARY KEY,
                fraction_distribution_fk INTEGER,
                estimated_mass_proportion_sand INTEGER,
                estimated_mass_proportion_silt INTEGER,
                estimated_mass_proportion_lutum INTEGER
            );
            CREATE TABLE borehole_sample_analysis (
                borehole_sample_analysis_pk INTEGER PRIMARY KEY,
                borehole_research_fk INTEGER
            );
            CREATE TABLE investigated_interval (
                investigated_interval_pk INTEGER PRIMARY KEY,
                borehole_sample_analysis_fk INTEGER,
                begin_depth REAL,
                end_depth REAL
            );
            CREATE TABLE particle_size_distribution_determination (
                particle_size_distribution_determination_pk INTEGER PRIMARY KEY,
                investigated_interval_fk INTEGER,
                determination_method TEXT
            );
            CREATE TABLE basic_particle_size_distribution (
                basic_particle_size_distribution_pk INTEGER PRIMARY KEY,
                particle_size_distribution_determination_fk INTEGER,
                fraction_smaller63um REAL,
                fraction63um_to2mm REAL,
                fraction_larger2mm REAL
            );
            CREATE TABLE standard_distribution_fraction63um_to2mm (
                standard_distribution_fraction63um_to2mm_pk INTEGER PRIMARY KEY,
                basic_particle_size_distribution_fk INTEGER,
                fraction63to75um REAL
            );
            CREATE TABLE limited_distribution_fraction63um_to2mm (
                limited_distribution_fraction63um_to2mm_pk INTEGER PRIMARY KEY,
                basic_particle_size_distribution_fk INTEGER,
                fraction63to300um REAL
            );

            INSERT INTO borehole_research VALUES (1, 'BHR1');
            INSERT INTO borehole_sample_description VALUES (1, 1);
            INSERT INTO descriptive_borehole_log VALUES (1, 1, 1.0, 2.0);
            INSERT INTO boring VALUES (1, 1, 0.5);
            INSERT INTO layer VALUES (1, 1, 0.0, NULL, 1.0, NULL, NULL, NULL, NULL);
            INSERT INTO soil (soil_pk, layer_fk, soil_name_nen5104)
                VALUES (1, 1, 'zwak zandige klei');
            INSERT INTO not_described_interval
                VALUES (1, 1, 1.0, 2.0, 'niet beschreven');
            INSERT INTO fraction_distribution VALUES (1, 1, 10);
            INSERT INTO fine_fraction_distribution_organic_soil
                VALUES (1, 1, 20, 30, 50);
            INSERT INTO borehole_sample_analysis VALUES (1, 1);
            INSERT INTO investigated_interval VALUES (1, 1, 0.0, 1.0);
            INSERT INTO particle_size_distribution_determination
                VALUES (1, 1, 'laser');
            INSERT INTO basic_particle_size_distribution
                VALUES (1, 1, 40.0, 59.0, 1.0);
            INSERT INTO standard_distribution_fraction63um_to2mm
                VALUES (1, 1, 5.0);
            INSERT INTO limited_distribution_fraction63um_to2mm
                VALUES (1, 1, 20.0);
            """)
        con.commit()
    return path


def test_read_layers_unions_undescribed(bhrg_gpkg):
    layers = bhrg.read_layers(bhrg_gpkg)
    assert layers["upper_boundary"].tolist() == [0.0, 1.0]
    assert layers["soil_name_nen5104"].tolist() == [
        "zwak zandige klei",
        "niet beschreven",
    ]


def test_read_layers_fine_fraction_percentages(bhrg_gpkg):
    layers = bhrg.read_layers(bhrg_gpkg)
    described = layers.iloc[0]
    fractions = described[["sand_percentage", "silt_percentage", "lutum_percentage"]]
    assert fractions.tolist() == [20, 30, 50]
    assert described["organic_matter_percentage"] == 10
    assert layers.iloc[1][["sand_percentage", "silt_percentage"]].isna().all()


def test_read_groundwater_levels(bhrg_gpkg):
    gw = bhrg.read_groundwater_levels(bhrg_gpkg)
    assert gw.loc[0, "groundwater_level"] == 0.5
    assert gw.loc[0, "mean_lowest_groundwater_level"] == 2.0


@pytest.mark.parametrize(
    "where, n_rows",
    [
        ("br.bro_id = 'BHR1'", 1),
        ("WHERE br.bro_id IN ('BHR1', 'BHR2')", 1),
        ("br.bro_id = 'other'", 0),
    ],
)
def test_where_filter(bhrg_gpkg, where, n_rows):
    assert len(bhrg.read_groundwater_levels(bhrg_gpkg, where=where)) == n_rows
    assert len(bhrg.read_layers(bhrg_gpkg, where=where)) == 2 * n_rows


@pytest.mark.parametrize(
    "kind, column", [("standard", "fraction63to75um"), ("limited", "fraction63to300um")]
)
def test_read_fraction_distributions(bhrg_gpkg, kind, column):
    fractions = bhrg.read_fraction_distributions(bhrg_gpkg, kind=kind)
    assert column in fractions.columns
    assert not any(c.endswith(("_pk", "_fk")) for c in fractions.columns)
    assert fractions.loc[0, "fraction_smaller63um"] == 40.0


def test_read_fraction_distributions_invalid_kind(bhrg_gpkg):
    with pytest.raises(ValueError, match="kind"):
        bhrg.read_fraction_distributions(bhrg_gpkg, kind="other")
