CREATE TABLE "animal_fossil" (
  "animal_fossil_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "soil_fk" INTEGER,
  "animal_fossil_type" TEXT(120),
  "percentage_class" TEXT(120),
  "archive_class" TEXT(120),
  CONSTRAINT "fk_animal_fossil_1" FOREIGN KEY ( soil_fk ) REFERENCES soil ( soil_pk )
);
CREATE TABLE "anomalous_layer" (
  "anomalous_layer_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "soil_fk" INTEGER,
  "soil_type" TEXT(120),
  "rock_type" TEXT(120),
  "layer_proportion" INTEGER,
  "layer_proportion_class" TEXT(120),
  "layer_proportion_class_archive" TEXT(120),
  "stratum_thickness_class" TEXT(120),
  "colour" TEXT(120),
  "geological_origin" TEXT(120),
  "cemented" TEXT(3),
  CONSTRAINT "fk_anomalous_layer_1" FOREIGN KEY ( soil_fk ) REFERENCES soil ( soil_pk )
);
CREATE TABLE "anomalous_material" (
  "anomalous_material_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "investigated_material_fk" INTEGER,
  "material_shape" TEXT(120),
  "soil_type" TEXT(120),
  "rock_type" TEXT(120),
  "percentage_class" TEXT(120),
  CONSTRAINT "fk_anomalous_material_1" FOREIGN KEY ( investigated_material_fk ) REFERENCES investigated_material ( investigated_material_pk )
);
CREATE TABLE "archeological_constituent" (
  "archeological_constituent_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "layer_fk" INTEGER,
  "constituent_type" TEXT(120),
  "percentage_class" TEXT(120),
  "archive_class" TEXT(120),
  CONSTRAINT "fk_archeological_constituent_1" FOREIGN KEY ( layer_fk ) REFERENCES layer ( layer_pk )
);
CREATE TABLE "basic_particle_size_distribution" (
  "basic_particle_size_distribution_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "particle_size_distribution_determination_fk" INTEGER,
  "fraction_smaller63um" DOUBLE,
  "fraction63um_to2mm" DOUBLE,
  "fraction_larger2mm" DOUBLE,
  CONSTRAINT "fk_basic_particle_size_distribution_1" FOREIGN KEY ( particle_size_distribution_determination_fk ) REFERENCES particle_size_distribution_determination ( particle_size_distribution_determination_pk )
);
CREATE TABLE "bored_interval" (
  "bored_interval_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "boring_fk" INTEGER,
  "begin_depth" DOUBLE,
  "end_depth" DOUBLE,
  "boring_technique" TEXT(120),
  "bored_diameter" INTEGER,
  CONSTRAINT "fk_bored_interval_1" FOREIGN KEY ( boring_fk ) REFERENCES boring ( boring_pk )
);
CREATE TABLE "borehole_research" (
  "borehole_research_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "bro_id" TEXT(16),
  "quality_regime" TEXT(20),
  "delivery_accountable_party" TEXT(8),
  "delivery_context" TEXT(120),
  "survey_purpose" TEXT(120),
  "discipline" TEXT(120),
  "research_report_date" TEXT(10),
  "survey_procedure" TEXT(120),
  "site_characteristic_determined" TEXT(3),
  "nitg_code" TEXT(8),
  "uu_code" TEXT(11),
  "applied_transformation" TEXT(120),
  "standardized_location" POINT
);
CREATE TABLE "borehole_sample_analysis" (
  "borehole_sample_analysis_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "borehole_research_fk" INTEGER,
  "analysis_report_date" TEXT(10),
  "analysis_procedure" TEXT(120),
  CONSTRAINT "fk_borehole_sample_analysis_1" FOREIGN KEY ( borehole_research_fk ) REFERENCES borehole_research ( borehole_research_pk )
);
CREATE TABLE "borehole_sample_description" (
  "borehole_sample_description_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "borehole_research_fk" INTEGER,
  "description_report_date" TEXT(10),
  "description_procedure" TEXT(120),
  "utensil" TEXT(120),
  CONSTRAINT "fk_borehole_sample_description_1" FOREIGN KEY ( borehole_research_fk ) REFERENCES borehole_research ( borehole_research_pk )
);
CREATE TABLE "boring" (
  "boring_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "borehole_research_fk" INTEGER,
  "boring_start_date" TEXT(10),
  "boring_end_date" TEXT(10),
  "preparation" TEXT(120),
  "final_depth_preparation" DOUBLE,
  "trajectory_excavated" TEXT(3),
  "final_depth_excavation" DOUBLE,
  "rock_reached" TEXT(3),
  "final_depth_boring" DOUBLE,
  "stop_criterion" TEXT(120),
  "temporary_casing_used" TEXT(3),
  "final_depth_temporary_casing" DOUBLE,
  "flushing_additive_used" TEXT(8),
  "flushing_additive" TEXT(120),
  "groundwater_level" DOUBLE,
  "sampling_procedure" TEXT(120),
  "final_depth_sampling" DOUBLE,
  "subsurface_contaminated" TEXT(19),
  "borehole_completed" TEXT(8),
  "boring_procedure" TEXT(1000),
  CONSTRAINT "fk_boring_1" FOREIGN KEY ( borehole_research_fk ) REFERENCES borehole_research ( borehole_research_pk )
);
CREATE TABLE "bro_location" (
  "bro_location_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "delivered_location_fk" INTEGER,
  "crs" TEXT(6),
  CONSTRAINT "fk_bro_location_1" FOREIGN KEY ( delivered_location_fk ) REFERENCES delivered_location ( delivered_location_pk )
);
CREATE TABLE "bro_point" (
  "bro_point_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "bro_location_fk" INTEGER,
  "x_or_lon" TEXT(15),
  "y_or_lat" TEXT(15),
  CONSTRAINT "fk_bro_point_1" FOREIGN KEY ( bro_location_fk ) REFERENCES bro_location ( bro_location_pk )
);
CREATE TABLE "carbonate_content_determination" (
  "carbonate_content_determination_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "investigated_interval_fk" INTEGER,
  "determination_procedure" TEXT(120),
  "determination_method" TEXT(120),
  "drying_period" TEXT(120),
  "carbonate_content" DOUBLE,
  "performance_irregularity" TEXT(1000),
  "material_irregularity" TEXT(1000),
  CONSTRAINT "fk_carbonate_content_determination_1" FOREIGN KEY ( investigated_interval_fk ) REFERENCES investigated_interval ( investigated_interval_pk )
);
CREATE TABLE "chunk" (
  "chunk_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "soil_fk" INTEGER,
  "soil_type" TEXT(120),
  "size_class" TEXT(120),
  "percentage_class" TEXT(120),
  "archive_class" TEXT(120),
  "colour" TEXT(120),
  "geological_origin" TEXT(120),
  "cemented" TEXT(3),
  CONSTRAINT "fk_chunk_1" FOREIGN KEY ( soil_fk ) REFERENCES soil ( soil_pk )
);
CREATE TABLE "completed_interval" (
  "completed_interval_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "boring_fk" INTEGER,
  "begin_depth" DOUBLE,
  "end_depth" DOUBLE,
  "permanent_casing_present" TEXT(19),
  "diameter_permanent_casing" INTEGER,
  "material_permanent_casing" TEXT(120),
  "backfill_material" TEXT(120),
  "backfill_material_washed" TEXT(3),
  "backfill_material_certified" TEXT(3),
  CONSTRAINT "fk_completed_interval_1" FOREIGN KEY ( boring_fk ) REFERENCES boring ( boring_pk )
);
CREATE TABLE "contaminated_interval" (
  "contaminated_interval_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "boring_fk" INTEGER,
  "begin_depth" DOUBLE,
  "end_depth" DOUBLE,
  CONSTRAINT "fk_contaminated_interval_1" FOREIGN KEY ( boring_fk ) REFERENCES boring ( boring_pk )
);
CREATE TABLE "delivered_location" (
  "delivered_location_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "borehole_research_fk" INTEGER,
  "horizontal_positioning_date" TEXT(10),
  "horizontal_positioning_method" TEXT(120),
  CONSTRAINT "fk_delivered_location_1" FOREIGN KEY ( borehole_research_fk ) REFERENCES borehole_research ( borehole_research_pk )
);
CREATE TABLE "delivered_vertical_position" (
  "delivered_vertical_position_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "borehole_research_fk" INTEGER,
  "local_vertical_reference_point" TEXT(120),
  "offset" DOUBLE,
  "water_depth" DOUBLE,
  "vertical_datum" TEXT(120),
  "vertical_positioning_date" TEXT(19),
  "vertical_positioning_method" TEXT(120),
  CONSTRAINT "fk_delivered_vertical_position_1" FOREIGN KEY ( borehole_research_fk ) REFERENCES borehole_research ( borehole_research_pk )
);
CREATE TABLE "descriptive_borehole_log" (
  "descriptive_borehole_log_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "borehole_sample_description_fk" INTEGER,
  "description_quality" TEXT(120),
  "described_samples_quality" TEXT(120),
  "continuously_sampled" TEXT(8),
  "description_location" TEXT(120),
  "described_material" TEXT(120),
  "sample_moistness" TEXT(120),
  "mean_highest_groundwater_level" DOUBLE,
  "mean_lowest_groundwater_level" DOUBLE,
  CONSTRAINT "fk_descriptive_borehole_log_1" FOREIGN KEY ( borehole_sample_description_fk ) REFERENCES borehole_sample_description ( borehole_sample_description_pk )
);
CREATE TABLE "event" (
  "event_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "report_history_fk" INTEGER,
  "name" TEXT(120),
  "date" TEXT(10),
  CONSTRAINT "fk_event_1" FOREIGN KEY ( report_history_fk ) REFERENCES report_history ( report_history_pk )
);
CREATE TABLE "excavated_layer" (
  "excavated_layer_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "boring_fk" INTEGER,
  "upper_boundary" DOUBLE,
  "lower_boundary" DOUBLE,
  "excavated_material" TEXT(120),
  CONSTRAINT "fk_excavated_layer_1" FOREIGN KEY ( boring_fk ) REFERENCES boring ( boring_pk )
);
CREATE TABLE "fine_fraction_distribution_gravelly_mineral_soil" (
  "fine_fraction_distribution_gravelly_mineral_soil_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "fraction_distribution_fk" INTEGER,
  "estimated_mass_proportion_sand" INTEGER,
  "estimated_mass_proportion_silt" INTEGER,
  "estimated_mass_proportion_lutum" INTEGER,
  CONSTRAINT "fk_fine_fraction_distribution_gravelly_mineral_soil_1" FOREIGN KEY ( fraction_distribution_fk ) REFERENCES fraction_distribution ( fraction_distribution_pk )
);
CREATE TABLE "fine_fraction_distribution_non_gravelly_mineral_soil" (
  "fine_fraction_distribution_non_gravelly_mineral_soil_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "fraction_distribution_fk" INTEGER,
  "estimated_mass_proportion_sand" INTEGER,
  "estimated_mass_proportion_silt" INTEGER,
  "estimated_mass_proportion_lutum" INTEGER,
  CONSTRAINT "fk_fine_fraction_distribution_non_gravelly_mineral_soil_1" FOREIGN KEY ( fraction_distribution_fk ) REFERENCES fraction_distribution ( fraction_distribution_pk )
);
CREATE TABLE "fine_fraction_distribution_organic_soil" (
  "fine_fraction_distribution_organic_soil_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "fraction_distribution_fk" INTEGER,
  "estimated_mass_proportion_sand" INTEGER,
  "estimated_mass_proportion_silt" INTEGER,
  "estimated_mass_proportion_lutum" INTEGER,
  CONSTRAINT "fk_fine_fraction_distribution_organic_soil_1" FOREIGN KEY ( fraction_distribution_fk ) REFERENCES fraction_distribution ( fraction_distribution_pk )
);
CREATE TABLE "fine_fraction_distribution_shelly_soil" (
  "fine_fraction_distribution_shelly_soil_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "fraction_distribution_fk" INTEGER,
  "estimated_volume_proportion_sand" INTEGER,
  "estimated_volume_proportion_silt" INTEGER,
  "estimated_volume_proportion_lutum" INTEGER,
  CONSTRAINT "fk_fine_fraction_distribution_shelly_soil_1" FOREIGN KEY ( fraction_distribution_fk ) REFERENCES fraction_distribution ( fraction_distribution_pk )
);
CREATE TABLE "fine_fraction_distribution_shelly_soil_archive" (
  "fine_fraction_distribution_shelly_soil_archive_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "fraction_distribution_fk" INTEGER,
  "estimated_mass_proportion_sand" INTEGER,
  "estimated_mass_proportion_silt" INTEGER,
  "estimated_mass_proportion_lutum" INTEGER,
  CONSTRAINT "fk_fine_fraction_distribution_shelly_soil_archive_1" FOREIGN KEY ( fraction_distribution_fk ) REFERENCES fraction_distribution ( fraction_distribution_pk )
);
CREATE TABLE "fluid_mud_layer" (
  "fluid_mud_layer_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "borehole_research_fk" INTEGER,
  "thickness" DOUBLE,
  "colour" TEXT(120),
  "upper_boundary_positioning_method" TEXT(120),
  "lower_boundary_positioning_method" TEXT(120),
  CONSTRAINT "fk_fluid_mud_layer_1" FOREIGN KEY ( borehole_research_fk ) REFERENCES borehole_research ( borehole_research_pk )
);
CREATE TABLE "fraction_distribution" (
  "fraction_distribution_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "soil_fk" INTEGER,
  "fraction_distribution_complete" TEXT(3),
  "estimated_mass_proportion_organic_matter" INTEGER,
  "estimated_mass_proportion_shell_matter" INTEGER,
  "estimated_volume_proportion_shell_matter" INTEGER,
  "estimated_mass_proportion_shell" INTEGER,
  "estimated_mass_proportion_gravel" INTEGER,
  "estimated_volume_proportion_gravel" INTEGER,
  CONSTRAINT "fk_fraction_distribution_1" FOREIGN KEY ( soil_fk ) REFERENCES soil ( soil_pk )
);
CREATE TABLE gpkg_contents (
  table_name TEXT NOT NULL PRIMARY KEY,
  data_type TEXT NOT NULL,
  identifier TEXT UNIQUE,
  description TEXT DEFAULT '',
  last_change DATETIME NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
  min_x DOUBLE,
  min_y DOUBLE,
  max_x DOUBLE,
  max_y DOUBLE,
  srs_id INTEGER,
  CONSTRAINT fk_gc_r_srs_id FOREIGN KEY (srs_id) REFERENCES gpkg_spatial_ref_sys(srs_id)
);
CREATE TABLE gpkg_extensions (
  table_name TEXT,
  column_name TEXT,
  extension_name TEXT NOT NULL,
  definition TEXT NOT NULL,
  scope TEXT NOT NULL,
  CONSTRAINT ge_tce UNIQUE (table_name, column_name, extension_name)
);
CREATE TABLE gpkg_geometry_columns (
  table_name TEXT NOT NULL,
  column_name TEXT NOT NULL,
  geometry_type_name TEXT NOT NULL,
  srs_id INTEGER NOT NULL,
  z TINYINT NOT NULL,
  m TINYINT NOT NULL,
  CONSTRAINT pk_geom_cols PRIMARY KEY (table_name, column_name),
  CONSTRAINT uk_gc_table_name UNIQUE (table_name),
  CONSTRAINT fk_gc_tn FOREIGN KEY (table_name) REFERENCES gpkg_contents(table_name),
  CONSTRAINT fk_gc_srs FOREIGN KEY (srs_id) REFERENCES gpkg_spatial_ref_sys (srs_id)
);
CREATE TABLE gpkg_spatial_ref_sys (
  srs_name TEXT NOT NULL,
  srs_id INTEGER NOT NULL PRIMARY KEY,
  organization TEXT NOT NULL,
  organization_coordsys_id INTEGER NOT NULL,
  definition  TEXT NOT NULL,
  description TEXT
);
CREATE TABLE "gravel_constituent" (
  "gravel_constituent_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "gravel_fraction_fk" INTEGER,
  "gravel_type" TEXT(120),
  "fraction_proportion" TEXT(120),
  "archive_class" TEXT(120),
  CONSTRAINT "fk_gravel_constituent_1" FOREIGN KEY ( gravel_fraction_fk ) REFERENCES gravel_fraction ( gravel_fraction_pk )
);
CREATE TABLE "gravel_fraction" (
  "gravel_fraction_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "soil_fk" INTEGER,
  "gravel_median_class" TEXT(120),
  "angularity" TEXT(120),
  "fine_gravel_content_class" TEXT(120),
  "medium_coarse_gravel_content_class" TEXT(120),
  "very_coarse_gravel_content_class" TEXT(120),
  "ventifact_present" TEXT(8),
  "sphericity" TEXT(120),
  "variegation" TEXT(120),
  "estimated_median" INTEGER,
  "gravel_provenance" TEXT(120),
  CONSTRAINT "fk_gravel_fraction_1" FOREIGN KEY ( soil_fk ) REFERENCES soil ( soil_pk )
);
CREATE TABLE "inclusion" (
  "inclusion_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "soil_fk" INTEGER,
  "soil_type" TEXT(120),
  "percentage_class" TEXT(120),
  "archive_class" TEXT(120),
  "colour" TEXT(120),
  "geological_origin" TEXT(120),
  CONSTRAINT "fk_inclusion_1" FOREIGN KEY ( soil_fk ) REFERENCES soil ( soil_pk )
);
CREATE TABLE "investigated_interval" (
  "investigated_interval_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "borehole_sample_analysis_fk" INTEGER,
  "begin_depth" DOUBLE,
  "end_depth" DOUBLE,
  "sample_quality" TEXT(120),
  "determined_composition_properties" TEXT(120),
  "determined_hydrophysical_properties" TEXT(120),
  "water_content_determined" TEXT(3),
  "volumetric_mass_density_determined" TEXT(3),
  "described" TEXT(3),
  CONSTRAINT "fk_investigated_interval_1" FOREIGN KEY ( borehole_sample_analysis_fk ) REFERENCES borehole_sample_analysis ( borehole_sample_analysis_pk )
);
CREATE TABLE "investigated_material" (
  "investigated_material_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "investigated_interval_fk" INTEGER,
  "special_material" TEXT(120),
  "geological_soil_name" TEXT(120),
  "geotechnical_soil_name" TEXT(120),
  "gravel_content_class" TEXT(120),
  "organic_matter_content_class" TEXT(120),
  "organic_matter_content_class_nen5104" TEXT(120),
  "shell_matter_content_class" TEXT(120),
  "carbonate_content_class" TEXT(120),
  "sand_median_class" TEXT(120),
  "shell_grit_content_class" TEXT(120),
  "shell_fragment_content_class" TEXT(120),
  "whole_shell_content_class" TEXT(120),
  "particular_constituent" TEXT(1000),
  CONSTRAINT "fk_investigated_material_1" FOREIGN KEY ( investigated_interval_fk ) REFERENCES investigated_interval ( investigated_interval_pk )
);
CREATE TABLE "layer" (
  "layer_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "descriptive_borehole_log_fk" INTEGER,
  "upper_boundary" DOUBLE,
  "upper_boundary_determination" TEXT(120),
  "lower_boundary" DOUBLE,
  "lower_boundary_determination" TEXT(120),
  "anthropogenic" TEXT(8),
  "activity_type" TEXT(120),
  "special_material" TEXT(120),
  "post_sedimentary" TEXT(3),
  "horizon_code" TEXT(120),
  "rooted" TEXT(8),
  "human_trace" TEXT(120),
  "geological_origin" TEXT(120),
  "internal_structure_intact" TEXT(3),
  "bioturbated" TEXT(8),
  "slant" TEXT(3),
  "structure" TEXT(1000),
  "vertical_trend" TEXT(1000),
  CONSTRAINT "fk_layer_1" FOREIGN KEY ( descriptive_borehole_log_fk ) REFERENCES descriptive_borehole_log ( descriptive_borehole_log_pk )
);
CREATE TABLE "layer_component" (
  "layer_component_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "layer_fk" INTEGER,
  "layer_proportion" INTEGER,
  CONSTRAINT "fk_layer_component_1" FOREIGN KEY ( layer_fk ) REFERENCES layer ( layer_pk )
);
CREATE TABLE "limited_distribution_fraction63um_to2mm" (
  "limited_distribution_fraction63um_to2mm_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "basic_particle_size_distribution_fk" INTEGER,
  "fraction63to300um" DOUBLE,
  "fraction300to420um" DOUBLE,
  "fraction420to600um" DOUBLE,
  "fraction600to630um" DOUBLE,
  "fraction630to1000um" DOUBLE,
  "fraction1000to1200um" DOUBLE,
  "fraction1200to1400um" DOUBLE,
  "fraction1400um_to2mm" DOUBLE,
  CONSTRAINT "fk_limited_distribution_fraction63um_to2mm_1" FOREIGN KEY ( basic_particle_size_distribution_fk ) REFERENCES basic_particle_size_distribution ( basic_particle_size_distribution_pk )
);
CREATE TABLE "mass_loss_carbonate_content" (
  "mass_loss_carbonate_content_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "carbonate_content_determination_fk" INTEGER,
  "mass105degrees_celsius" DOUBLE,
  "mass800degrees_celsius" DOUBLE,
  "mass1000degrees_celsius" DOUBLE,
  CONSTRAINT "fk_mass_loss_carbonate_content_1" FOREIGN KEY ( carbonate_content_determination_fk ) REFERENCES carbonate_content_determination ( carbonate_content_determination_pk )
);
CREATE TABLE "mass_loss_organic_matter_content" (
  "mass_loss_organic_matter_content_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "organic_matter_content_determination_fk" INTEGER,
  "mass105degrees_celsius" DOUBLE,
  "mass450degrees_celsius" DOUBLE,
  "mass550degrees_celsius" DOUBLE,
  CONSTRAINT "fk_mass_loss_organic_matter_content_1" FOREIGN KEY ( organic_matter_content_determination_fk ) REFERENCES organic_matter_content_determination ( organic_matter_content_determination_pk )
);
CREATE TABLE "minimal_distribution_fraction63um_to2mm" (
  "minimal_distribution_fraction63um_to2mm_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "basic_particle_size_distribution_fk" INTEGER,
  "fraction63to90um" DOUBLE,
  "fraction90to105um" DOUBLE,
  "fraction105to125um" DOUBLE,
  "fraction125to150um" DOUBLE,
  "fraction150to180um" DOUBLE,
  "fraction180to200um" DOUBLE,
  "fraction200to210um" DOUBLE,
  "fraction210to250um" DOUBLE,
  "fraction250to300um" DOUBLE,
  "fraction300to355um" DOUBLE,
  "fraction355to420um" DOUBLE,
  "fraction420to500um" DOUBLE,
  "fraction500to600um" DOUBLE,
  "fraction600to630um" DOUBLE,
  "fraction630to710um" DOUBLE,
  "fraction710to1000um" DOUBLE,
  "fraction1000to1400um" DOUBLE,
  "fraction1400um_to2mm" DOUBLE,
  CONSTRAINT "fk_minimal_distribution_fraction63um_to2mm_1" FOREIGN KEY ( basic_particle_size_distribution_fk ) REFERENCES basic_particle_size_distribution ( basic_particle_size_distribution_pk )
);
CREATE TABLE "minimal_distribution_fraction_smaller63um" (
  "minimal_distribution_fraction_smaller63um_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "basic_particle_size_distribution_fk" INTEGER,
  "fraction0to2um" DOUBLE,
  "fraction2to4um" DOUBLE,
  "fraction4to8um" DOUBLE,
  "fraction8to16um" DOUBLE,
  "fraction16to32um" DOUBLE,
  "fraction32to50um" DOUBLE,
  "fraction50to63um" DOUBLE,
  CONSTRAINT "fk_minimal_distribution_fraction_smaller63um_1" FOREIGN KEY ( basic_particle_size_distribution_fk ) REFERENCES basic_particle_size_distribution ( basic_particle_size_distribution_pk )
);
CREATE TABLE "mottle" (
  "mottle_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "soil_fk" INTEGER,
  "colour" TEXT(120),
  "density" TEXT(120),
  "in_bands" TEXT(8),
  CONSTRAINT "fk_mottle_1" FOREIGN KEY ( soil_fk ) REFERENCES soil ( soil_pk )
);
CREATE TABLE "munsell_colour" (
  "munsell_colour_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "soil_fk" INTEGER,
  "munsell_hue" TEXT(120),
  "munsell_value" TEXT(120),
  "munsell_chroma" TEXT(120),
  CONSTRAINT "fk_munsell_colour_1" FOREIGN KEY ( soil_fk ) REFERENCES soil ( soil_pk )
);
CREATE TABLE "nga_properties" (
  "id" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "property" TEXT NOT NULL,
  "value" TEXT,
  UNIQUE (property, value)
);
CREATE TABLE "not_described_interval" (
  "not_described_interval_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "descriptive_borehole_log_fk" INTEGER,
  "begin_depth" DOUBLE,
  "end_depth" DOUBLE,
  "no_description_reason" TEXT(120),
  CONSTRAINT "fk_not_described_interval_1" FOREIGN KEY ( descriptive_borehole_log_fk ) REFERENCES descriptive_borehole_log ( descriptive_borehole_log_pk )
);
CREATE TABLE "organic_carbon_content_determination" (
  "organic_carbon_content_determination_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "investigated_interval_fk" INTEGER,
  "determination_procedure" TEXT(120),
  "determination_method" TEXT(120),
  "detection_limit" DOUBLE,
  "organic_carbon_content" DOUBLE,
  "performance_irregularity" TEXT(1000),
  "material_irregularity" TEXT(1000),
  CONSTRAINT "fk_organic_carbon_content_determination_1" FOREIGN KEY ( investigated_interval_fk ) REFERENCES investigated_interval ( investigated_interval_pk )
);
CREATE TABLE "organic_matter_content_determination" (
  "organic_matter_content_determination_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "investigated_interval_fk" INTEGER,
  "determination_procedure" TEXT(120),
  "determination_method" TEXT(120),
  "drying_period" TEXT(120),
  "lutum_correction_applied" TEXT(3),
  "free_iron_correction_applied" TEXT(3),
  "free_iron_content" DOUBLE,
  "organic_matter_content" DOUBLE,
  "performance_irregularity" TEXT(1000),
  "material_irregularity" TEXT(1000),
  CONSTRAINT "fk_organic_matter_content_determination_1" FOREIGN KEY ( investigated_interval_fk ) REFERENCES investigated_interval ( investigated_interval_pk )
);
CREATE TABLE "particle_size_distribution_determination" (
  "particle_size_distribution_determination_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "investigated_interval_fk" INTEGER,
  "determination_procedure" TEXT(120),
  "determination_method" TEXT(120),
  "fraction_distribution" TEXT(120),
  "removal_method_organic_matter" TEXT(120),
  "removal_method_carbonate" TEXT(120),
  "mass_dry_material" DOUBLE,
  "dispersion_method" TEXT(120),
  "calculation_value_particle_density" DOUBLE,
  "calculation_value_origin" TEXT(120),
  "applied_optical_model" TEXT(120),
  "removed_material" TEXT(1000),
  "performance_irregularity" TEXT(1000),
  "material_irregularity" TEXT(1000),
  CONSTRAINT "fk_particle_size_distribution_determination_1" FOREIGN KEY ( investigated_interval_fk ) REFERENCES investigated_interval ( investigated_interval_pk )
);
CREATE TABLE "particular_constituent" (
  "particular_constituent_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "soil_fk" INTEGER,
  "constituent_type" TEXT(120),
  "percentage_class" TEXT(120),
  "archive_class" TEXT(120),
  CONSTRAINT "fk_particular_constituent_1" FOREIGN KEY ( soil_fk ) REFERENCES soil ( soil_pk )
);
CREATE TABLE "peat_constituent" (
  "peat_constituent_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "peat_fraction_fk" INTEGER,
  "plant_remain_type" TEXT(120),
  "percentage_class" TEXT(120),
  "archive_class" TEXT(120),
  CONSTRAINT "fk_peat_constituent_1" FOREIGN KEY ( peat_fraction_fk ) REFERENCES peat_fraction ( peat_fraction_pk )
);
CREATE TABLE "peat_fraction" (
  "peat_fraction_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "soil_fk" INTEGER,
  "peat_type" TEXT(120),
  CONSTRAINT "fk_peat_fraction_1" FOREIGN KEY ( soil_fk ) REFERENCES soil ( soil_pk )
);
CREATE TABLE "post_sedimentary_discontinuity" (
  "post_sedimentary_discontinuity_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "descriptive_borehole_log_fk" INTEGER,
  "begin_depth" DOUBLE,
  "end_depth" DOUBLE,
  "discontinuity_type" TEXT(120),
  CONSTRAINT "fk_post_sedimentary_discontinuity_1" FOREIGN KEY ( descriptive_borehole_log_fk ) REFERENCES descriptive_borehole_log ( descriptive_borehole_log_pk )
);
CREATE TABLE "registration_history" (
  "registration_history_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "borehole_research_fk" INTEGER,
  "object_registration_time" TEXT(25),
  "registration_status" TEXT(120),
  "latest_addition_time" TEXT(25),
  "registration_completion_time" TEXT(25),
  "corrected" TEXT(8),
  "latest_correction_time" TEXT(25),
  "under_review" TEXT(8),
  "under_review_time" TEXT(25),
  "deregistered" TEXT(8),
  "deregistration_time" TEXT(25),
  "reregistered" TEXT(8),
  "reregistration_time" TEXT(25),
  CONSTRAINT "fk_registration_history_1" FOREIGN KEY ( borehole_research_fk ) REFERENCES borehole_research ( borehole_research_pk )
);
CREATE TABLE "report_history" (
  "report_history_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "borehole_research_fk" INTEGER,
  "report_start_date" TEXT(10),
  "report_end_date" TEXT(10),
  CONSTRAINT "fk_report_history_1" FOREIGN KEY ( borehole_research_fk ) REFERENCES borehole_research ( borehole_research_pk )
);
CREATE VIRTUAL TABLE "rtree_borehole_research_standardized_location" USING rtree(id, minx, maxx, miny, maxy);
CREATE TABLE "rtree_borehole_research_standardized_location_node"(nodeno INTEGER PRIMARY KEY,data);
CREATE TABLE "rtree_borehole_research_standardized_location_parent"(nodeno INTEGER PRIMARY KEY,parentnode);
CREATE TABLE "rtree_borehole_research_standardized_location_rowid"(rowid INTEGER PRIMARY KEY,nodeno);
CREATE TABLE "sampled_interval" (
  "sampled_interval_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "boring_fk" INTEGER,
  "begin_depth" DOUBLE,
  "end_depth" DOUBLE,
  "pre_treatment" TEXT(120),
  "sampling_method" TEXT(120),
  "sampling_quality" TEXT(120),
  "orientated_sampled" TEXT(3),
  CONSTRAINT "fk_sampled_interval_1" FOREIGN KEY ( boring_fk ) REFERENCES boring ( boring_pk )
);
CREATE TABLE "sampler" (
  "sampler_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "sampled_interval_fk" INTEGER,
  "sampler_type" TEXT(120),
  "sample_container_diameter" INTEGER,
  "sample_container_length" DOUBLE,
  "cutting_shoe_inside_diameter" INTEGER,
  "stocking_used" TEXT(3),
  "right_angled_cutting_shoe" TEXT(3),
  "taper_angle" INTEGER,
  "cutting_shoe_outside_diameter" INTEGER,
  "lubrication_fluid_used" TEXT(3),
  "core_catcher_present" TEXT(3),
  "piston_present" TEXT(3),
  CONSTRAINT "fk_sampler_1" FOREIGN KEY ( sampled_interval_fk ) REFERENCES sampled_interval ( sampled_interval_pk )
);
CREATE TABLE "sand_constituent" (
  "sand_constituent_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "sand_fraction_fk" INTEGER,
  "grain_colour" TEXT(120),
  "percentage_class" TEXT(120),
  "archive_class" TEXT(120),
  CONSTRAINT "fk_sand_constituent_1" FOREIGN KEY ( sand_fraction_fk ) REFERENCES sand_fraction ( sand_fraction_pk )
);
CREATE TABLE "sand_fraction" (
  "sand_fraction_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "soil_fk" INTEGER,
  "dark_grain_content_class" TEXT(120),
  "dark_grain_content_class_archive" TEXT(120),
  "angularity" TEXT(120),
  "sand_median_class" TEXT(120),
  "sand_sorting" TEXT(120),
  "variegation" TEXT(120),
  "anomalously_coarse_content_class" TEXT(120),
  "anomalously_coarse_content_class_archive" TEXT(120),
  "granule_content_class" TEXT(120),
  "granule_content_class_archive" TEXT(120),
  "estimated_median" INTEGER,
  "sand_median_class50to2000" TEXT(120),
  CONSTRAINT "fk_sand_fraction_1" FOREIGN KEY ( soil_fk ) REFERENCES soil ( soil_pk )
);
CREATE TABLE "saturated_permeability_at_specific_load" (
  "saturated_permeability_at_specific_load_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "saturated_permeability_determination_fk" INTEGER,
  "load" DOUBLE,
  "saturated_permeability" DOUBLE,
  CONSTRAINT "fk_saturated_permeability_at_specific_load_1" FOREIGN KEY ( saturated_permeability_determination_fk ) REFERENCES saturated_permeability_determination ( saturated_permeability_determination_pk )
);
CREATE TABLE "saturated_permeability_determination" (
  "saturated_permeability_determination_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "investigated_interval_fk" INTEGER,
  "determination_procedure" TEXT(120),
  "determination_method" TEXT(120),
  "vertically_determined" TEXT(3),
  "saturation_method" TEXT(120),
  "used_medium" TEXT(120),
  "water_degassed" TEXT(3),
  "volumetric_mass_density_water" DOUBLE,
  "porous_disc_wet" TEXT(3),
  "vertical_strain" DOUBLE,
  "swell_observed" TEXT(3),
  "ring_water_repellent" TEXT(3),
  "current_downwards" TEXT(3),
  "temperature" DOUBLE,
  "maximum_gradient" DOUBLE,
  "water_content_afterwards" DOUBLE,
  "performance_irregularity" TEXT(1000),
  "material_irregularity" TEXT(1000),
  CONSTRAINT "fk_saturated_permeability_determination_1" FOREIGN KEY ( investigated_interval_fk ) REFERENCES investigated_interval ( investigated_interval_pk )
);
CREATE TABLE "sediment_lens" (
  "sediment_lens_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "soil_fk" INTEGER,
  "soil_type" TEXT(120),
  "percentage_class" TEXT(120),
  "archive_class" TEXT(120),
  "colour" TEXT(120),
  "geological_origin" TEXT(120),
  CONSTRAINT "fk_sediment_lens_1" FOREIGN KEY ( soil_fk ) REFERENCES soil ( soil_pk )
);
CREATE TABLE "shell_constituent" (
  "shell_constituent_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "shell_fraction_fk" INTEGER,
  "shell_fraction_archive_fk" INTEGER,
  "shell_taxon" TEXT(120),
  "relative_abundance" INTEGER,
  "relative_abundance_class" TEXT(120),
  "relative_abundance_class_archive" TEXT(120),
  CONSTRAINT "fk_shell_constituent_1" FOREIGN KEY ( shell_fraction_fk ) REFERENCES shell_fraction ( shell_fraction_pk ),
  CONSTRAINT "fk_shell_constituent_2" FOREIGN KEY ( shell_fraction_archive_fk ) REFERENCES shell_fraction_archive ( shell_fraction_archive_pk )
);
CREATE TABLE "shell_fraction" (
  "shell_fraction_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "soil_fk" INTEGER,
  "grit_content_class" TEXT(120),
  "fragment_content_class" TEXT(120),
  "remains_content_class" TEXT(120),
  "whole_content_class" TEXT(120),
  "doublets" TEXT(8),
  "thick_walled_content_class" TEXT(120),
  "thin_walled_content_class" TEXT(120),
  "in_situ" TEXT(3),
  "weathering_degree" TEXT(120),
  CONSTRAINT "fk_shell_fraction_1" FOREIGN KEY ( soil_fk ) REFERENCES soil ( soil_pk )
);
CREATE TABLE "shell_fraction_archive" (
  "shell_fraction_archive_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "soil_fk" INTEGER,
  "grit_content_class" TEXT(120),
  "fragment_content_class" TEXT(120),
  "remains_content_class" TEXT(120),
  "whole_content_class" TEXT(120),
  "doublets" TEXT(8),
  "thick_walled_content_class" TEXT(120),
  "thin_walled_content_class" TEXT(120),
  "weathering_degree" TEXT(120),
  CONSTRAINT "fk_shell_fraction_archive_1" FOREIGN KEY ( soil_fk ) REFERENCES soil ( soil_pk )
);
CREATE TABLE "site_characteristic" (
  "site_characteristic_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "borehole_research_fk" INTEGER,
  "soil_use" TEXT(120),
  "position_on_ground_body" TEXT(120),
  "landscape_element" TEXT(120),
  "hydrological_setting" TEXT(120),
  "current_process" TEXT(120),
  "temporary_change" TEXT(120),
  CONSTRAINT "fk_site_characteristic_1" FOREIGN KEY ( borehole_research_fk ) REFERENCES borehole_research ( borehole_research_pk )
);
CREATE TABLE "soil" (
  "soil_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "layer_component_fk" INTEGER,
  "thin_stratum_fk" INTEGER,
  "layer_fk" INTEGER,
  "geological_soil_name" TEXT(120),
  "geotechnical_soil_name" TEXT(120),
  "soil_name_nen5104" TEXT(120),
  "gravel_content_class" TEXT(120),
  "mica_content_class" TEXT(120),
  "mica_content_class_archive" TEXT(120),
  "organic_matter_content_class" TEXT(120),
  "organic_matter_content_class_nen5104" TEXT(120),
  "shell_matter_content_class" TEXT(120),
  "shell_matter_content_class_archive" TEXT(120),
  "glauconite_content_class" TEXT(120),
  "glauconite_content_class_archive" TEXT(120),
  "carbonate_content_class" TEXT(120),
  "colour" TEXT(120),
  "mottled" TEXT(3),
  "fine_soil_consistency" TEXT(120),
  "organic_soil_consistency" TEXT(120),
  "sedimentary_phenomenon" TEXT(120),
  "organic_soil_texture" TEXT(120),
  "soil_name_berendsen_stouthamer" TEXT(120),
  "geological_soil_name_interpreted" TEXT(120),
  "gravel_content_class_to50" TEXT(120),
  "very_coarse_fraction_content_class" TEXT(1000),
  "very_coarse_fraction_content_class_archive" TEXT(1000),
  CONSTRAINT "fk_soil_1" FOREIGN KEY ( layer_component_fk ) REFERENCES layer_component ( layer_component_pk ),
  CONSTRAINT "fk_soil_2" FOREIGN KEY ( thin_stratum_fk ) REFERENCES thin_stratum ( thin_stratum_pk ),
  CONSTRAINT "fk_soil_3" FOREIGN KEY ( layer_fk ) REFERENCES layer ( layer_pk )
);
CREATE TABLE sqlite_sequence(name,seq);
CREATE TABLE "standard_distribution_fraction63um_to2mm" (
  "standard_distribution_fraction63um_to2mm_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "basic_particle_size_distribution_fk" INTEGER,
  "fraction63to75um" DOUBLE,
  "fraction75to90um" DOUBLE,
  "fraction90to105um" DOUBLE,
  "fraction105to125um" DOUBLE,
  "fraction125to150um" DOUBLE,
  "fraction150to180um" DOUBLE,
  "fraction180to200um" DOUBLE,
  "fraction200to210um" DOUBLE,
  "fraction210to250um" DOUBLE,
  "fraction250to300um" DOUBLE,
  "fraction300to355um" DOUBLE,
  "fraction355to420um" DOUBLE,
  "fraction420to500um" DOUBLE,
  "fraction500to600um" DOUBLE,
  "fraction600to630um" DOUBLE,
  "fraction630to710um" DOUBLE,
  "fraction710to850um" DOUBLE,
  "fraction850to1000um" DOUBLE,
  "fraction1000to1200um" DOUBLE,
  "fraction1200to1400um" DOUBLE,
  "fraction1400to1700um" DOUBLE,
  "fraction1700um_to2mm" DOUBLE,
  CONSTRAINT "fk_standard_distribution_fraction63um_to2mm_1" FOREIGN KEY ( basic_particle_size_distribution_fk ) REFERENCES basic_particle_size_distribution ( basic_particle_size_distribution_pk )
);
CREATE TABLE "standard_distribution_fraction_larger2mm" (
  "standard_distribution_fraction_larger2mm_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "basic_particle_size_distribution_fk" INTEGER,
  "fraction2to5_6mm" DOUBLE,
  "fraction5_6to6_3mm" DOUBLE,
  "fraction6_3to10mm" DOUBLE,
  "fraction10to16mm" DOUBLE,
  "fraction16to20mm" DOUBLE,
  "fraction20to37_5mm" DOUBLE,
  "fraction37_5to63mm" DOUBLE,
  "fraction_larger63mm" DOUBLE,
  CONSTRAINT "fk_standard_distribution_fraction_larger2mm_1" FOREIGN KEY ( basic_particle_size_distribution_fk ) REFERENCES basic_particle_size_distribution ( basic_particle_size_distribution_pk )
);
CREATE TABLE "standard_distribution_fraction_smaller63um" (
  "standard_distribution_fraction_smaller63um_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "basic_particle_size_distribution_fk" INTEGER,
  "fraction0to0_2um" DOUBLE,
  "fraction0_2to0_5um" DOUBLE,
  "fraction0_5to1um" DOUBLE,
  "fraction1to2um" DOUBLE,
  "fraction2to4um" DOUBLE,
  "fraction4to8um" DOUBLE,
  "fraction8to16um" DOUBLE,
  "fraction16to25um" DOUBLE,
  "fraction25to32um" DOUBLE,
  "fraction32to50um" DOUBLE,
  "fraction50to63um" DOUBLE,
  CONSTRAINT "fk_standard_distribution_fraction_smaller63um_1" FOREIGN KEY ( basic_particle_size_distribution_fk ) REFERENCES basic_particle_size_distribution ( basic_particle_size_distribution_pk )
);
CREATE TABLE "sulfur_content_determination" (
  "sulfur_content_determination_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "investigated_interval_fk" INTEGER,
  "determination_procedure" TEXT(120),
  "determination_method" TEXT(120),
  "detection_limit" DOUBLE,
  "sulfur_content" DOUBLE,
  "performance_irregularity" TEXT(1000),
  "material_irregularity" TEXT(1000),
  CONSTRAINT "fk_sulfur_content_determination_1" FOREIGN KEY ( investigated_interval_fk ) REFERENCES investigated_interval ( investigated_interval_pk )
);
CREATE TABLE "thin_stratum" (
  "thin_stratum_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "layer_fk" INTEGER,
  "layer_proportion" INTEGER,
  "layer_proportion_class" TEXT(120),
  "stratum_thickness_class" TEXT(120),
  "geological_origin" TEXT(120),
  "layer_proportion_class_archive" TEXT(120),
  CONSTRAINT "fk_thin_stratum_1" FOREIGN KEY ( layer_fk ) REFERENCES layer ( layer_pk )
);
CREATE TABLE "volumetric_mass_density_determination" (
  "volumetric_mass_density_determination_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "investigated_interval_fk" INTEGER,
  "determination_procedure" TEXT(120),
  "determination_method" TEXT(120),
  "sample_moistness" TEXT(120),
  "specimen_volume" DOUBLE,
  "under_load" TEXT(3),
  "vertical_strain" DOUBLE,
  "saturated" TEXT(3),
  "swell_observed" TEXT(3),
  "volumetric_mass_density" DOUBLE,
  "performance_irregularity" TEXT(1000),
  "material_irregularity" TEXT(1000),
  CONSTRAINT "fk_volumetric_mass_density_determination_1" FOREIGN KEY ( investigated_interval_fk ) REFERENCES investigated_interval ( investigated_interval_pk )
);
CREATE TABLE "volumetric_mass_density_solids_determination" (
  "volumetric_mass_density_solids_determination_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "investigated_interval_fk" INTEGER,
  "determination_procedure" TEXT(120),
  "determination_method" TEXT(120),
  "used_medium" TEXT(120),
  "sample_container_volume" TEXT(120),
  "volumetric_mass_density_solids" DOUBLE,
  "removed_material" TEXT(1000),
  "performance_irregularity" TEXT(1000),
  "material_irregularity" TEXT(1000),
  CONSTRAINT "fk_volumetric_mass_density_solids_determination_1" FOREIGN KEY ( investigated_interval_fk ) REFERENCES investigated_interval ( investigated_interval_pk )
);
CREATE TABLE "volumetric_mass_dry_density_determination" (
  "volumetric_mass_dry_density_determination_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "investigated_interval_fk" INTEGER,
  "determination_procedure" TEXT(120),
  "determination_method" TEXT(120),
  "sample_moistness" TEXT(120),
  "specimen_volume" DOUBLE,
  "under_load" TEXT(3),
  "vertical_strain" DOUBLE,
  "saturated" TEXT(3),
  "swell_observed" TEXT(3),
  "drying_temperature" TEXT(120),
  "drying_period" TEXT(120),
  "salt_correction_method" TEXT(120),
  "volumetric_mass_dry_density" DOUBLE,
  "performance_irregularity" TEXT(1000),
  "material_irregularity" TEXT(1000),
  CONSTRAINT "fk_volumetric_mass_dry_density_determination_1" FOREIGN KEY ( investigated_interval_fk ) REFERENCES investigated_interval ( investigated_interval_pk )
);
CREATE TABLE "water_content_determination" (
  "water_content_determination_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "investigated_interval_fk" INTEGER,
  "determination_procedure" TEXT(120),
  "determination_method" TEXT(120),
  "sample_moistness" TEXT(120),
  "drying_temperature" TEXT(120),
  "drying_period" TEXT(120),
  "salt_correction_method" TEXT(120),
  "water_content" DOUBLE,
  "removed_material" TEXT(1000),
  "performance_irregularity" TEXT(1000),
  "material_irregularity" TEXT(1000),
  CONSTRAINT "fk_water_content_determination_1" FOREIGN KEY ( investigated_interval_fk ) REFERENCES investigated_interval ( investigated_interval_pk )
);
