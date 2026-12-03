CREATE TABLE "basic_distribution_fraction_smaller50um" (
  "basic_distribution_fraction_smaller50um_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "basic_particle_size_distribution_fk" INTEGER,
  "fraction0to2um" DOUBLE,
  "fraction2to50um" DOUBLE,
  CONSTRAINT "fk_basic_distribution_fraction_smaller50um_1" FOREIGN KEY ( basic_particle_size_distribution_fk ) REFERENCES basic_particle_size_distribution ( basic_particle_size_distribution_pk )
);
CREATE TABLE "basic_particle_size_distribution" (
  "basic_particle_size_distribution_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "particle_size_distribution_determination_fk" INTEGER,
  "fraction_smaller50um" DOUBLE,
  "fraction50to63um" DOUBLE,
  "fraction63to2000um" DOUBLE,
  CONSTRAINT "fk_basic_particle_size_distribution_1" FOREIGN KEY ( particle_size_distribution_determination_fk ) REFERENCES particle_size_distribution_determination ( particle_size_distribution_determination_pk )
);
CREATE TABLE "bored_interval" (
  "bored_interval_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "boring_tool_fk" INTEGER,
  "begin_depth" DOUBLE,
  "end_depth" DOUBLE,
  CONSTRAINT "fk_bored_interval_1" FOREIGN KEY ( boring_tool_fk ) REFERENCES boring_tool ( boring_tool_pk )
);
CREATE TABLE "bored_trajectory" (
  "bored_trajectory_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "boring_fk" INTEGER,
  "begin_depth" DOUBLE,
  "end_depth" DOUBLE,
  CONSTRAINT "fk_bored_trajectory_1" FOREIGN KEY ( boring_fk ) REFERENCES boring ( boring_pk )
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
  "site_characteristic_determined" TEXT(8),
  "litter_layer_investigated" TEXT(3),
  "borehole_geophysically_logged" TEXT(3),
  "borehole_samples_described" TEXT(3),
  "borehole_samples_analyzed" TEXT(3),
  "borehole_samples_photographed" TEXT(3),
  "applied_transformation" TEXT(120),
  "standardized_location" POINT
);
CREATE TABLE "borehole_sample_analysis" (
  "borehole_sample_analysis_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "borehole_research_fk" INTEGER,
  "analysis_report_date" TEXT(10),
  "analysis_type" TEXT(120),
  "location_specific" TEXT(3),
  "investigated_area" TEXT(120),
  CONSTRAINT "fk_borehole_sample_analysis_1" FOREIGN KEY ( borehole_research_fk ) REFERENCES borehole_research ( borehole_research_pk )
);
CREATE TABLE "borehole_sample_description" (
  "borehole_sample_description_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "borehole_research_fk" INTEGER,
  "description_completion_date" TEXT(10),
  "description_method" TEXT(120),
  "description_location" TEXT(120),
  "fraction_distribution_determined" TEXT(3),
  "lower_boundary_sand_fraction" TEXT(120),
  CONSTRAINT "fk_borehole_sample_description_1" FOREIGN KEY ( borehole_research_fk ) REFERENCES borehole_research ( borehole_research_pk )
);
CREATE TABLE "boring" (
  "boring_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "borehole_research_fk" INTEGER,
  "boring_start_date" TEXT(10),
  "boring_end_date" TEXT(10),
  "casing_used" TEXT(8),
  "flushing_medium" TEXT(120),
  "stop_criterion" TEXT(120),
  "trajectory_removed" TEXT(3),
  "boring_standard" TEXT(120),
  CONSTRAINT "fk_boring_1" FOREIGN KEY ( borehole_research_fk ) REFERENCES borehole_research ( borehole_research_pk )
);
CREATE TABLE "boring_tool" (
  "boring_tool_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "boring_fk" INTEGER,
  "boring_tool_type" TEXT(120),
  "boring_tool_diameter" INTEGER,
  CONSTRAINT "fk_boring_tool_1" FOREIGN KEY ( boring_fk ) REFERENCES boring ( boring_pk )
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
CREATE TABLE "consolidated_rock_layer" (
  "consolidated_rock_layer_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "descriptive_borehole_log_fk" INTEGER,
  "upper_boundary" DOUBLE,
  "lower_boundary" DOUBLE,
  "horizon_code" TEXT(120),
  "rock_type" TEXT(120),
  CONSTRAINT "fk_consolidated_rock_layer_1" FOREIGN KEY ( descriptive_borehole_log_fk ) REFERENCES descriptive_borehole_log ( descriptive_borehole_log_pk )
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
  "sample_quality" TEXT(120),
  "mean_highest_groundwater_level_reached" TEXT(3),
  "root_penetrable_depth_reached" TEXT(8),
  "root_penetrable_depth" DOUBLE,
  "mean_highest_groundwater_level" DOUBLE,
  "mean_lowest_groundwater_level" DOUBLE,
  CONSTRAINT "fk_descriptive_borehole_log_1" FOREIGN KEY ( borehole_sample_description_fk ) REFERENCES borehole_sample_description ( borehole_sample_description_pk )
);
CREATE TABLE "detailed_distribution_fraction63to2000um" (
  "detailed_distribution_fraction63to2000um_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "basic_particle_size_distribution_fk" INTEGER,
  "fraction63to105um" DOUBLE,
  "fraction105to210um" DOUBLE,
  "fraction210to300um" DOUBLE,
  "fraction300to420um" DOUBLE,
  "fraction420to600um" DOUBLE,
  "fraction600to850um" DOUBLE,
  "fraction850to1200um" DOUBLE,
  "fraction1200to1700um" DOUBLE,
  "fraction1700to2000um" DOUBLE,
  CONSTRAINT "fk_detailed_distribution_fraction63to2000um_1" FOREIGN KEY ( basic_particle_size_distribution_fk ) REFERENCES basic_particle_size_distribution ( basic_particle_size_distribution_pk )
);
CREATE TABLE "detailed_distribution_fraction_smaller50um" (
  "detailed_distribution_fraction_smaller50um_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "basic_particle_size_distribution_fk" INTEGER,
  "fraction0to2um" DOUBLE,
  "fraction2to4um" DOUBLE,
  "fraction4to8um" DOUBLE,
  "fraction8to16um" DOUBLE,
  "fraction16to25um" DOUBLE,
  "fraction25to35um" DOUBLE,
  "fraction35to50um" DOUBLE,
  CONSTRAINT "fk_detailed_distribution_fraction_smaller50um_1" FOREIGN KEY ( basic_particle_size_distribution_fk ) REFERENCES basic_particle_size_distribution ( basic_particle_size_distribution_pk )
);
CREATE TABLE "dry_bulk_density_determination" (
  "dry_bulk_density_determination_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "investigated_interval_fk" INTEGER,
  "determination_procedure" TEXT(120),
  "determination_method" TEXT(120),
  "ring_diameter" DOUBLE,
  "ring_height" DOUBLE,
  "drying_temperature" TEXT(120),
  "volume_water_saturated" TEXT(8),
  "dry_bulk_density" DOUBLE,
  "material_irregularity" TEXT(1000),
  CONSTRAINT "fk_dry_bulk_density_determination_1" FOREIGN KEY ( investigated_interval_fk ) REFERENCES investigated_interval ( investigated_interval_pk )
);
CREATE TABLE "feature_bottom" (
  "feature_bottom_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "soil_classification_fk" INTEGER,
  "feature" TEXT(120),
  "begin_depth" DOUBLE,
  CONSTRAINT "fk_feature_bottom_1" FOREIGN KEY ( soil_classification_fk ) REFERENCES soil_classification ( soil_classification_pk )
);
CREATE TABLE "fine_fraction_distribution" (
  "fine_fraction_distribution_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "fraction_distribution_fk" INTEGER,
  "clay_content" INTEGER,
  "silt_content" INTEGER,
  "sand_content" INTEGER,
  CONSTRAINT "fk_fine_fraction_distribution_1" FOREIGN KEY ( fraction_distribution_fk ) REFERENCES fraction_distribution ( fraction_distribution_pk )
);
CREATE TABLE "fraction_distribution" (
  "fraction_distribution_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "soil_type_fk" INTEGER,
  "gravel_content" DOUBLE,
  "shell_matter_content" DOUBLE,
  "organic_matter_content" DOUBLE,
  "fine_fraction_content" DOUBLE,
  CONSTRAINT "fk_fraction_distribution_1" FOREIGN KEY ( soil_type_fk ) REFERENCES soil_type ( soil_type_pk )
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
CREATE TABLE "hydraulic_conductivity_change" (
  "hydraulic_conductivity_change_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "hydraulic_conductivity_determination_fk" INTEGER,
  CONSTRAINT "fk_hydraulic_conductivity_change_1" FOREIGN KEY ( hydraulic_conductivity_determination_fk ) REFERENCES hydraulic_conductivity_determination ( hydraulic_conductivity_determination_pk )
);
CREATE TABLE "hydraulic_conductivity_characteristic" (
  "hydraulic_conductivity_characteristic_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "hydrophysical_characteristics_modelling_fk" INTEGER,
  "modelled_saturated_hydraulic_conductivity" DOUBLE,
  "simple_curve" TEXT(3),
  CONSTRAINT "fk_hydraulic_conductivity_characteristic_1" FOREIGN KEY ( hydrophysical_characteristics_modelling_fk ) REFERENCES hydrophysical_characteristics_modelling ( hydrophysical_characteristics_modelling_pk )
);
CREATE TABLE "hydraulic_conductivity_determination" (
  "hydraulic_conductivity_determination_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "investigated_interval_fk" INTEGER,
  "determination_id" TEXT(5),
  "determination_procedure" TEXT(120),
  "determination_method" TEXT(120),
  "vertically_sampled" TEXT(8),
  "ring_diameter" DOUBLE,
  "ring_height" DOUBLE,
  "flow_downwards" TEXT(3),
  "used_medium" TEXT(120),
  "water_degassed" TEXT(3),
  "temperature" DOUBLE,
  "performance_irregularity" TEXT(120),
  "saturated_hydraulic_conductivity" DOUBLE,
  "material_irregularity" TEXT(1000),
  CONSTRAINT "fk_hydraulic_conductivity_determination_1" FOREIGN KEY ( investigated_interval_fk ) REFERENCES investigated_interval ( investigated_interval_pk )
);
CREATE TABLE "hydraulic_conductivity_state" (
  "hydraulic_conductivity_state_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "hydraulic_conductivity_change_fk" INTEGER,
  "soil_water_potential" DOUBLE,
  "hydraulic_conductivity" DOUBLE,
  "volumetric_water_content" DOUBLE,
  CONSTRAINT "fk_hydraulic_conductivity_state_1" FOREIGN KEY ( hydraulic_conductivity_change_fk ) REFERENCES hydraulic_conductivity_change ( hydraulic_conductivity_change_pk )
);
CREATE TABLE "hydrophysical_characteristics_modelling" (
  "hydrophysical_characteristics_modelling_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "investigated_interval_fk" INTEGER,
  "modelling_procedure" TEXT(120),
  "modelling_method" TEXT(120),
  "determination_id" TEXT(1000),
  CONSTRAINT "fk_hydrophysical_characteristics_modelling_1" FOREIGN KEY ( investigated_interval_fk ) REFERENCES investigated_interval ( investigated_interval_pk )
);
CREATE TABLE "incomplete_fraction_specification" (
  "incomplete_fraction_specification_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "soil_type_fk" INTEGER,
  "organic_matter_content" DOUBLE,
  "clay_content" INTEGER,
  "silt_content" INTEGER,
  "sand_content" INTEGER,
  CONSTRAINT "fk_incomplete_fraction_specification_1" FOREIGN KEY ( soil_type_fk ) REFERENCES soil_type ( soil_type_pk )
);
CREATE TABLE "intermediate_event" (
  "intermediate_event_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "report_history_fk" INTEGER,
  "event_name" TEXT(120),
  "event_date" TEXT(10),
  CONSTRAINT "fk_intermediate_event_1" FOREIGN KEY ( report_history_fk ) REFERENCES report_history ( report_history_pk )
);
CREATE TABLE "investigated_interval" (
  "investigated_interval_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "borehole_sample_analysis_fk" INTEGER,
  "begin_depth" DOUBLE,
  "end_depth" DOUBLE,
  "location_specific" TEXT(3),
  "characteristic_modelled" TEXT(3),
  "horizon_code" TEXT(1000),
  CONSTRAINT "fk_investigated_interval_1" FOREIGN KEY ( borehole_sample_analysis_fk ) REFERENCES borehole_sample_analysis ( borehole_sample_analysis_pk )
);
CREATE TABLE "layer_component" (
  "layer_component_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "soil_layer_fk" INTEGER,
  "volume_percentage" INTEGER,
  "depositional_characteristic" TEXT(120),
  "horizon_code" TEXT(120),
  "saturated_permeability" DOUBLE,
  CONSTRAINT "fk_layer_component_1" FOREIGN KEY ( soil_layer_fk ) REFERENCES soil_layer ( soil_layer_pk )
);
CREATE TABLE "litter_layer" (
  "litter_layer_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "descriptive_borehole_log_fk" INTEGER,
  "upper_boundary" DOUBLE,
  "lower_boundary" DOUBLE,
  "horizon_code" TEXT(120),
  "litter_type" TEXT(120),
  "organic_matter_content" DOUBLE,
  CONSTRAINT "fk_litter_layer_1" FOREIGN KEY ( descriptive_borehole_log_fk ) REFERENCES descriptive_borehole_log ( descriptive_borehole_log_pk )
);
CREATE TABLE "nga_properties" (
  "id" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "property" TEXT NOT NULL,
  "value" TEXT,
  UNIQUE (property, value)
);
CREATE TABLE "non_standardised_fraction" (
  "non_standardised_fraction_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "particle_size_distribution_determination_fk" INTEGER,
  "lower_boundary" INTEGER,
  "upper_boundary" INTEGER,
  "proportion" DOUBLE,
  CONSTRAINT "fk_non_standardised_fraction_1" FOREIGN KEY ( particle_size_distribution_determination_fk ) REFERENCES particle_size_distribution_determination ( particle_size_distribution_determination_pk )
);
CREATE TABLE "organic_carbon_content_determination" (
  "organic_carbon_content_determination_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "investigated_interval_fk" INTEGER,
  "determination_procedure" TEXT(120),
  "determination_method" TEXT(120),
  "reporting_limit" DOUBLE,
  "performance_irregularity" TEXT(120),
  "organic_carbon_content" DOUBLE,
  CONSTRAINT "fk_organic_carbon_content_determination_1" FOREIGN KEY ( investigated_interval_fk ) REFERENCES investigated_interval ( investigated_interval_pk )
);
CREATE TABLE "organic_matter_content_determination" (
  "organic_matter_content_determination_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "investigated_interval_fk" INTEGER,
  "determination_procedure" TEXT(120),
  "determination_method" TEXT(120),
  "reporting_limit" DOUBLE,
  "lutum_correction_applied" TEXT(3),
  "free_iron_correction_applied" TEXT(3),
  "organic_matter_content" DOUBLE,
  CONSTRAINT "fk_organic_matter_content_determination_1" FOREIGN KEY ( investigated_interval_fk ) REFERENCES investigated_interval ( investigated_interval_pk )
);
CREATE TABLE "overview_tensiometer_characteristics" (
  "overview_tensiometer_characteristics_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "water_content_and_conductivity_under_decreasing_soil_water_potential_determination_fk" INTEGER,
  "number" INTEGER,
  "length" DOUBLE,
  "diameter" DOUBLE,
  "depth1" DOUBLE,
  "depth2" DOUBLE,
  "depth3" DOUBLE,
  "depth4" DOUBLE,
  CONSTRAINT "fk_overview_tensiometer_characteristics_1" FOREIGN KEY ( water_content_and_conductivity_under_decreasing_soil_water_potential_determination_fk ) REFERENCES water_content_and_conductivity_under_decreasing_soil_water_potential_determination ( water_content_and_conductivity_under_decreasing_soil_water_potential_determination_pk )
);
CREATE TABLE "particle_size_distribution_determination" (
  "particle_size_distribution_determination_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "investigated_interval_fk" INTEGER,
  "determination_procedure" TEXT(120),
  "determination_method" TEXT(120),
  "particle_size_distribution_standardised" TEXT(3),
  "fraction_distribution" TEXT(120),
  "dispersion_method" TEXT(120),
  "performance_irregularity" TEXT(120),
  CONSTRAINT "fk_particle_size_distribution_determination_1" FOREIGN KEY ( investigated_interval_fk ) REFERENCES investigated_interval ( investigated_interval_pk )
);
CREATE TABLE "phdetermination" (
  "phdetermination_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "investigated_interval_fk" INTEGER,
  "determination_procedure" TEXT(120),
  "determination_method" TEXT(120),
  "p_h" DOUBLE,
  CONSTRAINT "fk_phdetermination_1" FOREIGN KEY ( investigated_interval_fk ) REFERENCES investigated_interval ( investigated_interval_pk )
);
CREATE TABLE "phlitter_layer" (
  "phlitter_layer_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "litter_layer_fk" INTEGER,
  "depth" DOUBLE,
  "p_h" DOUBLE,
  CONSTRAINT "fk_phlitter_layer_1" FOREIGN KEY ( litter_layer_fk ) REFERENCES litter_layer ( litter_layer_pk )
);
CREATE TABLE "phsoil_layer" (
  "phsoil_layer_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "soil_layer_fk" INTEGER,
  "depth" DOUBLE,
  "p_h" DOUBLE,
  CONSTRAINT "fk_phsoil_layer_1" FOREIGN KEY ( soil_layer_fk ) REFERENCES soil_layer ( soil_layer_pk )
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
CREATE TABLE "removed_layer" (
  "removed_layer_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "removed_trajectory_fk" INTEGER,
  "upper_boundary" DOUBLE,
  "lower_boundary" DOUBLE,
  "removed_material" TEXT(120),
  CONSTRAINT "fk_removed_layer_1" FOREIGN KEY ( removed_trajectory_fk ) REFERENCES removed_trajectory ( removed_trajectory_pk )
);
CREATE TABLE "removed_trajectory" (
  "removed_trajectory_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "boring_fk" INTEGER,
  "begin_depth" DOUBLE,
  "end_depth" DOUBLE,
  CONSTRAINT "fk_removed_trajectory_1" FOREIGN KEY ( boring_fk ) REFERENCES boring ( boring_pk )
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
CREATE TABLE "shape_hydraulic_conductivity_curve" (
  "shape_hydraulic_conductivity_curve_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "hydraulic_conductivity_characteristic_fk" INTEGER,
  "shapefactor_alpha" DOUBLE,
  "shapefactor_n" DOUBLE,
  "shapefactor_m" DOUBLE,
  "shapefactor_lambda" DOUBLE,
  "weightfactor" DOUBLE,
  CONSTRAINT "fk_shape_hydraulic_conductivity_curve_1" FOREIGN KEY ( hydraulic_conductivity_characteristic_fk ) REFERENCES hydraulic_conductivity_characteristic ( hydraulic_conductivity_characteristic_pk )
);
CREATE TABLE "shape_retention_curve" (
  "shape_retention_curve_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "waterretention_characteristic_fk" INTEGER,
  "shapefactor_alpha" DOUBLE,
  "shapefactor_n" DOUBLE,
  "shapefactor_m" DOUBLE,
  "weightfactor" DOUBLE,
  CONSTRAINT "fk_shape_retention_curve_1" FOREIGN KEY ( waterretention_characteristic_fk ) REFERENCES waterretention_characteristic ( waterretention_characteristic_pk )
);
CREATE TABLE "shrinkage" (
  "shrinkage_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "shrinkage_determination_fk" INTEGER,
  CONSTRAINT "fk_shrinkage_1" FOREIGN KEY ( shrinkage_determination_fk ) REFERENCES shrinkage_determination ( shrinkage_determination_pk )
);
CREATE TABLE "shrinkage_determination" (
  "shrinkage_determination_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "investigated_interval_fk" INTEGER,
  "determination_procedure" TEXT(120),
  "determination_method" TEXT(120),
  "disturbed" TEXT(3),
  "temperature" DOUBLE,
  "material_irregularity" TEXT(1000),
  CONSTRAINT "fk_shrinkage_determination_1" FOREIGN KEY ( investigated_interval_fk ) REFERENCES investigated_interval ( investigated_interval_pk )
);
CREATE TABLE "shrinkage_state" (
  "shrinkage_state_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "shrinkage_fk" INTEGER,
  "mass" DOUBLE,
  "volume" DOUBLE,
  "height" DOUBLE,
  "diameter" DOUBLE,
  CONSTRAINT "fk_shrinkage_state_1" FOREIGN KEY ( shrinkage_fk ) REFERENCES shrinkage ( shrinkage_pk )
);
CREATE TABLE "site_characteristic" (
  "site_characteristic_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "borehole_research_fk" INTEGER,
  "land_use" TEXT(120),
  "drained" TEXT(19),
  "mean_highest_groundwater_table" DOUBLE,
  "mean_lowest_groundwater_table" DOUBLE,
  CONSTRAINT "fk_site_characteristic_1" FOREIGN KEY ( borehole_research_fk ) REFERENCES borehole_research ( borehole_research_pk )
);
CREATE TABLE "soil_classification" (
  "soil_classification_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "borehole_sample_description_fk" INTEGER,
  "code_group" TEXT(120),
  "classification_code" TEXT(200),
  "feature_top" TEXT(120),
  "soil_class" TEXT(120),
  "texture_class" TEXT(120),
  "peat_class" TEXT(120),
  "subsoil_peat" TEXT(120),
  "lower_boundary_peat" DOUBLE,
  "subsoil_duin_vague_soil" TEXT(120),
  "texture_profile" TEXT(120),
  "carbonate_profile" TEXT(120),
  "reworking_class" TEXT(120),
  "groundwater_table_class" TEXT(120),
  "anomalous_groundwater_regime" TEXT(120),
  "feature_site" TEXT(120),
  CONSTRAINT "fk_soil_classification_1" FOREIGN KEY ( borehole_sample_description_fk ) REFERENCES borehole_sample_description ( borehole_sample_description_pk )
);
CREATE TABLE "soil_layer" (
  "soil_layer_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "descriptive_borehole_log_fk" INTEGER,
  "upper_boundary" DOUBLE,
  "lower_boundary" DOUBLE,
  "anthropogenic" TEXT(8),
  "number_of_layer_components" INTEGER,
  CONSTRAINT "fk_soil_layer_1" FOREIGN KEY ( descriptive_borehole_log_fk ) REFERENCES descriptive_borehole_log ( descriptive_borehole_log_pk )
);
CREATE TABLE "soil_type" (
  "soil_type_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "layer_component_fk" INTEGER,
  "standard_soil_name" TEXT(120),
  "soil_type_loam_based" TEXT(3),
  "pedological_soil_name" TEXT(120),
  "organic_matter_class" TEXT(120),
  "sand_median" INTEGER,
  "peat_type" TEXT(120),
  "carbonate_class" TEXT(120),
  "riping_class" TEXT(120),
  "contains_gravel" TEXT(3),
  "gravel_content_class" TEXT(120),
  "contains_shell_matter" TEXT(3),
  "shell_matter_content_class" TEXT(120),
  CONSTRAINT "fk_soil_type_1" FOREIGN KEY ( layer_component_fk ) REFERENCES layer_component ( layer_component_pk )
);
CREATE TABLE sqlite_sequence(name,seq);
CREATE TABLE "standard_distribution_fraction63to2000um" (
  "standard_distribution_fraction63to2000um_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "basic_particle_size_distribution_fk" INTEGER,
  "fraction63to105um" DOUBLE,
  "fraction105to210um" DOUBLE,
  "fraction210to420um" DOUBLE,
  "fraction420to2000um" DOUBLE,
  CONSTRAINT "fk_standard_distribution_fraction63to2000um_1" FOREIGN KEY ( basic_particle_size_distribution_fk ) REFERENCES basic_particle_size_distribution ( basic_particle_size_distribution_pk )
);
CREATE TABLE "standard_distribution_fraction_smaller50um" (
  "standard_distribution_fraction_smaller50um_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "basic_particle_size_distribution_fk" INTEGER,
  "fraction0to2um" DOUBLE,
  "fraction2to16um" DOUBLE,
  "fraction16to50um" DOUBLE,
  CONSTRAINT "fk_standard_distribution_fraction_smaller50um_1" FOREIGN KEY ( basic_particle_size_distribution_fk ) REFERENCES basic_particle_size_distribution ( basic_particle_size_distribution_pk )
);
CREATE TABLE "water_content_and_conductivity_at_specific_soil_water_potential" (
  "water_content_and_conductivity_at_specific_soil_water_potential_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "water_content_and_conductivity_under_decreasing_soil_water_potential_fk" INTEGER,
  "soil_water_potential" DOUBLE,
  "volumetric_water_content" DOUBLE,
  "hydraulic_conductivity" DOUBLE,
  CONSTRAINT "fk_water_content_and_conductivity_at_specific_soil_water_potential_1" FOREIGN KEY ( water_content_and_conductivity_under_decreasing_soil_water_potential_fk ) REFERENCES water_content_and_conductivity_under_decreasing_soil_water_potential ( water_content_and_conductivity_under_decreasing_soil_water_potential_pk )
);
CREATE TABLE "water_content_and_conductivity_under_decreasing_soil_water_potential" (
  "water_content_and_conductivity_under_decreasing_soil_water_potential_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "water_content_and_conductivity_under_decreasing_soil_water_potential_determination_fk" INTEGER,
  CONSTRAINT "fk_water_content_and_conductivity_under_decreasing_soil_water_potential_1" FOREIGN KEY ( water_content_and_conductivity_under_decreasing_soil_water_potential_determination_fk ) REFERENCES water_content_and_conductivity_under_decreasing_soil_water_potential_determination ( water_content_and_conductivity_under_decreasing_soil_water_potential_determination_pk )
);
CREATE TABLE "water_content_and_conductivity_under_decreasing_soil_water_potential_determination" (
  "water_content_and_conductivity_under_decreasing_soil_water_potential_determination_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "investigated_interval_fk" INTEGER,
  "determination_id" TEXT(5),
  "determination_procedure" TEXT(120),
  "determination_method" TEXT(120),
  "vertically_sampled" TEXT(8),
  "ring_diameter" DOUBLE,
  "ring_height" DOUBLE,
  "film_used" TEXT(8),
  "temperature" DOUBLE,
  "relative_humidity" INTEGER,
  "dry_bulk_density" DOUBLE,
  "material_irregularity" TEXT(1000),
  CONSTRAINT "fk_water_content_and_conductivity_under_decreasing_soil_water_potential_determination_1" FOREIGN KEY ( investigated_interval_fk ) REFERENCES investigated_interval ( investigated_interval_pk )
);
CREATE TABLE "waterretention" (
  "waterretention_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "waterretention_determination_stepwise_fk" INTEGER,
  CONSTRAINT "fk_waterretention_1" FOREIGN KEY ( waterretention_determination_stepwise_fk ) REFERENCES waterretention_determination_stepwise ( waterretention_determination_stepwise_pk )
);
CREATE TABLE "waterretention_characteristic" (
  "waterretention_characteristic_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "hydrophysical_characteristics_modelling_fk" INTEGER,
  "volumetric_water_content_at_saturation" DOUBLE,
  "residual_volumetric_water_content" DOUBLE,
  "simple_curve" TEXT(3),
  CONSTRAINT "fk_waterretention_characteristic_1" FOREIGN KEY ( hydrophysical_characteristics_modelling_fk ) REFERENCES hydrophysical_characteristics_modelling ( hydrophysical_characteristics_modelling_pk )
);
CREATE TABLE "waterretention_determination_stepwise" (
  "waterretention_determination_stepwise_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "investigated_interval_fk" INTEGER,
  "determination_id" TEXT(5),
  "determination_procedure" TEXT(120),
  "determination_method" TEXT(120),
  "ring_sample_used" TEXT(3),
  "ring_diameter" DOUBLE,
  "ring_height" DOUBLE,
  "temperature" DOUBLE,
  "relative_humidity" INTEGER,
  "adsorptive" TEXT(3),
  "drying_temperature" TEXT(120),
  "drying_period" TEXT(120),
  "determination_method_volumetric_water_content" TEXT(120),
  "dry_bulk_density" DOUBLE,
  "salt_correction_method" TEXT(120),
  "material_irregularity" TEXT(1000),
  CONSTRAINT "fk_waterretention_determination_stepwise_1" FOREIGN KEY ( investigated_interval_fk ) REFERENCES investigated_interval ( investigated_interval_pk )
);
CREATE TABLE "waterretention_evaporation" (
  "waterretention_evaporation_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "water_content_and_conductivity_under_decreasing_soil_water_potential_determination_fk" INTEGER,
  CONSTRAINT "fk_waterretention_evaporation_1" FOREIGN KEY ( water_content_and_conductivity_under_decreasing_soil_water_potential_determination_fk ) REFERENCES water_content_and_conductivity_under_decreasing_soil_water_potential_determination ( water_content_and_conductivity_under_decreasing_soil_water_potential_determination_pk )
);
CREATE TABLE "waterretention_value" (
  "waterretention_value_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "waterretention_fk" INTEGER,
  "soil_water_potential" DOUBLE,
  "volumetric_water_content" DOUBLE,
  "mass_water_content" DOUBLE,
  CONSTRAINT "fk_waterretention_value_1" FOREIGN KEY ( waterretention_fk ) REFERENCES waterretention ( waterretention_pk )
);
CREATE TABLE "waterretention_value_evaporation" (
  "waterretention_value_evaporation_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "waterretention_evaporation_fk" INTEGER,
  "elapsed_time" INTEGER,
  "soil_water_potential_depth1" DOUBLE,
  "soil_water_potential_depth2" DOUBLE,
  "soil_water_potential_depth3" DOUBLE,
  "soil_water_potential_depth4" DOUBLE,
  "volumetric_water_content" DOUBLE,
  CONSTRAINT "fk_waterretention_value_evaporation_1" FOREIGN KEY ( waterretention_evaporation_fk ) REFERENCES waterretention_evaporation ( waterretention_evaporation_pk )
);
