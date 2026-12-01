CREATE TABLE "basic_particle_size_distribution" (
  "basic_particle_size_distribution_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "particle_size_distribution_determination_fk" INTEGER,
  "fraction_smaller63um" DOUBLE,
  "fraction_larger63um" DOUBLE,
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
  "survey_procedure" TEXT(120),
  "research_report_date" TEXT(10),
  "site_characteristic_determined" TEXT(3),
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
  "description_procedure" TEXT(1000),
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
  "flushing_medium_used" TEXT(19),
  "flushing_additive" TEXT(120),
  "groundwater_level" DOUBLE,
  "sampling_procedure" TEXT(120),
  "final_depth_sampling" DOUBLE,
  "subsurface_contaminated" TEXT(19),
  "borehole_completed" TEXT(19),
  "boring_procedure" TEXT(1000),
  CONSTRAINT "fk_boring_1" FOREIGN KEY ( borehole_research_fk ) REFERENCES borehole_research ( borehole_research_pk )
);
CREATE TABLE "boring_velocity" (
  "boring_velocity_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "boring_fk" INTEGER,
  "elapsed_time" DOUBLE,
  "depth" DOUBLE,
  CONSTRAINT "fk_boring_velocity_1" FOREIGN KEY ( boring_fk ) REFERENCES boring ( boring_pk )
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
  "carbonate_content" DOUBLE,
  "removed_material" TEXT(1000),
  "performance_irregularity" TEXT(1000),
  CONSTRAINT "fk_carbonate_content_determination_1" FOREIGN KEY ( investigated_interval_fk ) REFERENCES investigated_interval ( investigated_interval_pk )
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
CREATE TABLE "consistency_limits_determination" (
  "consistency_limits_determination_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "investigated_interval_fk" INTEGER,
  "determination_procedure" TEXT(120),
  "determination_method" TEXT(120),
  "fraction_larger500um" DOUBLE,
  "used_medium" TEXT(120),
  "conus_type" TEXT(120),
  "liquid_limit" DOUBLE,
  "plastic_limit" DOUBLE,
  "plasticity_index" DOUBLE,
  "performance_irregularity" TEXT(1000),
  CONSTRAINT "fk_consistency_limits_determination_1" FOREIGN KEY ( investigated_interval_fk ) REFERENCES investigated_interval ( investigated_interval_pk )
);
CREATE TABLE "consolidation_stage_at_horizontal_deformation" (
  "consolidation_stage_at_horizontal_deformation_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "shear_stress_change_during_horizontal_deformation_determination_fk" INTEGER,
  "pedestal_fixed" TEXT(3),
  CONSTRAINT "fk_consolidation_stage_at_horizontal_deformation_1" FOREIGN KEY ( shear_stress_change_during_horizontal_deformation_determination_fk ) REFERENCES shear_stress_change_during_horizontal_deformation_determination ( shear_stress_change_during_horizontal_deformation_determination_pk )
);
CREATE TABLE "consolidation_stage_at_loading" (
  "consolidation_stage_at_loading_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "shear_stress_change_during_loading_determination_fk" INTEGER,
  "drainage_two_sided" TEXT(3),
  "consolidation_method" TEXT(120),
  "vertical_consolidation_stress" DOUBLE,
  "horizontal_consolidation_stress" DOUBLE,
  "vertical_strain" DOUBLE,
  "lateral_earth_pressure_coefficient" DOUBLE,
  CONSTRAINT "fk_consolidation_stage_at_loading_1" FOREIGN KEY ( shear_stress_change_during_loading_determination_fk ) REFERENCES shear_stress_change_during_loading_determination ( shear_stress_change_during_loading_determination_pk )
);
CREATE TABLE "consolidation_step" (
  "consolidation_step_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "consolidation_stage_at_horizontal_deformation_fk" INTEGER,
  "step_number" INTEGER,
  "vertical_stress" DOUBLE,
  CONSTRAINT "fk_consolidation_step_1" FOREIGN KEY ( consolidation_stage_at_horizontal_deformation_fk ) REFERENCES consolidation_stage_at_horizontal_deformation ( consolidation_stage_at_horizontal_deformation_pk )
);
CREATE TABLE "contaminated_interval" (
  "contaminated_interval_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "boring_fk" INTEGER,
  "begin_depth" DOUBLE,
  "end_depth" DOUBLE,
  CONSTRAINT "fk_contaminated_interval_1" FOREIGN KEY ( boring_fk ) REFERENCES boring ( boring_pk )
);
CREATE TABLE "core_recovery" (
  "core_recovery_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "sampled_interval_fk" INTEGER,
  "total_core_recovery" INTEGER,
  "solid_core_recovery" INTEGER,
  "rock_quality_designation" INTEGER,
  "field_determined" TEXT(3),
  CONSTRAINT "fk_core_recovery_1" FOREIGN KEY ( sampled_interval_fk ) REFERENCES sampled_interval ( sampled_interval_pk )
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
  "continuously_sampled" TEXT(19),
  "description_location" TEXT(120),
  "described_material" TEXT(120),
  "sample_moistness" TEXT(120),
  "borehole_log_checked" TEXT(3),
  "mean_highest_groundwater_level" DOUBLE,
  "mean_lowest_groundwater_level" DOUBLE,
  CONSTRAINT "fk_descriptive_borehole_log_1" FOREIGN KEY ( borehole_sample_description_fk ) REFERENCES borehole_sample_description ( borehole_sample_description_pk )
);
CREATE TABLE "detailed_distribution_fraction_larger63um" (
  "detailed_distribution_fraction_larger63um_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "basic_particle_size_distribution_fk" INTEGER,
  "fraction63to90um" DOUBLE,
  "fraction63to75um" DOUBLE,
  "fraction75to90um" DOUBLE,
  "fraction90to125um" DOUBLE,
  "fraction90to106um" DOUBLE,
  "fraction106to125um" DOUBLE,
  "fraction125to180um" DOUBLE,
  "fraction125to150um" DOUBLE,
  "fraction150to180um" DOUBLE,
  "fraction180to250um" DOUBLE,
  "fraction180to212um" DOUBLE,
  "fraction212to250um" DOUBLE,
  "fraction250to355um" DOUBLE,
  "fraction355to500um" DOUBLE,
  "fraction500to710um" DOUBLE,
  "fraction710to1000um" DOUBLE,
  "fraction1000to1400um" DOUBLE,
  "fraction1400umto2mm" DOUBLE,
  "fraction2to4mm" DOUBLE,
  "fraction4to8mm" DOUBLE,
  "fraction4to5_6mm" DOUBLE,
  "fraction5_6to8mm" DOUBLE,
  "fraction8to16mm" DOUBLE,
  "fraction8to11_2mm" DOUBLE,
  "fraction11_2to16mm" DOUBLE,
  "fraction16to31_5mm" DOUBLE,
  "fraction31_5to63mm" DOUBLE,
  "fraction_larger63mm" DOUBLE,
  "fraction16to20mm" DOUBLE,
  "fraction20to315mm" DOUBLE,
  CONSTRAINT "fk_detailed_distribution_fraction_larger63um_1" FOREIGN KEY ( basic_particle_size_distribution_fk ) REFERENCES basic_particle_size_distribution ( basic_particle_size_distribution_pk )
);
CREATE TABLE "detailed_distribution_fraction_smaller63um" (
  "detailed_distribution_fraction_smaller63um_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "basic_particle_size_distribution_fk" INTEGER,
  "fraction0to2um" DOUBLE,
  "fraction2to4um" DOUBLE,
  "fraction4to8um" DOUBLE,
  "fraction8to16um" DOUBLE,
  "fraction16to32um" DOUBLE,
  "fraction32to50um" DOUBLE,
  "fraction50to63um" DOUBLE,
  CONSTRAINT "fk_detailed_distribution_fraction_smaller63um_1" FOREIGN KEY ( basic_particle_size_distribution_fk ) REFERENCES basic_particle_size_distribution ( basic_particle_size_distribution_pk )
);
CREATE TABLE "determination_result" (
  "determination_result_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "water_content_determination_fk" INTEGER,
  "water_content" DOUBLE,
  "drying_temperature" TEXT(120),
  "drying_period" TEXT(120),
  "salt_correction_method" TEXT(120),
  CONSTRAINT "fk_determination_result_1" FOREIGN KEY ( water_content_determination_fk ) REFERENCES water_content_determination ( water_content_determination_pk )
);
CREATE TABLE "determination_step" (
  "determination_step_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "settlement_characteristics_determination_fk" INTEGER,
  "step_number" INTEGER,
  "wet_performed" TEXT(3),
  "swell_observed" TEXT(3),
  "strain_point24hours" DOUBLE,
  "step_type" TEXT(120),
  "vertical_stress" DOUBLE,
  "deformation_rate" DOUBLE,
  CONSTRAINT "fk_determination_step_1" FOREIGN KEY ( settlement_characteristics_determination_fk ) REFERENCES settlement_characteristics_determination ( settlement_characteristics_determination_pk )
);
CREATE TABLE "drainage_strip_correction" (
  "drainage_strip_correction_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "shear_stress_change_during_loading_determination_fk" INTEGER,
  "correction_method" TEXT(120),
  "orientation" TEXT(120),
  "coverage" TEXT(120),
  CONSTRAINT "fk_drainage_strip_correction_1" FOREIGN KEY ( shear_stress_change_during_loading_determination_fk ) REFERENCES shear_stress_change_during_loading_determination ( shear_stress_change_during_loading_determination_pk )
);
CREATE TABLE "excavated_layer" (
  "excavated_layer_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "boring_fk" INTEGER,
  "upper_boundary" DOUBLE,
  "lower_boundary" DOUBLE,
  "excavated_material" TEXT(120),
  CONSTRAINT "fk_excavated_layer_1" FOREIGN KEY ( boring_fk ) REFERENCES boring ( boring_pk )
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
CREATE TABLE "grainshape" (
  "grainshape_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "soil_fk" INTEGER,
  "size_fraction" TEXT(120),
  "angularity" TEXT(120),
  "sphericity" TEXT(120),
  "roughness" TEXT(120),
  CONSTRAINT "fk_grainshape_1" FOREIGN KEY ( soil_fk ) REFERENCES soil ( soil_pk )
);
CREATE TABLE "height_after_specific_consolidation_time" (
  "height_after_specific_consolidation_time_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "height_change_during_consolidation_fk" INTEGER,
  "elapsed_time" DOUBLE,
  "vertical_strain" DOUBLE,
  CONSTRAINT "fk_height_after_specific_consolidation_time_1" FOREIGN KEY ( height_change_during_consolidation_fk ) REFERENCES height_change_during_consolidation ( height_change_during_consolidation_pk )
);
CREATE TABLE "height_at_specific_state" (
  "height_at_specific_state_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "height_change_during_settlement_fk" INTEGER,
  "elapsed_time" DOUBLE,
  "vertical_strain" DOUBLE,
  CONSTRAINT "fk_height_at_specific_state_1" FOREIGN KEY ( height_change_during_settlement_fk ) REFERENCES height_change_during_settlement ( height_change_during_settlement_pk )
);
CREATE TABLE "height_change_during_consolidation" (
  "height_change_during_consolidation_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "consolidation_step_fk" INTEGER,
  CONSTRAINT "fk_height_change_during_consolidation_1" FOREIGN KEY ( consolidation_step_fk ) REFERENCES consolidation_step ( consolidation_step_pk )
);
CREATE TABLE "height_change_during_settlement" (
  "height_change_during_settlement_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "determination_step_fk" INTEGER,
  CONSTRAINT "fk_height_change_during_settlement_1" FOREIGN KEY ( determination_step_fk ) REFERENCES determination_step ( determination_step_pk )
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
  "sample_quality" TEXT(120),
  "analysis_type" TEXT(120),
  "water_content_determined" TEXT(3),
  "organic_matter_content_determined" TEXT(3),
  "carbonate_content_determined" TEXT(3),
  "volumetric_mass_density_determined" TEXT(3),
  "volumetric_mass_density_solids_determined" TEXT(3),
  "described" TEXT(3),
  CONSTRAINT "fk_investigated_interval_1" FOREIGN KEY ( borehole_sample_analysis_fk ) REFERENCES borehole_sample_analysis ( borehole_sample_analysis_pk )
);
CREATE TABLE "investigated_material" (
  "investigated_material_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "investigated_interval_fk" INTEGER,
  "special_material" TEXT(120),
  "geotechnical_soil_name" TEXT(120),
  "colour" TEXT(120),
  "carbonate_content_class" TEXT(120),
  "organic_matter_content_class" TEXT(120),
  "gravel_median_class" TEXT(120),
  "sand_median_class" TEXT(120),
  "tertiary_constituent" TEXT(1000),
  CONSTRAINT "fk_investigated_material_1" FOREIGN KEY ( investigated_interval_fk ) REFERENCES investigated_interval ( investigated_interval_pk )
);
CREATE TABLE "layer" (
  "layer_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "descriptive_borehole_log_fk" INTEGER,
  "upper_boundary" DOUBLE,
  "upper_boundary_determination" TEXT(120),
  "lower_boundary" DOUBLE,
  "lower_boundary_determination" TEXT(120),
  "anthropogenic" TEXT(19),
  "activity_type" TEXT(120),
  "special_material" TEXT(120),
  "slant" TEXT(3),
  "internal_structure_intact" TEXT(3),
  "bedded" TEXT(3),
  "composite_layer" TEXT(3),
  "bedding" TEXT(120),
  CONSTRAINT "fk_layer_1" FOREIGN KEY ( descriptive_borehole_log_fk ) REFERENCES descriptive_borehole_log ( descriptive_borehole_log_pk )
);
CREATE TABLE "load_stage" (
  "load_stage_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "shear_stress_change_during_loading_determination_fk" INTEGER,
  "deformation_rate" DOUBLE,
  "specimen_shape" TEXT(120),
  CONSTRAINT "fk_load_stage_1" FOREIGN KEY ( shear_stress_change_during_loading_determination_fk ) REFERENCES shear_stress_change_during_loading_determination ( shear_stress_change_during_loading_determination_pk )
);
CREATE TABLE "made_specimen_for_horizontal_deformation" (
  "made_specimen_for_horizontal_deformation_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "shear_stress_change_during_horizontal_deformation_determination_fk" INTEGER,
  "making_method" TEXT(120),
  "water_content" DOUBLE,
  "volumetric_mass_density" DOUBLE,
  CONSTRAINT "fk_made_specimen_for_horizontal_deformation_1" FOREIGN KEY ( shear_stress_change_during_horizontal_deformation_determination_fk ) REFERENCES shear_stress_change_during_horizontal_deformation_determination ( shear_stress_change_during_horizontal_deformation_determination_pk )
);
CREATE TABLE "made_specimen_for_loading" (
  "made_specimen_for_loading_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "shear_stress_change_during_loading_determination_fk" INTEGER,
  "making_method" TEXT(120),
  "water_content" DOUBLE,
  "volumetric_mass_density" DOUBLE,
  "dry_volumetric_mass_density" DOUBLE,
  CONSTRAINT "fk_made_specimen_for_loading_1" FOREIGN KEY ( shear_stress_change_during_loading_determination_fk ) REFERENCES shear_stress_change_during_loading_determination ( shear_stress_change_during_loading_determination_pk )
);
CREATE TABLE "maximum_undrained_shear_strength_determination" (
  "maximum_undrained_shear_strength_determination_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "investigated_interval_fk" INTEGER,
  "determination_procedure" TEXT(120),
  "determination_method" TEXT(120),
  "determination_diameter" TEXT(120),
  "vertically_determined" TEXT(3),
  "sample_moistness" TEXT(120),
  "maximum_undrained_shear_strength" DOUBLE,
  "highest_maximum_undrained_shear_strength" DOUBLE,
  "lowest_maximum_undrained_shear_strength" DOUBLE,
  CONSTRAINT "fk_maximum_undrained_shear_strength_determination_1" FOREIGN KEY ( investigated_interval_fk ) REFERENCES investigated_interval ( investigated_interval_pk )
);
CREATE TABLE "membrane_correction" (
  "membrane_correction_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "shear_stress_change_during_loading_determination_fk" INTEGER,
  "correction_method" TEXT(120),
  "thickness" DOUBLE,
  "stiffness_class" TEXT(120),
  CONSTRAINT "fk_membrane_correction_1" FOREIGN KEY ( shear_stress_change_during_loading_determination_fk ) REFERENCES shear_stress_change_during_loading_determination ( shear_stress_change_during_loading_determination_pk )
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
CREATE TABLE "organic_matter_content_determination" (
  "organic_matter_content_determination_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "investigated_interval_fk" INTEGER,
  "determination_procedure" TEXT(120),
  "determination_method" TEXT(120),
  "lutum_correction_applied" TEXT(3),
  "organic_matter_content" DOUBLE,
  "removed_material" TEXT(1000),
  "performance_irregularity" TEXT(1000),
  CONSTRAINT "fk_organic_matter_content_determination_1" FOREIGN KEY ( investigated_interval_fk ) REFERENCES investigated_interval ( investigated_interval_pk )
);
CREATE TABLE "particle_size_distribution_determination" (
  "particle_size_distribution_determination_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "investigated_interval_fk" INTEGER,
  "determination_procedure" TEXT(120),
  "determination_method" TEXT(120),
  "fraction_distribution" TEXT(120),
  "dispersion_method" TEXT(120),
  "equivalent_mass_determination_method" TEXT(120),
  "equivalent_mass" DOUBLE,
  "used_optical_model" TEXT(120),
  "removed_material" TEXT(1000),
  "material_irregularity" TEXT(1000),
  "performance_irregularity" TEXT(1000),
  CONSTRAINT "fk_particle_size_distribution_determination_1" FOREIGN KEY ( investigated_interval_fk ) REFERENCES investigated_interval ( investigated_interval_pk )
);
CREATE TABLE "plasticity_at_specific_water_content" (
  "plasticity_at_specific_water_content_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "consistency_limits_determination_fk" INTEGER,
  "water_content" DOUBLE,
  "penetration_depth" DOUBLE,
  "number_of_falls" INTEGER,
  CONSTRAINT "fk_plasticity_at_specific_water_content_1" FOREIGN KEY ( consistency_limits_determination_fk ) REFERENCES consistency_limits_determination ( consistency_limits_determination_pk )
);
CREATE TABLE "post_sedimentary_discontinuity" (
  "post_sedimentary_discontinuity_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "descriptive_borehole_log_fk" INTEGER,
  "begin_depth" DOUBLE,
  "end_depth" DOUBLE,
  "in_rock" TEXT(3),
  "discontinuity_type" TEXT(120),
  "composite_discontinuity" TEXT(3),
  "spacing" INTEGER,
  "smooth" TEXT(3),
  "aperture_class" TEXT(120),
  "infill_material" TEXT(120),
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
CREATE TABLE "rock" (
  "rock_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "layer_fk" INTEGER,
  "rock_type" TEXT(120),
  "cement_type" TEXT(120),
  "colour" TEXT(120),
  "interbedding" TEXT(120),
  "carbonate_content_class" TEXT(120),
  "cross_bedding" TEXT(3),
  "graded_bedding" TEXT(3),
  "voids_present" TEXT(3),
  "void_distribution" TEXT(120),
  "stability" TEXT(120),
  "strength_class" TEXT(120),
  "weathered" TEXT(3),
  "tertiary_rock_constituent" TEXT(1000),
  "dispersed_inhomogeneity" TEXT(1000),
  CONSTRAINT "fk_rock_1" FOREIGN KEY ( layer_fk ) REFERENCES layer ( layer_pk )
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
  "cutting_shoe_outside_diameter" INTEGER,
  "taper_angle" INTEGER,
  "sample_container_length" DOUBLE,
  "cutting_shoe_inside_diameter" INTEGER,
  "stocking_used" TEXT(3),
  "right_angled_cutting_shoe" TEXT(3),
  "lubrication_fluid_used" TEXT(3),
  "core_catcher_present" TEXT(3),
  "piston_present" TEXT(3),
  CONSTRAINT "fk_sampler_1" FOREIGN KEY ( sampled_interval_fk ) REFERENCES sampled_interval ( sampled_interval_pk )
);
CREATE TABLE "saturated_permeability_at_specific_density" (
  "saturated_permeability_at_specific_density_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "saturated_permeability_determination_fk" INTEGER,
  "dry_volumetric_mass_density" DOUBLE,
  "saturated_permeability" DOUBLE,
  CONSTRAINT "fk_saturated_permeability_at_specific_density_1" FOREIGN KEY ( saturated_permeability_determination_fk ) REFERENCES saturated_permeability_determination ( saturated_permeability_determination_pk )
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
  "specimen_made" TEXT(3),
  "making_method" TEXT(120),
  "saturated_with_co2" TEXT(3),
  "vertically_determined" TEXT(3),
  "porous_disc_wet" TEXT(3),
  "ring_water_repellent" TEXT(3),
  "current_downwards" TEXT(3),
  "used_medium" TEXT(120),
  "water_degassed" TEXT(3),
  "temperature" DOUBLE,
  "swell_observed" TEXT(3),
  "maximum_gradient" DOUBLE,
  "water_content_afterwards" DOUBLE,
  "performance_irregularity" TEXT(1000),
  "material_irregularity" TEXT(1000),
  CONSTRAINT "fk_saturated_permeability_determination_1" FOREIGN KEY ( investigated_interval_fk ) REFERENCES investigated_interval ( investigated_interval_pk )
);
CREATE TABLE "saturation_stage_at_compression" (
  "saturation_stage_at_compression_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "settlement_characteristics_determination_fk" INTEGER,
  "porous_disc_wet" TEXT(3),
  "used_medium" TEXT(120),
  "back_pressure" DOUBLE,
  "constant_height" TEXT(3),
  "specimen_height_afterwards" DOUBLE,
  "disturbance_induced" TEXT(3),
  "maximum_stress_difference" DOUBLE,
  "maximum_strain" DOUBLE,
  CONSTRAINT "fk_saturation_stage_at_compression_1" FOREIGN KEY ( settlement_characteristics_determination_fk ) REFERENCES settlement_characteristics_determination ( settlement_characteristics_determination_pk )
);
CREATE TABLE "saturation_stage_at_loading" (
  "saturation_stage_at_loading_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "shear_stress_change_during_loading_determination_fk" INTEGER,
  "porous_disc_wet" TEXT(3),
  "porous_disc_rough" TEXT(3),
  "used_medium" TEXT(120),
  "constant_height" TEXT(3),
  "cell_pressure_automatically_controlled" TEXT(3),
  "back_pressure" DOUBLE,
  "effective_pressure" DOUBLE,
  "skempton_bcoefficient" DOUBLE,
  "disturbance_induced" TEXT(3),
  "vertical_strain" DOUBLE,
  "stress_difference" DOUBLE,
  CONSTRAINT "fk_saturation_stage_at_loading_1" FOREIGN KEY ( shear_stress_change_during_loading_determination_fk ) REFERENCES shear_stress_change_during_loading_determination ( shear_stress_change_during_loading_determination_pk )
);
CREATE TABLE "settlement_characteristics_determination" (
  "settlement_characteristics_determination_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "investigated_interval_fk" INTEGER,
  "determination_procedure" TEXT(120),
  "determination_method" TEXT(120),
  "ring_diameter" DOUBLE,
  "sample_moistness" TEXT(120),
  "filter_paper_used" TEXT(3),
  "temperature" DOUBLE,
  "wall_friction_correction_method" TEXT(120),
  "apparatus_deformation_applied" TEXT(3),
  "bearing_friction_correction_applied" TEXT(3),
  "irregular_result" TEXT(3),
  "performance_irregularity" TEXT(1000),
  "material_irregularity" TEXT(1000),
  CONSTRAINT "fk_settlement_characteristics_determination_1" FOREIGN KEY ( investigated_interval_fk ) REFERENCES investigated_interval ( investigated_interval_pk )
);
CREATE TABLE "shear_stage" (
  "shear_stage_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "shear_stress_change_during_horizontal_deformation_determination_fk" INTEGER,
  "deformation_rate" DOUBLE,
  "active_height_control" TEXT(3),
  CONSTRAINT "fk_shear_stage_1" FOREIGN KEY ( shear_stress_change_during_horizontal_deformation_determination_fk ) REFERENCES shear_stress_change_during_horizontal_deformation_determination ( shear_stress_change_during_horizontal_deformation_determination_pk )
);
CREATE TABLE "shear_stress_at_specific_deformation" (
  "shear_stress_at_specific_deformation_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "shear_stress_change_during_horizontal_deformation_fk" INTEGER,
  "elapsed_time" DOUBLE,
  "shear_strain" DOUBLE,
  "shear_stress" DOUBLE,
  "vertical_stress" DOUBLE,
  CONSTRAINT "fk_shear_stress_at_specific_deformation_1" FOREIGN KEY ( shear_stress_change_during_horizontal_deformation_fk ) REFERENCES shear_stress_change_during_horizontal_deformation ( shear_stress_change_during_horizontal_deformation_pk )
);
CREATE TABLE "shear_stress_at_specific_load" (
  "shear_stress_at_specific_load_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "shear_stress_change_during_loading_fk" INTEGER,
  "elapsed_time" DOUBLE,
  "vertical_strain" DOUBLE,
  "vertical_stress" DOUBLE,
  "shear_stress" DOUBLE,
  "volumetric_change" DOUBLE,
  "pore_water_pressure_difference" DOUBLE,
  CONSTRAINT "fk_shear_stress_at_specific_load_1" FOREIGN KEY ( shear_stress_change_during_loading_fk ) REFERENCES shear_stress_change_during_loading ( shear_stress_change_during_loading_pk )
);
CREATE TABLE "shear_stress_change_during_horizontal_deformation" (
  "shear_stress_change_during_horizontal_deformation_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "shear_stage_fk" INTEGER,
  CONSTRAINT "fk_shear_stress_change_during_horizontal_deformation_1" FOREIGN KEY ( shear_stage_fk ) REFERENCES shear_stage ( shear_stage_pk )
);
CREATE TABLE "shear_stress_change_during_horizontal_deformation_determination" (
  "shear_stress_change_during_horizontal_deformation_determination_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "investigated_interval_fk" INTEGER,
  "determination_procedure" TEXT(120),
  "determination_method" TEXT(120),
  "specimen_disturbed" TEXT(3),
  "sample_moistness" TEXT(120),
  "specimen_water_saturated" TEXT(3),
  "porous_disc_wet" TEXT(3),
  "drained" TEXT(3),
  "lateral_support" TEXT(120),
  "begin_diameter" DOUBLE,
  "begin_height" DOUBLE,
  "stop_criterion" TEXT(120),
  "membrane_correction_applied" TEXT(3),
  "apparatus_deformation_applied" TEXT(3),
  "bearing_friction_correction_applied" TEXT(3),
  "performance_irregularity" TEXT(1000),
  "material_irregularity" TEXT(1000),
  CONSTRAINT "fk_shear_stress_change_during_horizontal_deformation_determination_1" FOREIGN KEY ( investigated_interval_fk ) REFERENCES investigated_interval ( investigated_interval_pk )
);
CREATE TABLE "shear_stress_change_during_loading" (
  "shear_stress_change_during_loading_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "load_stage_fk" INTEGER,
  CONSTRAINT "fk_shear_stress_change_during_loading_1" FOREIGN KEY ( load_stage_fk ) REFERENCES load_stage ( load_stage_pk )
);
CREATE TABLE "shear_stress_change_during_loading_determination" (
  "shear_stress_change_during_loading_determination_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "investigated_interval_fk" INTEGER,
  "determination_procedure" TEXT(120),
  "determination_method" TEXT(120),
  "specimen_disturbed" TEXT(3),
  "specimen_trimmed" TEXT(3),
  "sample_moistness" TEXT(120),
  "begin_diameter" DOUBLE,
  "begin_height" DOUBLE,
  "top_cap_tiltable" TEXT(3),
  "filter_paper_used" TEXT(3),
  "drainage_strips_used" TEXT(3),
  "membrane_saturated_before" TEXT(3),
  "apparatus_deformation_applied" TEXT(3),
  "cell_deformation_applied" TEXT(3),
  "stop_criterion" TEXT(120),
  "performance_irregularity" TEXT(1000),
  "material_irregularity" TEXT(1000),
  CONSTRAINT "fk_shear_stress_change_during_loading_determination_1" FOREIGN KEY ( investigated_interval_fk ) REFERENCES investigated_interval ( investigated_interval_pk )
);
CREATE TABLE "site_characteristic" (
  "site_characteristic_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "borehole_research_fk" INTEGER,
  "soil_use" TEXT(120),
  "position_on_ground_body" TEXT(120),
  "temporary_change" TEXT(120),
  CONSTRAINT "fk_site_characteristic_1" FOREIGN KEY ( borehole_research_fk ) REFERENCES borehole_research ( borehole_research_pk )
);
CREATE TABLE "soil" (
  "soil_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "layer_fk" INTEGER,
  "geotechnical_soil_name" TEXT(120),
  "soil_name_nen5104" TEXT(120),
  "gravel_content_class_nen5104" TEXT(120),
  "organic_matter_content_class_nen5104" TEXT(120),
  "colour" TEXT(120),
  "mottled" TEXT(3),
  "interbedding" TEXT(120),
  "carbonate_content_class" TEXT(120),
  "organic_matter_content_class" TEXT(120),
  "cross_bedding" TEXT(3),
  "graded_bedding" TEXT(3),
  "mixed" TEXT(3),
  "mixing_type" TEXT(120),
  "gravel_median_class" TEXT(120),
  "fine_gravel_content_class" TEXT(120),
  "medium_coarse_gravel_content_class" TEXT(120),
  "very_coarse_gravel_content_class" TEXT(120),
  "sand_median_class" TEXT(120),
  "sand_sorting_nen5104" TEXT(120),
  "peat_type" TEXT(120),
  "organic_soil_texture" TEXT(120),
  "fine_soil_consistency" TEXT(120),
  "organic_soil_consistency" TEXT(120),
  "peat_tensile_strength" TEXT(120),
  "geotechnical_depositional_characteristic" TEXT(120),
  "depositional_age" TEXT(120),
  "tertiary_constituent" TEXT(1000),
  "dispersed_inhomogeneity" TEXT(1000),
  CONSTRAINT "fk_soil_1" FOREIGN KEY ( layer_fk ) REFERENCES layer ( layer_pk )
);
CREATE TABLE sqlite_sequence(name,seq);
CREATE TABLE sqlite_stat1(tbl,idx,stat);
CREATE TABLE sqlite_stat4(tbl,idx,neq,nlt,ndlt,sample);
CREATE TABLE "standard_distribution_fraction_larger63um" (
  "standard_distribution_fraction_larger63um_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "basic_particle_size_distribution_fk" INTEGER,
  "fraction63to90um" DOUBLE,
  "fraction90to125um" DOUBLE,
  "fraction125to180um" DOUBLE,
  "fraction180to250um" DOUBLE,
  "fraction250to355um" DOUBLE,
  "fraction355to500um" DOUBLE,
  "fraction500to710um" DOUBLE,
  "fraction710to1000um" DOUBLE,
  "fraction1000to1400um" DOUBLE,
  "fraction1400umto2mm" DOUBLE,
  "fraction2to4mm" DOUBLE,
  "fraction4to8mm" DOUBLE,
  "fraction8to16mm" DOUBLE,
  "fraction16to31_5mm" DOUBLE,
  "fraction31_5to63mm" DOUBLE,
  "fraction_larger63mm" DOUBLE,
  CONSTRAINT "fk_standard_distribution_fraction_larger63um_1" FOREIGN KEY ( basic_particle_size_distribution_fk ) REFERENCES basic_particle_size_distribution ( basic_particle_size_distribution_pk )
);
CREATE TABLE "standard_distribution_fraction_smaller63um" (
  "standard_distribution_fraction_smaller63um_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "basic_particle_size_distribution_fk" INTEGER,
  "fraction0to2um" DOUBLE,
  "fraction2to32um" DOUBLE,
  "fraction32to50um" DOUBLE,
  "fraction50to63um" DOUBLE,
  CONSTRAINT "fk_standard_distribution_fraction_smaller63um_1" FOREIGN KEY ( basic_particle_size_distribution_fk ) REFERENCES basic_particle_size_distribution ( basic_particle_size_distribution_pk )
);
CREATE TABLE "stress_at_specific_settlement" (
  "stress_at_specific_settlement_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "stress_change_during_settlement_fk" INTEGER,
  "elapsed_time" DOUBLE,
  "vertical_strain" DOUBLE,
  "excess_pore_water_pressure" DOUBLE,
  "vertical_effective_stress" DOUBLE,
  "horizontal_effective_stress" DOUBLE,
  CONSTRAINT "fk_stress_at_specific_settlement_1" FOREIGN KEY ( stress_change_during_settlement_fk ) REFERENCES stress_change_during_settlement ( stress_change_during_settlement_pk )
);
CREATE TABLE "stress_change_during_settlement" (
  "stress_change_during_settlement_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "determination_step_fk" INTEGER,
  CONSTRAINT "fk_stress_change_during_settlement_1" FOREIGN KEY ( determination_step_fk ) REFERENCES determination_step ( determination_step_pk )
);
CREATE TABLE "volume_at_specific_consolidation" (
  "volume_at_specific_consolidation_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "volume_change_during_consolidation_fk" INTEGER,
  "elapsed_time" DOUBLE,
  "volumetric_change" DOUBLE,
  "vertical_stress" DOUBLE,
  "horizontal_stress" DOUBLE,
  CONSTRAINT "fk_volume_at_specific_consolidation_1" FOREIGN KEY ( volume_change_during_consolidation_fk ) REFERENCES volume_change_during_consolidation ( volume_change_during_consolidation_pk )
);
CREATE TABLE "volume_change_during_consolidation" (
  "volume_change_during_consolidation_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "consolidation_stage_at_loading_fk" INTEGER,
  CONSTRAINT "fk_volume_change_during_consolidation_1" FOREIGN KEY ( consolidation_stage_at_loading_fk ) REFERENCES consolidation_stage_at_loading ( consolidation_stage_at_loading_pk )
);
CREATE TABLE "volumetric_mass_density_determination" (
  "volumetric_mass_density_determination_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "investigated_interval_fk" INTEGER,
  "determination_procedure" TEXT(120),
  "determination_method" TEXT(120),
  "sample_moistness" TEXT(120),
  "volumetric_mass_density" DOUBLE,
  "performance_irregularity" TEXT(1000),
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
  CONSTRAINT "fk_volumetric_mass_density_solids_determination_1" FOREIGN KEY ( investigated_interval_fk ) REFERENCES investigated_interval ( investigated_interval_pk )
);
CREATE TABLE "water_content_determination" (
  "water_content_determination_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "investigated_interval_fk" INTEGER,
  "determination_procedure" TEXT(120),
  "determination_method" TEXT(120),
  "sample_moistness" TEXT(120),
  "removed_material" TEXT(1000),
  "performance_irregularity" TEXT(1000),
  CONSTRAINT "fk_water_content_determination_1" FOREIGN KEY ( investigated_interval_fk ) REFERENCES investigated_interval ( investigated_interval_pk )
);
CREATE TABLE "weathering_degree" (
  "weathering_degree_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "rock_fk" INTEGER,
  "discolouration" TEXT(120),
  "disintegration" TEXT(120),
  "decomposition" TEXT(120),
  CONSTRAINT "fk_weathering_degree_1" FOREIGN KEY ( rock_fk ) REFERENCES rock ( rock_pk )
);
