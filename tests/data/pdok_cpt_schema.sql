CREATE TABLE "additional_investigation" (
  "additional_investigation_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "geotechnical_cpt_survey_fk" INTEGER,
  "investigation_date" TEXT(10),
  "conditions" TEXT(200),
  "surface_description" TEXT(200),
  "groundwater_level" DOUBLE,
  CONSTRAINT "fk_additional_investigation_1" FOREIGN KEY ( geotechnical_cpt_survey_fk ) REFERENCES geotechnical_cpt_survey ( geotechnical_cpt_survey_pk )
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
CREATE TABLE "cone_penetration_test" (
  "cone_penetration_test_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "cone_penetrometer_survey_fk" INTEGER,
  "start_time" TEXT(25),
  CONSTRAINT "fk_cone_penetration_test_1" FOREIGN KEY ( cone_penetrometer_survey_fk ) REFERENCES cone_penetrometer_survey ( cone_penetrometer_survey_pk )
);
CREATE TABLE "cone_penetration_test_result" (
  "cone_penetration_test_result_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "cone_penetration_test_fk" INTEGER,
  "penetration_length" DOUBLE,
  "depth" DOUBLE,
  "elapsed_time" DOUBLE,
  "cone_resistance" DOUBLE,
  "corrected_cone_resistance" DOUBLE,
  "net_cone_resistance" DOUBLE,
  "magnetic_field_strength_x" INTEGER,
  "magnetic_field_strength_y" INTEGER,
  "magnetic_field_strength_z" INTEGER,
  "magnetic_field_strength_total" INTEGER,
  "electrical_conductivity" DOUBLE,
  "inclination_ew" INTEGER,
  "inclination_ns" INTEGER,
  "inclination_x" INTEGER,
  "inclination_y" INTEGER,
  "inclination_resultant" INTEGER,
  "magnetic_inclination" INTEGER,
  "magnetic_declination" INTEGER,
  "local_friction" DOUBLE,
  "pore_ratio" DOUBLE,
  "temperature" DOUBLE,
  "pore_pressure_u1" DOUBLE,
  "pore_pressure_u2" DOUBLE,
  "pore_pressure_u3" DOUBLE,
  "friction_ratio" DOUBLE,
  CONSTRAINT "fk_cone_penetration_test_result_1" FOREIGN KEY ( cone_penetration_test_fk ) REFERENCES cone_penetration_test ( cone_penetration_test_pk )
);
CREATE TABLE "cone_penetrometer" (
  "cone_penetrometer_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "cone_penetrometer_survey_fk" INTEGER,
  "description" TEXT(200),
  "cone_penetrometer_type" TEXT(200),
  "cone_surface_area" INTEGER,
  "cone_diameter" INTEGER,
  "cone_surface_quotient" DOUBLE,
  "cone_to_friction_sleeve_distance" INTEGER,
  "friction_sleeve_surface_area" INTEGER,
  "friction_sleeve_surface_quotient" DOUBLE,
  CONSTRAINT "fk_cone_penetrometer_1" FOREIGN KEY ( cone_penetrometer_survey_fk ) REFERENCES cone_penetrometer_survey ( cone_penetrometer_survey_pk )
);
CREATE TABLE "cone_penetrometer_survey" (
  "cone_penetrometer_survey_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "geotechnical_cpt_survey_fk" INTEGER,
  "dissipation_test_performed" TEXT(3),
  "final_processing_date" TEXT(10),
  "cpt_method" TEXT(120),
  "quality_class" TEXT(120),
  "stop_criterion" TEXT(120),
  "sensor_azimuth" INTEGER,
  CONSTRAINT "fk_cone_penetrometer_survey_1" FOREIGN KEY ( geotechnical_cpt_survey_fk ) REFERENCES geotechnical_cpt_survey ( geotechnical_cpt_survey_pk )
);
CREATE TABLE "delivered_location" (
  "delivered_location_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "geotechnical_cpt_survey_fk" INTEGER,
  "horizontal_positioning_date" TEXT(10),
  "horizontal_positioning_method" TEXT(120),
  CONSTRAINT "fk_delivered_location_1" FOREIGN KEY ( geotechnical_cpt_survey_fk ) REFERENCES geotechnical_cpt_survey ( geotechnical_cpt_survey_pk )
);
CREATE TABLE "delivered_vertical_position" (
  "delivered_vertical_position_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "geotechnical_cpt_survey_fk" INTEGER,
  "local_vertical_reference_point" TEXT(120),
  "offset" DOUBLE,
  "water_depth" DOUBLE,
  "vertical_datum" TEXT(120),
  "vertical_positioning_date" TEXT(19),
  "vertical_positioning_method" TEXT(120),
  CONSTRAINT "fk_delivered_vertical_position_1" FOREIGN KEY ( geotechnical_cpt_survey_fk ) REFERENCES geotechnical_cpt_survey ( geotechnical_cpt_survey_pk )
);
CREATE TABLE "dissipation_test" (
  "dissipation_test_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "cone_penetrometer_survey_fk" INTEGER,
  "penetration_length" DOUBLE,
  "start_time" TEXT(25),
  CONSTRAINT "fk_dissipation_test_1" FOREIGN KEY ( cone_penetrometer_survey_fk ) REFERENCES cone_penetrometer_survey ( cone_penetrometer_survey_pk )
);
CREATE TABLE "dissipation_test_result" (
  "dissipation_test_result_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "dissipation_test_fk" INTEGER,
  "elapsed_time" DOUBLE,
  "cone_resistance" DOUBLE,
  "pore_pressure_u1" DOUBLE,
  "pore_pressure_u2" DOUBLE,
  "pore_pressure_u3" DOUBLE,
  CONSTRAINT "fk_dissipation_test_result_1" FOREIGN KEY ( dissipation_test_fk ) REFERENCES dissipation_test ( dissipation_test_pk )
);
CREATE TABLE "geotechnical_cpt_survey" (
  "geotechnical_cpt_survey_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "bro_id" TEXT(16),
  "quality_regime" TEXT(20),
  "delivery_accountable_party" TEXT(8),
  "delivery_context" TEXT(120),
  "survey_purpose" TEXT(120),
  "research_report_date" TEXT(10),
  "cpt_standard" TEXT(120),
  "additional_investigation_performed" TEXT(8),
  "applied_transformation" TEXT(120),
  "standardized_location" POINT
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
CREATE TABLE "nga_properties" (
  "id" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "property" TEXT NOT NULL,
  "value" TEXT,
  UNIQUE (property, value)
);
CREATE TABLE "parameters" (
  "parameters_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "cone_penetrometer_survey_fk" INTEGER,
  "penetration_length" TEXT(3),
  "depth" TEXT(3),
  "elapsed_time" TEXT(3),
  "cone_resistance" TEXT(3),
  "corrected_cone_resistance" TEXT(3),
  "net_cone_resistance" TEXT(3),
  "magnetic_field_strength_x" TEXT(3),
  "magnetic_field_strength_y" TEXT(3),
  "magnetic_field_strength_z" TEXT(3),
  "magnetic_field_strength_total" TEXT(3),
  "electrical_conductivity" TEXT(3),
  "inclination_ew" TEXT(3),
  "inclination_ns" TEXT(3),
  "inclination_x" TEXT(3),
  "inclination_y" TEXT(3),
  "inclination_resultant" TEXT(3),
  "magnetic_inclination" TEXT(3),
  "magnetic_declination" TEXT(3),
  "local_friction" TEXT(3),
  "pore_ratio" TEXT(3),
  "temperature" TEXT(3),
  "pore_pressure_u1" TEXT(3),
  "pore_pressure_u2" TEXT(3),
  "pore_pressure_u3" TEXT(3),
  "friction_ratio" TEXT(3),
  CONSTRAINT "fk_parameters_1" FOREIGN KEY ( cone_penetrometer_survey_fk ) REFERENCES cone_penetrometer_survey ( cone_penetrometer_survey_pk )
);
CREATE TABLE "processing" (
  "processing_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "cone_penetrometer_survey_fk" INTEGER,
  "interruption_processing_performed" TEXT(19),
  "expert_correction_performed" TEXT(19),
  "signal_processing_performed" TEXT(19),
  CONSTRAINT "fk_processing_1" FOREIGN KEY ( cone_penetrometer_survey_fk ) REFERENCES cone_penetrometer_survey ( cone_penetrometer_survey_pk )
);
CREATE TABLE "registration_history" (
  "registration_history_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "geotechnical_cpt_survey_fk" INTEGER,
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
  CONSTRAINT "fk_registration_history_1" FOREIGN KEY ( geotechnical_cpt_survey_fk ) REFERENCES geotechnical_cpt_survey ( geotechnical_cpt_survey_pk )
);
CREATE TABLE "removed_layer" (
  "removed_layer_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "additional_investigation_fk" INTEGER,
  "sequence_number" INTEGER,
  "upper_boundary" DOUBLE,
  "lower_boundary" DOUBLE,
  "description" TEXT(200),
  CONSTRAINT "fk_removed_layer_1" FOREIGN KEY ( additional_investigation_fk ) REFERENCES additional_investigation ( additional_investigation_pk )
);
CREATE VIRTUAL TABLE "rtree_geotechnical_cpt_survey_standardized_location" USING rtree(id, minx, maxx, miny, maxy);
CREATE TABLE "rtree_geotechnical_cpt_survey_standardized_location_node"(nodeno INTEGER PRIMARY KEY,data);
CREATE TABLE "rtree_geotechnical_cpt_survey_standardized_location_parent"(nodeno INTEGER PRIMARY KEY,parentnode);
CREATE TABLE "rtree_geotechnical_cpt_survey_standardized_location_rowid"(rowid INTEGER PRIMARY KEY,nodeno);
CREATE TABLE sqlite_sequence(name,seq);
CREATE TABLE sqlite_stat1(tbl,idx,stat);
CREATE TABLE sqlite_stat4(tbl,idx,neq,nlt,ndlt,sample);
CREATE TABLE "trajectory" (
  "trajectory_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "cone_penetrometer_survey_fk" INTEGER,
  "predrilled_depth" DOUBLE,
  "final_depth" DOUBLE,
  CONSTRAINT "fk_trajectory_1" FOREIGN KEY ( cone_penetrometer_survey_fk ) REFERENCES cone_penetrometer_survey ( cone_penetrometer_survey_pk )
);
CREATE TABLE "zero_load_measurement" (
  "zero_load_measurement_pk" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "cone_penetrometer_fk" INTEGER,
  "cone_resistance_before" DOUBLE,
  "cone_resistance_after" DOUBLE,
  "electrical_conductivity_before" DOUBLE,
  "electrical_conductivity_after" DOUBLE,
  "inclination_ewbefore" INTEGER,
  "inclination_ewafter" INTEGER,
  "inclination_nsbefore" INTEGER,
  "inclination_nsafter" INTEGER,
  "inclination_resultant_before" INTEGER,
  "inclination_resultant_after" INTEGER,
  "local_friction_before" DOUBLE,
  "local_friction_after" DOUBLE,
  "pore_pressure_u1before" DOUBLE,
  "pore_pressure_u1after" DOUBLE,
  "pore_pressure_u2before" DOUBLE,
  "pore_pressure_u2after" DOUBLE,
  "pore_pressure_u3before" DOUBLE,
  "pore_pressure_u3after" DOUBLE,
  CONSTRAINT "fk_zero_load_measurement_1" FOREIGN KEY ( cone_penetrometer_fk ) REFERENCES cone_penetrometer ( cone_penetrometer_pk )
);
