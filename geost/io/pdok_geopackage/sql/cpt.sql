-- name: get_header
SELECT
    gcs.bro_id,
    COALESCE(dvp."offset", dvp.water_depth) AS surface,
    dvp.vertical_datum,
    tr.final_depth,
    tr.predrilled_depth,
    gcs.quality_regime,
    gcs.cpt_standard,
    gcs.applied_transformation,
    cps.cpt_method,
    cps.quality_class,
    cps.stop_criterion,
    cps.dissipation_test_performed,
    dl.horizontal_positioning_method,
    dvp.vertical_positioning_method,
    gcs.standardized_location
FROM geotechnical_cpt_survey gcs
LEFT JOIN delivered_location dl
    ON gcs.geotechnical_cpt_survey_pk = dl.geotechnical_cpt_survey_fk
LEFT JOIN delivered_vertical_position dvp
    ON gcs.geotechnical_cpt_survey_pk = dvp.geotechnical_cpt_survey_fk
LEFT JOIN cone_penetrometer_survey cps
    ON gcs.geotechnical_cpt_survey_pk = cps.geotechnical_cpt_survey_fk
LEFT JOIN trajectory tr
    ON cps.cone_penetrometer_survey_pk = tr.cone_penetrometer_survey_fk


-- name: get_data
-- "depth" is the penetration length, or the depth if that is missing.
SELECT
    gcs.bro_id,
    COALESCE(dvp."offset", dvp.water_depth) AS surface,
    COALESCE(cptr.penetration_length, cptr.depth) AS depth,
    cpt.start_time,
    cptr.elapsed_time,
    cptr.cone_resistance,
    cptr.corrected_cone_resistance,
    cptr.net_cone_resistance,
    cptr.magnetic_field_strength_x,
    cptr.magnetic_field_strength_y,
    cptr.magnetic_field_strength_z,
    cptr.magnetic_field_strength_total,
    cptr.electrical_conductivity,
    cptr.inclination_ew,
    cptr.inclination_ns,
    cptr.inclination_x,
    cptr.inclination_y,
    cptr.inclination_resultant,
    cptr.magnetic_inclination,
    cptr.magnetic_declination,
    cptr.local_friction,
    cptr.pore_ratio,
    cptr.temperature,
    cptr.pore_pressure_u1,
    cptr.pore_pressure_u2,
    cptr.pore_pressure_u3,
    cptr.friction_ratio,
    gcs.standardized_location
FROM cone_penetration_test_result cptr
JOIN cone_penetration_test cpt
    ON cptr.cone_penetration_test_fk = cpt.cone_penetration_test_pk
JOIN cone_penetrometer_survey cps
    ON cpt.cone_penetrometer_survey_fk = cps.cone_penetrometer_survey_pk
JOIN geotechnical_cpt_survey gcs
    ON cps.geotechnical_cpt_survey_fk = gcs.geotechnical_cpt_survey_pk
LEFT JOIN delivered_vertical_position dvp
    ON gcs.geotechnical_cpt_survey_pk = dvp.geotechnical_cpt_survey_fk


-- name: get_zero_load_measurements
SELECT
    gcs.bro_id,
    zlm.cone_resistance_before,
    zlm.cone_resistance_after,
    zlm.electrical_conductivity_before,
    zlm.electrical_conductivity_after,
    zlm.inclination_ewbefore AS inclination_ew_before,
    zlm.inclination_ewafter AS inclination_ew_after,
    zlm.inclination_nsbefore AS inclination_ns_before,
    zlm.inclination_nsafter AS inclination_ns_after,
    zlm.inclination_resultant_before,
    zlm.inclination_resultant_after,
    zlm.local_friction_before,
    zlm.local_friction_after,
    zlm.pore_pressure_u1before AS pore_pressure_u1_before,
    zlm.pore_pressure_u1after AS pore_pressure_u1_after,
    zlm.pore_pressure_u2before AS pore_pressure_u2_before,
    zlm.pore_pressure_u2after AS pore_pressure_u2_after,
    zlm.pore_pressure_u3before AS pore_pressure_u3_before,
    zlm.pore_pressure_u3after AS pore_pressure_u3_after,
    gcs.standardized_location
FROM zero_load_measurement zlm
JOIN cone_penetrometer cp
    ON zlm.cone_penetrometer_fk = cp.cone_penetrometer_pk
JOIN cone_penetrometer_survey cps
    ON cp.cone_penetrometer_survey_fk = cps.cone_penetrometer_survey_pk
JOIN geotechnical_cpt_survey gcs
    ON cps.geotechnical_cpt_survey_fk = gcs.geotechnical_cpt_survey_pk


-- name: get_dissipation_test_results
SELECT
    gcs.bro_id,
    dt.penetration_length,
    dt.start_time,
    dtr.elapsed_time,
    dtr.cone_resistance,
    dtr.pore_pressure_u1,
    dtr.pore_pressure_u2,
    dtr.pore_pressure_u3,
    gcs.standardized_location
FROM dissipation_test_result dtr
JOIN dissipation_test dt
    ON dtr.dissipation_test_fk = dt.dissipation_test_pk
JOIN cone_penetrometer_survey cps
    ON dt.cone_penetrometer_survey_fk = cps.cone_penetrometer_survey_pk
JOIN geotechnical_cpt_survey gcs
    ON cps.geotechnical_cpt_survey_fk = gcs.geotechnical_cpt_survey_pk
