-- name: get_header
SELECT
    br.bro_id,
    COALESCE(dvp."offset", dvp.water_depth) AS surface,
    dvp.vertical_datum,
    br.quality_regime,
    br.survey_purpose,
    br.discipline,
    dl.horizontal_positioning_method,
    dvp.vertical_positioning_method,
    b.boring_start_date,
    b.boring_end_date,
    b.stop_criterion,
    bsd.description_method,
    dbl.sample_quality,
    dbl.root_penetrable_depth,
    dbl.mean_highest_groundwater_level,
    dbl.mean_lowest_groundwater_level,
    sc.land_use,
    sc.drained,
    scl.code_group AS soil_code_group,
    TRIM(scl.classification_code) AS soil_classification_code,
    scl.soil_class,
    scl.texture_class,
    scl.peat_class,
    scl.groundwater_table_class,
    fb.feature_bottom,
    fb.feature_bottom_depth,
    br.standardized_location
FROM borehole_research br
LEFT JOIN delivered_location dl
    ON br.borehole_research_pk = dl.borehole_research_fk
LEFT JOIN delivered_vertical_position dvp
    ON br.borehole_research_pk = dvp.borehole_research_fk
LEFT JOIN boring b
    ON br.borehole_research_pk = b.borehole_research_fk
LEFT JOIN site_characteristic sc
    ON br.borehole_research_pk = sc.borehole_research_fk
LEFT JOIN borehole_sample_description bsd
    ON br.borehole_research_pk = bsd.borehole_research_fk
LEFT JOIN descriptive_borehole_log dbl
    ON bsd.borehole_sample_description_pk = dbl.borehole_sample_description_fk
LEFT JOIN soil_classification scl
    ON bsd.borehole_sample_description_pk = scl.borehole_sample_description_fk
LEFT JOIN (
    -- A soil classification can have more than one feature bottom
    SELECT
        soil_classification_fk,
        GROUP_CONCAT(feature) AS feature_bottom,
        GROUP_CONCAT(COALESCE(CAST(begin_depth AS TEXT), '')) AS feature_bottom_depth
    FROM (SELECT * FROM feature_bottom ORDER BY soil_classification_fk, begin_depth)
    GROUP BY soil_classification_fk
) fb
    ON scl.soil_classification_pk = fb.soil_classification_fk


-- name: get_layers
SELECT
    br.bro_id,
    COALESCE(dvp."offset", dvp.water_depth) AS surface,
    sl.upper_boundary,
    sl.lower_boundary,
    lc.horizon_code,
    lc.depositional_characteristic,
    lc.volume_percentage,
    lc.saturated_permeability,
    st.standard_soil_name,
    st.soil_type_loam_based,
    st.pedological_soil_name,
    st.organic_matter_class,
    st.sand_median,
    st.peat_type,
    st.carbonate_class,
    st.riping_class,
    st.contains_gravel,
    st.gravel_content_class,
    st.contains_shell_matter,
    st.shell_matter_content_class,
    fd.gravel_content AS gravel_perc,
    fd.shell_matter_content AS shell_matter_perc,
    fd.organic_matter_content AS organic_matter_perc,
    fd.fine_fraction_content AS fine_fraction_perc,
    ffd.clay_content AS lutum_perc,
    ffd.silt_content AS silt_perc,
    ffd.sand_content AS sand_perc,
    ifs.organic_matter_content AS incomplete_organic_matter_perc,
    ifs.clay_content AS incomplete_lutum_perc,
    ifs.silt_content AS incomplete_silt_perc,
    ifs.sand_content AS incomplete_sand_perc,
    sl.anthropogenic,
    br.standardized_location
FROM borehole_research br
LEFT JOIN delivered_vertical_position dvp
    ON br.borehole_research_pk = dvp.borehole_research_fk
JOIN borehole_sample_description bsd
    ON br.borehole_research_pk = bsd.borehole_research_fk
JOIN descriptive_borehole_log dbl
    ON bsd.borehole_sample_description_pk = dbl.borehole_sample_description_fk
JOIN soil_layer sl
    ON dbl.descriptive_borehole_log_pk = sl.descriptive_borehole_log_fk
JOIN layer_component lc
    ON sl.soil_layer_pk = lc.soil_layer_fk
LEFT JOIN soil_type st
    ON lc.layer_component_pk = st.layer_component_fk
LEFT JOIN fraction_distribution fd
    ON st.soil_type_pk = fd.soil_type_fk
LEFT JOIN fine_fraction_distribution ffd
    ON fd.fraction_distribution_pk = ffd.fraction_distribution_fk
LEFT JOIN incomplete_fraction_specification ifs
    ON st.soil_type_pk = ifs.soil_type_fk


-- name: get_investigated_intervals
SELECT
    br.bro_id,
    ii.begin_depth AS upper_boundary,
    ii.end_depth AS lower_boundary,
    bsa.analysis_type,
    ii.location_specific,
    ii.characteristic_modelled,
    ii.horizon_code,
    br.standardized_location
FROM borehole_research br
JOIN borehole_sample_analysis bsa
    ON br.borehole_research_pk = bsa.borehole_research_fk
JOIN investigated_interval ii
    ON bsa.borehole_sample_analysis_pk = ii.borehole_sample_analysis_fk


-- name: get_dry_bulk_density
SELECT
    br.bro_id,
    ii.begin_depth AS upper_boundary,
    ii.end_depth AS lower_boundary,
    d.determination_procedure,
    d.determination_method,
    d.ring_diameter,
    d.ring_height,
    d.drying_temperature,
    d.volume_water_saturated,
    d.dry_bulk_density,
    d.material_irregularity,
    br.standardized_location
FROM borehole_research br
JOIN borehole_sample_analysis bsa
    ON br.borehole_research_pk = bsa.borehole_research_fk
JOIN investigated_interval ii
    ON bsa.borehole_sample_analysis_pk = ii.borehole_sample_analysis_fk
JOIN dry_bulk_density_determination d
    ON ii.investigated_interval_pk = d.investigated_interval_fk


-- name: get_organic_matter_content
SELECT
    br.bro_id,
    ii.begin_depth AS upper_boundary,
    ii.end_depth AS lower_boundary,
    d.determination_procedure,
    d.determination_method,
    d.reporting_limit,
    d.lutum_correction_applied,
    d.free_iron_correction_applied,
    d.organic_matter_content,
    br.standardized_location
FROM borehole_research br
JOIN borehole_sample_analysis bsa
    ON br.borehole_research_pk = bsa.borehole_research_fk
JOIN investigated_interval ii
    ON bsa.borehole_sample_analysis_pk = ii.borehole_sample_analysis_fk
JOIN organic_matter_content_determination d
    ON ii.investigated_interval_pk = d.investigated_interval_fk


-- name: get_organic_carbon_content
SELECT
    br.bro_id,
    ii.begin_depth AS upper_boundary,
    ii.end_depth AS lower_boundary,
    d.determination_procedure,
    d.determination_method,
    d.reporting_limit,
    d.performance_irregularity,
    d.organic_carbon_content,
    br.standardized_location
FROM borehole_research br
JOIN borehole_sample_analysis bsa
    ON br.borehole_research_pk = bsa.borehole_research_fk
JOIN investigated_interval ii
    ON bsa.borehole_sample_analysis_pk = ii.borehole_sample_analysis_fk
JOIN organic_carbon_content_determination d
    ON ii.investigated_interval_pk = d.investigated_interval_fk


-- name: get_ph
SELECT
    br.bro_id,
    ii.begin_depth AS upper_boundary,
    ii.end_depth AS lower_boundary,
    d.determination_procedure,
    d.determination_method,
    d.p_h AS ph,
    br.standardized_location
FROM borehole_research br
JOIN borehole_sample_analysis bsa
    ON br.borehole_research_pk = bsa.borehole_research_fk
JOIN investigated_interval ii
    ON bsa.borehole_sample_analysis_pk = ii.borehole_sample_analysis_fk
JOIN phdetermination d
    ON ii.investigated_interval_pk = d.investigated_interval_fk


-- name: get_particle_distributions_standard
SELECT
    br.bro_id,
    ii.begin_depth AS upper_boundary,
    ii.end_depth AS lower_boundary,
    psd.determination_method,
    bpsd.fraction_smaller50um,
    bpsd.fraction50to63um,
    bpsd.fraction63to2000um,
    sm.fraction0to2um,
    sm.fraction2to16um,
    sm.fraction16to50um,
    lg.fraction63to105um,
    lg.fraction105to210um,
    lg.fraction210to420um,
    lg.fraction420to2000um,
    br.standardized_location
FROM borehole_research br
JOIN borehole_sample_analysis bsa
    ON br.borehole_research_pk = bsa.borehole_research_fk
JOIN investigated_interval ii
    ON bsa.borehole_sample_analysis_pk = ii.borehole_sample_analysis_fk
JOIN particle_size_distribution_determination psd
    ON ii.investigated_interval_pk = psd.investigated_interval_fk
JOIN basic_particle_size_distribution bpsd
    ON psd.particle_size_distribution_determination_pk = bpsd.particle_size_distribution_determination_fk
LEFT JOIN standard_distribution_fraction_smaller50um sm
    ON bpsd.basic_particle_size_distribution_pk = sm.basic_particle_size_distribution_fk
LEFT JOIN standard_distribution_fraction63to2000um lg
    ON bpsd.basic_particle_size_distribution_pk = lg.basic_particle_size_distribution_fk


-- name: get_particle_distributions_detailed
SELECT
    br.bro_id,
    ii.begin_depth AS upper_boundary,
    ii.end_depth AS lower_boundary,
    psd.determination_method,
    bpsd.fraction_smaller50um,
    bpsd.fraction50to63um,
    bpsd.fraction63to2000um,
    sm.fraction0to2um,
    sm.fraction2to4um,
    sm.fraction4to8um,
    sm.fraction8to16um,
    sm.fraction16to25um,
    sm.fraction25to35um,
    sm.fraction35to50um,
    lg.fraction63to105um,
    lg.fraction105to210um,
    lg.fraction210to300um,
    lg.fraction300to420um,
    lg.fraction420to600um,
    lg.fraction600to850um,
    lg.fraction850to1200um,
    lg.fraction1200to1700um,
    lg.fraction1700to2000um,
    br.standardized_location
FROM borehole_research br
JOIN borehole_sample_analysis bsa
    ON br.borehole_research_pk = bsa.borehole_research_fk
JOIN investigated_interval ii
    ON bsa.borehole_sample_analysis_pk = ii.borehole_sample_analysis_fk
JOIN particle_size_distribution_determination psd
    ON ii.investigated_interval_pk = psd.investigated_interval_fk
JOIN basic_particle_size_distribution bpsd
    ON psd.particle_size_distribution_determination_pk = bpsd.particle_size_distribution_determination_fk
LEFT JOIN detailed_distribution_fraction_smaller50um sm
    ON bpsd.basic_particle_size_distribution_pk = sm.basic_particle_size_distribution_fk
LEFT JOIN detailed_distribution_fraction63to2000um lg
    ON bpsd.basic_particle_size_distribution_pk = lg.basic_particle_size_distribution_fk
