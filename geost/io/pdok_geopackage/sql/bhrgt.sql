-- name: get_header
SELECT
    br.bro_id,
    -- CAST: GDAL treats a selected primary key as the FID and does not return it as a column
    CAST(dbl.descriptive_borehole_log_pk AS INTEGER) AS log_pk,
    dbl.description_location,
    COALESCE(dvp."offset", dvp.water_depth) AS surface,
    dvp.vertical_datum,
    b.final_depth_boring,
    br.quality_regime,
    dl.horizontal_positioning_method,
    dvp.vertical_positioning_method,
    b.boring_start_date,
    b.boring_end_date,
    br.standardized_location
FROM borehole_research br
LEFT JOIN delivered_location dl
    ON br.borehole_research_pk = dl.borehole_research_fk
LEFT JOIN delivered_vertical_position dvp
    ON br.borehole_research_pk = dvp.borehole_research_fk
LEFT JOIN boring b
    ON br.borehole_research_pk = b.borehole_research_fk
LEFT JOIN borehole_sample_description bsd
    ON br.borehole_research_pk = bsd.borehole_research_fk
LEFT JOIN descriptive_borehole_log dbl
    ON bsd.borehole_sample_description_pk = dbl.borehole_sample_description_fk


-- name: get_undescribed_layers
SELECT
    br.bro_id,
    -- CAST: GDAL treats a selected primary key as the FID and does not return it as a column
    CAST(dbl.descriptive_borehole_log_pk AS INTEGER) AS log_pk,
    dbl.description_location,
    COALESCE(dvp."offset", dvp.water_depth) AS surface,
    ndi.begin_depth AS upper_boundary,
    ndi.end_depth AS lower_boundary,
    ndi.no_description_reason AS soil_name_nen5104,
    br.standardized_location
FROM borehole_research br
LEFT JOIN delivered_vertical_position dvp
    ON br.borehole_research_pk = dvp.borehole_research_fk
JOIN borehole_sample_description bsd
    ON br.borehole_research_pk = bsd.borehole_research_fk
JOIN descriptive_borehole_log dbl
    ON bsd.borehole_sample_description_pk = dbl.borehole_sample_description_fk
JOIN not_described_interval ndi
    ON dbl.descriptive_borehole_log_pk = ndi.descriptive_borehole_log_fk


-- name: get_described_layers
SELECT
    br.bro_id,
    -- CAST: GDAL treats a selected primary key as the FID and does not return it as a column
    CAST(dbl.descriptive_borehole_log_pk AS INTEGER) AS log_pk,
    dbl.description_location,
    COALESCE(dvp."offset", dvp.water_depth) AS surface,
    l.upper_boundary,
    l.lower_boundary,
    s.soil_name_nen5104,
    s.geotechnical_soil_name,
    s.sand_median_class,
    s.sand_sorting_nen5104,
    gs.size_fraction AS grainshape_size_fraction,
    gs.angularity AS grainshape_angularity,
    gs.sphericity AS grainshape_sphericity,
    gs.roughness AS grainshape_roughness,
    l.special_material AS layer_special_material,
    s.gravel_median_class,
    s.gravel_content_class_nen5104,
    COALESCE(s.organic_matter_content_class_nen5104, s.organic_matter_content_class) as organic_matter,
    s.colour,
    s.carbonate_content_class,
    s.fine_soil_consistency,
    s.peat_type,
    s.organic_soil_texture,
    s.organic_soil_consistency,
    s.peat_tensile_strength,
    l.bedded,
    l.bedding,
    s.interbedding,
    s.mottled,
    s.geotechnical_depositional_characteristic,
    s.depositional_age,
    s.tertiary_constituent,
    s.dispersed_inhomogeneity,
    l.anthropogenic,
    br.standardized_location
FROM borehole_research br
LEFT JOIN delivered_vertical_position dvp
    ON br.borehole_research_pk = dvp.borehole_research_fk
JOIN borehole_sample_description bsd
    ON br.borehole_research_pk = bsd.borehole_research_fk
JOIN descriptive_borehole_log dbl
    ON bsd.borehole_sample_description_pk = dbl.borehole_sample_description_fk
JOIN layer l
    ON dbl.descriptive_borehole_log_pk = l.descriptive_borehole_log_fk
LEFT JOIN soil s
    ON l.layer_pk = s.layer_fk
LEFT JOIN grainshape gs
    ON s.soil_pk = gs.soil_fk


-- name: get_bored_intervals
SELECT
    br.bro_id,
    bi.begin_depth AS upper_boundary,
    bi.end_depth AS lower_boundary,
    bi.boring_technique,
    bi.bored_diameter,
    br.standardized_location
FROM borehole_research br
JOIN boring b
    ON br.borehole_research_pk = b.borehole_research_fk
JOIN bored_interval bi
    ON b.boring_pk = bi.boring_fk


-- name: get_sampled_intervals
SELECT
    br.bro_id,
    si.begin_depth AS upper_boundary,
    si.end_depth AS lower_boundary,
    si.pre_treatment,
    si.sampling_method,
    si.sampling_quality,
    si.orientated_sampled,
    sa.sampler_type,
    sa.sample_container_diameter,
    sa.sample_container_length,
    cr.total_core_recovery,
    cr.solid_core_recovery,
    cr.rock_quality_designation,
    br.standardized_location
FROM borehole_research br
JOIN boring b
    ON br.borehole_research_pk = b.borehole_research_fk
JOIN sampled_interval si
    ON b.boring_pk = si.boring_fk
LEFT JOIN sampler sa
    ON si.sampled_interval_pk = sa.sampled_interval_fk
LEFT JOIN core_recovery cr
    ON si.sampled_interval_pk = cr.sampled_interval_fk


-- name: get_completed_intervals
SELECT
    br.bro_id,
    ci.begin_depth AS upper_boundary,
    ci.end_depth AS lower_boundary,
    ci.permanent_casing_present,
    ci.diameter_permanent_casing,
    ci.material_permanent_casing,
    ci.backfill_material,
    br.standardized_location
FROM borehole_research br
JOIN boring b
    ON br.borehole_research_pk = b.borehole_research_fk
JOIN completed_interval ci
    ON b.boring_pk = ci.boring_fk


-- name: get_contaminated_intervals
SELECT
    br.bro_id,
    ci.begin_depth AS upper_boundary,
    ci.end_depth AS lower_boundary,
    br.standardized_location
FROM borehole_research br
JOIN boring b
    ON br.borehole_research_pk = b.borehole_research_fk
JOIN contaminated_interval ci
    ON b.boring_pk = ci.boring_fk


-- name: get_excavated_layers
SELECT
    br.bro_id,
    el.upper_boundary,
    el.lower_boundary,
    el.excavated_material,
    br.standardized_location
FROM borehole_research br
JOIN boring b
    ON br.borehole_research_pk = b.borehole_research_fk
JOIN excavated_layer el
    ON b.boring_pk = el.boring_fk


-- name: get_investigated_intervals
SELECT
    br.bro_id,
    ii.begin_depth AS upper_boundary,
    ii.end_depth AS lower_boundary,
    ii.sample_quality,
    ii.analysis_type,
    im.geotechnical_soil_name,
    im.sand_median_class,
    im.gravel_median_class,
    im.special_material,
    im.colour,
    im.carbonate_content_class,
    im.organic_matter_content_class,
    im.tertiary_constituent,
    br.standardized_location
FROM borehole_research br
JOIN borehole_sample_analysis bsa
    ON br.borehole_research_pk = bsa.borehole_research_fk
JOIN investigated_interval ii
    ON bsa.borehole_sample_analysis_pk = ii.borehole_sample_analysis_fk
LEFT JOIN investigated_material im
    ON ii.investigated_interval_pk = im.investigated_interval_fk


-- name: get_water_content
SELECT
    br.bro_id,
    ii.begin_depth AS upper_boundary,
    ii.end_depth AS lower_boundary,
    wcd.determination_method,
    wcd.sample_moistness,
    dr.water_content,
    dr.drying_temperature,
    dr.drying_period,
    br.standardized_location
FROM borehole_research br
JOIN borehole_sample_analysis bsa
    ON br.borehole_research_pk = bsa.borehole_research_fk
JOIN investigated_interval ii
    ON bsa.borehole_sample_analysis_pk = ii.borehole_sample_analysis_fk
JOIN water_content_determination wcd
    ON ii.investigated_interval_pk = wcd.investigated_interval_fk
LEFT JOIN determination_result dr
    ON wcd.water_content_determination_pk = dr.water_content_determination_fk


-- name: get_organic_matter_content
SELECT
    br.bro_id,
    ii.begin_depth AS upper_boundary,
    ii.end_depth AS lower_boundary,
    omc.determination_method,
    omc.lutum_correction_applied,
    omc.organic_matter_content,
    br.standardized_location
FROM borehole_research br
JOIN borehole_sample_analysis bsa
    ON br.borehole_research_pk = bsa.borehole_research_fk
JOIN investigated_interval ii
    ON bsa.borehole_sample_analysis_pk = ii.borehole_sample_analysis_fk
JOIN organic_matter_content_determination omc
    ON ii.investigated_interval_pk = omc.investigated_interval_fk


-- name: get_carbonate_content
SELECT
    br.bro_id,
    ii.begin_depth AS upper_boundary,
    ii.end_depth AS lower_boundary,
    ccd.determination_method,
    ccd.carbonate_content,
    br.standardized_location
FROM borehole_research br
JOIN borehole_sample_analysis bsa
    ON br.borehole_research_pk = bsa.borehole_research_fk
JOIN investigated_interval ii
    ON bsa.borehole_sample_analysis_pk = ii.borehole_sample_analysis_fk
JOIN carbonate_content_determination ccd
    ON ii.investigated_interval_pk = ccd.investigated_interval_fk


-- name: get_volumetric_mass_density
SELECT
    br.bro_id,
    ii.begin_depth AS upper_boundary,
    ii.end_depth AS lower_boundary,
    vmd.determination_method,
    vmd.sample_moistness,
    vmd.volumetric_mass_density,
    br.standardized_location
FROM borehole_research br
JOIN borehole_sample_analysis bsa
    ON br.borehole_research_pk = bsa.borehole_research_fk
JOIN investigated_interval ii
    ON bsa.borehole_sample_analysis_pk = ii.borehole_sample_analysis_fk
JOIN volumetric_mass_density_determination vmd
    ON ii.investigated_interval_pk = vmd.investigated_interval_fk


-- name: get_volumetric_mass_density_solids
SELECT
    br.bro_id,
    ii.begin_depth AS upper_boundary,
    ii.end_depth AS lower_boundary,
    vms.determination_method,
    vms.used_medium,
    vms.volumetric_mass_density_solids,
    br.standardized_location
FROM borehole_research br
JOIN borehole_sample_analysis bsa
    ON br.borehole_research_pk = bsa.borehole_research_fk
JOIN investigated_interval ii
    ON bsa.borehole_sample_analysis_pk = ii.borehole_sample_analysis_fk
JOIN volumetric_mass_density_solids_determination vms
    ON ii.investigated_interval_pk = vms.investigated_interval_fk


-- name: get_particle_distributions_standard
SELECT
    br.bro_id,
    ii.begin_depth AS upper_boundary,
    ii.end_depth AS lower_boundary,
    psd.determination_method,
    bpsd.fraction_smaller63um,
    bpsd.fraction_larger63um,
    sm.fraction0to2um,
    sm.fraction2to32um,
    sm.fraction32to50um,
    sm.fraction50to63um,
    lg.fraction63to90um,
    lg.fraction90to125um,
    lg.fraction125to180um,
    lg.fraction180to250um,
    lg.fraction250to355um,
    lg.fraction355to500um,
    lg.fraction500to710um,
    lg.fraction710to1000um,
    lg.fraction1000to1400um,
    lg.fraction1400umto2mm,
    lg.fraction2to4mm,
    lg.fraction4to8mm,
    lg.fraction8to16mm,
    lg.fraction16to31_5mm,
    lg.fraction31_5to63mm,
    lg.fraction_larger63mm,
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
LEFT JOIN standard_distribution_fraction_smaller63um sm
    ON bpsd.basic_particle_size_distribution_pk = sm.basic_particle_size_distribution_fk
LEFT JOIN standard_distribution_fraction_larger63um lg
    ON bpsd.basic_particle_size_distribution_pk = lg.basic_particle_size_distribution_fk


-- name: get_particle_distributions_detailed
SELECT
    br.bro_id,
    ii.begin_depth AS upper_boundary,
    ii.end_depth AS lower_boundary,
    psd.determination_method,
    bpsd.fraction_smaller63um,
    bpsd.fraction_larger63um,
    sm.fraction0to2um,
    sm.fraction2to4um,
    sm.fraction4to8um,
    sm.fraction8to16um,
    sm.fraction16to32um,
    sm.fraction32to50um,
    sm.fraction50to63um,
    lg.fraction63to90um,
    lg.fraction63to75um,
    lg.fraction75to90um,
    lg.fraction90to125um,
    lg.fraction90to106um,
    lg.fraction106to125um,
    lg.fraction125to180um,
    lg.fraction125to150um,
    lg.fraction150to180um,
    lg.fraction180to250um,
    lg.fraction180to212um,
    lg.fraction212to250um,
    lg.fraction250to355um,
    lg.fraction355to500um,
    lg.fraction500to710um,
    lg.fraction710to1000um,
    lg.fraction1000to1400um,
    lg.fraction1400umto2mm,
    lg.fraction2to4mm,
    lg.fraction4to8mm,
    lg.fraction4to5_6mm,
    lg.fraction5_6to8mm,
    lg.fraction8to16mm,
    lg.fraction8to11_2mm,
    lg.fraction11_2to16mm,
    lg.fraction16to31_5mm,
    lg.fraction31_5to63mm,
    lg.fraction_larger63mm,
    lg.fraction16to20mm,
    lg.fraction20to315mm,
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
LEFT JOIN detailed_distribution_fraction_smaller63um sm
    ON bpsd.basic_particle_size_distribution_pk = sm.basic_particle_size_distribution_fk
LEFT JOIN detailed_distribution_fraction_larger63um lg
    ON bpsd.basic_particle_size_distribution_pk = lg.basic_particle_size_distribution_fk
