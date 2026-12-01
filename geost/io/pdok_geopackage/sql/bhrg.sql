-- name: get_header
SELECT
    br.bro_id,
    COALESCE(dvp."offset", dvp.water_depth) AS surface,
    dvp.vertical_datum,
    b.final_depth_boring,
    br.quality_regime,
    br.nitg_code,
    br.uu_code,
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


-- name: get_undescribed_layers
SELECT
    br.bro_id,
    COALESCE(dvp."offset", dvp.water_depth) AS surface,
    ndi.begin_depth as upper_boundary,
    ndi.end_depth as lower_boundary,
    ndi.no_description_reason as soil_name_nen5104,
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
-- The fine fraction is stored in one table per soil type. COALESCE picks the one
-- that has a row.
WITH fractions AS (
    SELECT
        fd.soil_fk,
        fd.estimated_mass_proportion_organic_matter AS organic_matter,
        fd.estimated_mass_proportion_gravel AS gravel,
        fd.estimated_mass_proportion_shell_matter AS shell_matter,
        fd.estimated_mass_proportion_shell AS shell,
        fd.fraction_distribution_complete AS complete,
        COALESCE(
            ngm.estimated_mass_proportion_lutum,
            gm.estimated_mass_proportion_lutum,
            org.estimated_mass_proportion_lutum,
            sha.estimated_mass_proportion_lutum
        ) AS lutum,
        COALESCE(
            ngm.estimated_mass_proportion_silt,
            gm.estimated_mass_proportion_silt,
            org.estimated_mass_proportion_silt,
            sha.estimated_mass_proportion_silt
        ) AS silt,
        COALESCE(
            ngm.estimated_mass_proportion_sand,
            gm.estimated_mass_proportion_sand,
            org.estimated_mass_proportion_sand,
            sha.estimated_mass_proportion_sand
        ) AS sand
    FROM fraction_distribution fd
    LEFT JOIN fine_fraction_distribution_non_gravelly_mineral_soil ngm
        ON fd.fraction_distribution_pk = ngm.fraction_distribution_fk
    LEFT JOIN fine_fraction_distribution_gravelly_mineral_soil gm
        ON fd.fraction_distribution_pk = gm.fraction_distribution_fk
    LEFT JOIN fine_fraction_distribution_organic_soil org
        ON fd.fraction_distribution_pk = org.fraction_distribution_fk
    LEFT JOIN fine_fraction_distribution_shelly_soil_archive sha
        ON fd.fraction_distribution_pk = sha.fraction_distribution_fk
)
SELECT
    br.bro_id,
    COALESCE(dvp."offset", dvp.water_depth) AS surface,
    l.upper_boundary,
    l.lower_boundary,
    l.anthropogenic,
    l.horizon_code,
    l.geological_origin,
    s.soil_name_nen5104,
    s.geological_soil_name,
    s.geotechnical_soil_name,
    f.lutum AS lutum_perc,
    f.silt AS silt_perc,
    f.sand AS sand_perc,
    f.gravel AS gravel_perc,
    f.shell_matter AS shell_matter_perc,
    f.shell AS shell_perc,
    f.organic_matter AS organic_matter_perc,
    f.complete AS fraction_distribution_co,
    s.gravel_content_class,
    s.organic_matter_content_class,
    s.organic_matter_content_class_nen5104,
    s.shell_matter_content_class,
    s.carbonate_content_class,
    s.colour,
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
LEFT JOIN fractions f
    ON s.soil_pk = f.soil_fk


-- name: get_groundwater_levels
SELECT
    br.bro_id,
    b.groundwater_level,
    dbl.mean_highest_groundwater_level as ghg,
    dbl.mean_lowest_groundwater_level as glg,
    br.standardized_location
FROM borehole_research br
JOIN boring b
    ON br.borehole_research_pk = b.borehole_research_fk
JOIN borehole_sample_description bsd
    ON br.borehole_research_pk = bsd.borehole_research_fk
JOIN descriptive_borehole_log dbl
    ON bsd.borehole_sample_description_pk = dbl.borehole_sample_description_fk


-- name: get_fraction_distributions_standard
SELECT
    br.bro_id,
    ii.begin_depth AS upper_boundary,
    ii.end_depth AS lower_boundary,
    psd.determination_method,
    bpsd.fraction_smaller63um,
    bpsd.fraction63um_to2mm,
    bpsd.fraction_larger2mm,
    std.*,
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
JOIN standard_distribution_fraction63um_to2mm std
    ON bpsd.basic_particle_size_distribution_pk = std.basic_particle_size_distribution_fk


-- name: get_fraction_distributions_limited
SELECT
    br.bro_id,
    ii.begin_depth AS upper_boundary,
    ii.end_depth AS lower_boundary,
    psd.determination_method,
    bpsd.fraction_smaller63um,
    bpsd.fraction63um_to2mm,
    bpsd.fraction_larger2mm,
    lim.*,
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
JOIN limited_distribution_fraction63um_to2mm lim
    ON bpsd.basic_particle_size_distribution_pk = lim.basic_particle_size_distribution_fk
