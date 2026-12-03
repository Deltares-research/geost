Input/Output
============

.. currentmodule:: geost

BRO api
-------
.. autosummary::
   :toctree: generated/

   bro_api_read


BRO data from PDOK geopackages
------------------------------
.. autosummary::
   :toctree: generated/

   read_bhrg_geopackage
   read_bhrgt_geopackage
   read_bhrp_geopackage
   read_cpt_geopackage

For more functions per specific geopackage type (CPT,BHR-G, BHR-GT, BHR-P) see the geopackage
section per file type.


Data in tabular format (e.g. csv, parquet)
------------------------------------------
.. autosummary::
   :toctree: generated/

   read_borehole_table
   read_cpt_table
   read_nlog_cores
   read_uullg_tables
   read_table
   base.Collection.to_csv
   base.Collection.to_parquet


Data from specific file formats
-------------------------------
.. autosummary::
   :toctree: generated/

   read_bhrgt
   read_bhrgt_samples
   read_bhrg
   read_bhrp
   read_cpt
   read_gef_cpts
   read_sfr
   read_xml_boris
   io.xyz.ags_xyz_to_collection


Model data (NetCDF / OPeNDAP)
-----------------------------
.. autosummary::
   :toctree: generated/

   read_model_netcdf
   read_model_from_opendap
   read_geotop_netcdf
   read_geotop_from_opendap
   read_regis_netcdf
   read_regis_from_opendap


GIS vector files
----------------
.. autosummary::
   :toctree: generated/

   read_collection_geopackage
   base.Collection.to_geopackage
   base.Collection.to_geoparquet
   base.Collection.to_shape
   io.Geopackage


BHR-G PDOK geopackage
---------------------
.. currentmodule:: geost.io.pdok_geopackage.bhrg

.. autosummary::
   :toctree: generated/

   read_header
   read_layers
   read_groundwater_levels
   read_fraction_distributions


BHR-GT PDOK geopackage
----------------------
.. currentmodule:: geost.io.pdok_geopackage.bhrgt

.. autosummary::
   :toctree: generated/

   read_header
   read_layers
   read_interval_data
   read_particle_distributions


BHR-P PDOK geopackage
---------------------
.. currentmodule:: geost.io.pdok_geopackage.bhrp

.. autosummary::
   :toctree: generated/

   read_header
   read_layers
   read_interval_data
   read_particle_distributions


CPT PDOK geopackage
-------------------
.. currentmodule:: geost.io.pdok_geopackage.cpt

.. autosummary::
   :toctree: generated/

   read_header
   read_data
   read_zero_load_measurements
   read_dissipation_test_result

.. currentmodule:: geost


Data in binary format (e.g. pickle)
------------------------------------
.. autosummary::
   :toctree: generated/

   read_pickle
