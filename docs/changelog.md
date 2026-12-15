# Release notes

## v0.7.0
PDOK geopackage support; Collection attribute persistency and vertical datum transformations:

Added support of PDOK geopackage downloads through a CLI or in your Python script + readers for BHR-G, BHR-GT, CPT, BHR-P and SFR objects. This allows you to efficiently work with the entire BRO datasets of these surveys, circumventing the limitations of the BRO REST API, which is better suited for smaller data requests.

Collection persistency: collections saved as csv, parquet and geopackage (see: [`to_parquet`](./api_reference/generated/geost.base.Collection.to_parquet.rst), [`to_csv`](./api_reference/generated/geost.base.Collection.to_csv.rst) and [`to_geopackage`](./api_reference/generated/geost.base.Collection.to_geopackage.rst)) now contain all collection attributes, such as coordinate reference system, vertical datum and metadata. Use [`geost.read_parquet`](./api_reference/generated/geost.read_parquet.rst), [`geost.read_csv`](./api_reference/generated/geost.read_csv.rst) and [`geost.read_geopackage`](./api_reference/generated/geost.read_geopackage.rst) to read saved collections.

Vertical datum transformations are now supported between EPSG 5709 (NAP), 5710 (TAW), 5714 (MSL)
and 5861 (LAT), the latter being based on the NLLAT2018 reduction grid. See [`to_vertical_datum`](./api_reference/generated/geost.base.Collection.to_vertical_datum.rst).

**Added**
- Persistence of Collection attributes when exporting to and reading from csv, parquet and geopackage.
- File-specific readers for tabular data (replacing `geost.read_table`): [`geost.read_parquet`](./api_reference/generated/geost.read_parquet.rst), [`geost.read_csv`](./api_reference/generated/geost.read_csv.rst) and [`geost.read_geopackage`](./api_reference/generated/geost.read_geopackage.rst). Will also load collection attributes if they exist in a file.
- Support of transformations between common vertical datums (only for Collections)
- Support for multiple vertical datums in one collection when reading data from the BRO.
- Added metadata attribute to collection
- [`geost.read_bhrg_geopackage`](./api_reference/generated/geost.read_bhrg_geopackage.rst) reads BHR-G PDOK geopackages into a `Collection`. Per-table readers, including groundwater levels and fraction distributions, are available in `geost.io.pdok_geopackage.bhrg`
- [`geost.read_cpt_geopackage`](./api_reference/generated/geost.read_cpt_geopackage.rst) reads CPT PDOK geopackages into a `Collection`. Per-table readers, including zero load measurements and dissipation test results, are available in `geost.io.pdok_geopackage.cpt`. CPTs can be filtered on measured parameters with `with_parameters` and `parameter_match`
- [`geost.read_bhrgt_geopackage`](./api_reference/generated/geost.read_bhrgt_geopackage.rst) reads BHR-GT PDOK geopackages into a `Collection`. Per-table readers, including interval data and particle size distributions, are available in `geost.io.pdok_geopackage.bhrgt`
- [`geost.read_bhrp_geopackage`](./api_reference/generated/geost.read_bhrp_geopackage.rst) reads BHR-P PDOK geopackages into a `Collection`. Horizons with identical layer boundaries are condensed into one layer (a warning is raised when this happens). Per-table readers, including `read_layers` (uncollapsed layer components), sample analysis data and particle size distributions, are available in `geost.io.pdok_geopackage.bhrp`


**Removed**
- `geost.read_borehole_collection`, `geost.read_cpt_collection` are now deprecated
- `geost.read_table` raises a DeprecationWarning, use [`geost.read_parquet`](./api_reference/generated/geost.read_parquet.rst), [`geost.read_csv`](./api_reference/generated/geost.read_csv.rst) and [`geost.read_geopackage`](./api_reference/generated/geost.read_geopackage.rst) instead.
- `geost.io.Geopackage` and `geost.bro.BroCptGeopackage` are deprecated and will be removed in a future version. Use the readers in `geost.io.pdok_geopackage` instead, e.g. [`geost.read_bhrg_geopackage`](./api_reference/generated/geost.read_bhrg_geopackage.rst) (see the [User guide](./user_guide/pdok_geopackages.md))

## v0.6.0

All model functionality is re-written as an **Xarray extension**. Importing GeoST now
registers an [accessor](https://docs.xarray.dev/en/stable/internals/extending-xarray.html)
on `Dataset`/`DataArray` objects. This replaces the old model functionality and deprecates
the `VoxelModel` and other subclasses. This provides better consistency in working with
model data and easier integration with Xarray. This re-write now adds full support for
geological voxelmodels and layermodels.

**Before**:

```python
from geost.models import VoxelModel  # We had to import the class before reading data

model = VoxelModel.from_netcdf("my-model.nc")
print(type(model))
# Output: `geost.models.VoxelModel`

thickness = model.get_thickness(model["some_variable"] == 2)  # Analysis example
```

**After**:

```python
import geost

model = geost.read_model_netcdf(
    "my-model.nc"
)  # Now read data with generic read function
print(type(model))
# Output: `xarray.Dataset`

# Methods are now available through the `.gst` accessor
thickness = model.gst.get_thickness(model["some_variable"] == 2)
```

**Added**

- Full support for geological voxelmodels and layermodels
- [`geost.read_model_netcdf`](./api_reference/generated/geost.read_model_netcdf.rst)
- [`geost.read_model_from_opendap`](./api_reference/generated/geost.read_model_from_opendap.rst)
- [`geost.read_geotop_netcdf`](./api_reference/generated/geost.read_geotop_netcdf.rst)
- [`geost.read_geotop_from_opendap`](./api_reference/generated/geost.read_geotop_from_opendap.rst)
- [`geost.read_regis_netcdf`](./api_reference/generated/geost.read_regis_netcdf.rst)
- [`geost.read_regis_from_opendap`](./api_reference/generated/geost.read_regis_from_opendap.rst)
- [`geotop_strat_units`](./api_reference/generated/geost.bro.geotop_strat_units.rst) and [`geotop_lithok_units`](./api_reference/generated/geost.bro.geotop_lithok_units.rst) for analyses and metadata selections with BRO GeoTOP (see the [User guide](./user_guide/bro_geotop.ipynb))
- [`regis_units`](./api_reference/generated/geost.bro.regis_units.rst) for generic metadata selections from REGIS II
- [`add_model_data`](./api_reference/generated/geost.base.Collection.add_model_data.rst) method to add information from a voxelmodel or layermodel to survey data (see [Examples](./examples/combine_geotop_with_cpts.ipynb))
- [`aggregate_consecutive_layers`](./api_reference/generated/geost.base.Collection.aggregate_consecutive_layers.rst) method in `Collection` and `.gst` accessor
- [`compute_discretized_fractions`](./api_reference/generated/geost.base.Collection.compute_discretized_fractions.rst) method in `Collection` and `.gst` accessor
- [`find_point_pairs`](./api_reference/generated/geost.base.Collection.find_point_pairs.rst) method in `Collection` and `.gst` accessor
- [`merge_sorted`](./api_reference/generated/geost.accessor.GeostFrame.merge_sorted.rst) method in `.gst` accessor
- [`add_columns`](./api_reference/generated/geost.base.Collection.add_columns.rst) method in `Collection`
- [`calculate_gradient`](./api_reference/generated/geost.base.Collection.calculate_gradient.rst) method in `Collection` and `.gst` accessor
- [`calculate_mid_depth`](./api_reference/generated/geost.accessor.GeostFrame.calculate_mid_depth.rst) method in `.gst` accessor
- [`segmentize_by_gradient`](./api_reference/generated/geost.base.Collection.segmentize_by_gradient.rst) method in `Collection` and `.gst` accessor
- [`to_geopackage_3d`](./api_reference/generated/geost.base.Collection.to_geopackage_3d.rst) method in `Collection` and `.gst` accessor for easy visualization and data inspection capability, for instance in QGIS's elevation profile tool
- Added option to use grids as upper and lower bounds in [`slice_depth_interval`](./api_reference/generated/geost.base.Collection.slice_depth_interval.rst)

**Removed**
- `VoxelModel` and `GeoTop` objects, have been replaced by the Xarray extension and dedicated read functions (see the [User guide](./user_guide/data_structures.ipynb#model-data))
- `StratGeotop` and `Lithology` enums for analyses with BRO GeoTOP, have been replaced by `geotop_strat_units` and `geotop_lithok_units`

## v0.5.0

Update to accessors, collections, reference systems and data validation resulting in a
much more unified and flexible approach to subsurface data. Most important changes are:

- `gsthd` and `gstda` accessors were replaced by a single `gst` accessor. [Data structures](./user_guide/data_structures.ipynb) and [Survey data](./user_guide/survey_data.ipynb) sections.
- `BoreholeCollection` and `CptCollection` replaced by generic `Collection`.
- Generic `read_table` replaces `read_borehole_table` and `read_cpt_table` functions.
- `Collection.find_area_labels` replaced by `Collection.spatial_join`.
- Added `set_crs`, `to_crs`, `set_vertical_datum` and `to_vertical_datum` to replace `change_horizontal_reference` and `change_vertical_reference` in a `Collection`.
- Improved performance and features of data validation. See [Validation](./user_guide/validation.ipynb)

[**Full Changelog**](https://github.com/Deltares-research/geost/compare/0.4.2...0.5.0)

## v0.4.2

Replaced core header and data structures (e.g. `PointHeader`, `LayeredData`) in `Collection` instances by accessors on GeoDataFrames (header) and DataFrames (data). Now the header and data attributes of Collections have direct access to all Geopandas and Pandas methods. See the [GeoST accessors](./user_guide/data_structures.ipynb#using-geost-on-dataframes-gst-accessor) section in the User guide for detailed explanation of the new accessors. Other notable changes are Python 3.14 support and BHRGT grain size sample support in `geost.bro_api_read`

**Added**
- **Added** Python 3.14 support
- **Added** `geost.bro_api_read` now supports geotechnical borehole grainsize sample data: use "BHR-GT-samples" as object_type argument.
- **Added** `geost.bro_api_read` now supports selection bounding boxes and geometries in any coordinate reference system.
- **Added** `.gsthd` for Geopandas GeoDataFrames, see also [GeoST accessors](./user_guide/data_structures.ipynb#using-geost-on-dataframes-gst-accessor).
- **Added** `.gstda` for Pandas DataFrames, see also [GeoST accessors](./user_guide/data_structures.ipynb#using-geost-on-dataframes-gst-accessor).
- **Added** `VoxelModel.slice_depth_interval` to slice voxelmodels between specific depth intervals using single values or 1D/2D elevation grids.
- **Added** `VoxelModel.most_common` to determine the most common unit (i.e. value) and corresponding thickness at every x,y-location.
- **Added** `VoxelModel.value_counts` to determine the value counts of unique values in a
variable, in the total variable or along a specific dimension.
- **Added** `VoxelModel.from_opendap` for generic voxel models.
- **Added** option to skip data validation in Collections entirely by setting `geost.config.validation.SKIP = True`
- **Added** Added basic analysis functions to calculate percentiles and fractions of BHR-GT grainsize sample data.

**Other**
- Move `BoreholeCollection` and `CptCollection` to top-level import of package.
- Make Pyvista imports lazy to only import when used.
- Removed unused points in PyVista.UnstructuredGrid exports, reducing file size when saved to vtk file.
- Significantly sped up creation of geometries from x/y arrays in `geost.utils.dataframe_to_geodataframe` (e.g. used for creating headers from data)

[**Full Changelog**](https://github.com/Deltares-research/geost/compare/0.3.0...0.4.2)

## v0.3.0

Milestone update introducing improved integration with the BRO, 3D viewing/VTK features,
better data validation and configuration options.

**Added**
- **Added** XML file parsing functionality for BHR-P, BHR-G, BHR-GT, CPT and SFR objects
- **Added** `geost.bro_api_read` function to retrieve objects through the BRO REST API
- **Added** `VoxelModel.get_thickness` method
- **Added** `geost.config` module for global settings. See also the [Validation](./user_guide/validation.ipynb) section in the user guide.
- **Added** `LayeredData.to_pyvista_grid`, `DiscreteData.to_pyvista_grid` methods
- **Added** New user guide sections on XML parsing and data validation
- **Added** Example that showcases using the new `geost.bro_api_read` function
- **Added** Example that showcases creating thickness maps based on Voxel models
- **Added** Example that showcases new PyVista/VTK/3D export and viewing features

**Other**
- Renamed `VoxelModel.to_vtk` method to `VoxelModel.to_pyvista_grid` and changed behaviour (returns PyVista objects instead of writing a VTK file)
- Renamed `to_vtk` and `to_vtm` methods of LayeredData, DiscreteData and Collections to `to_pyvista_cylinders` and changed behaviour (returns PyVista objects instead of writing a VTK file)
- Changed to and integrated [Pandera](https://pandera.readthedocs.io/en/stable/) for dataframe validation
- License changed to GNU Lesser General Public License v3 (LGPLv3)

[**Full Changelog**](https://github.com/Deltares-research/geost/compare/0.2.9...0.3.0)

## v0.2.9

**Added**
- **Added** `VoxelModel.to_vtk` method
- **Added** `vtk.voxelmodel_to_pyvista_unstructured`

**Fixed**
- **Fixed** replace validation decorators with print statements by dedicated UserWarnings in data validation and other functions

[**Full Changelog**](https://github.com/Deltares-research/geost/compare/0.2.8...0.2.9)

## v0.2.8

**Added**
- **Added** generic reader for Geopackage files
- **Added** begin of reader for the "BRO CPT kenset" geopackage
- **Added** keyword arguments 'min_thickness' and 'min_depth' for method 'get_layer_top'

**Fixed**
- **Fixed** fix unintended loading of data in `GeoTop.from_opendap`
- **Fixed** use correct transformation of coordinates between lat,lon and x,y

**Other**
- Removed unnecessary transpose in `sample_along_line` for more generic behaviour

[**Full Changelog**](https://github.com/Deltares-research/geost/compare/0.2.6...0.2.8)

## v0.2.6

**Added**
- **Added** GeoST documentation and deployment of these docs on Github pages
- **Added** Voxel model support, including an implementation for GeoTOP (WIP)
- **Added** *CptCollection*, *DiscreteData* objects, including i/o and some basic analysis methods (WIP)
- **Added** Function *add_voxelmodel_variable* to add voxel model data to point data
- **Added** Data folder with example datasets, integrated with pooch
- **Added** Collection geopackage export of header and data
- **Added** Collection pickle export


**Fixed**
* **Fixed** *find_top_sand* function if no sand is present
* **Fixed** *find_area_labels* can now return multiple labels when passing an iterable of column names
* **Fixed** Newly added columns to the header are now preserved upon making selections and slices

[**Full Changelog**](https://github.com/Deltares-research/geost/compare/0.2.4...0.2.6)

## v0.2.4

**Added**
- **Added** export of BoreholeCollections to the Kingdom seismic interpretation software
- **Added** option to pass file location (instead of a Geodataframe) to the get_area_labels method

**Fixed**
* **Fixed** cumulative thickness returning NaN instead of 0 when queried layer is not present
* **Fixed** MergeError when calling a method that a header object multiple times
* **Fixed** multiple Pandas setting-on-copy-warnings
* **Fixed** QGis3D export not using the collection's CRS

[**Full Changelog**](https://github.com/Deltares-research/geost/compare/0.2.2...0.2.4)

## v0.2.2

**Added**
- **Added** support of MacOS and Linux operating systems
- **Added** dynamic package versioning
- **Added** validation check to prevent duplicated columns

**Fixed**
- **Fixed** icons in readme
- **Fixed** select_by_values slow copy behaviour for large datasets

[**Full Changelog**](https://github.com/Deltares-research/geost/compare/0.2.1...0.2.2)

## v0.2.1

**Added**

**Fixed**
- **Fixed** adjustment of z-coordinates when using read_borehole_table

[**Full Changelog**](https://github.com/Deltares-research/geost/compare/0.2.0...0.2.1)

## v0.2.0

- Initial release of GeoST on PyPi
