# BRO datasets from PDOK

The BRO publishes complete datasets as GeoPackages on [PDOK](https://www.pdok.nl). GeoST can
download these for you, either from the command line or from Python. Working with a local
GeoPackage is much faster than requesting objects one by one from the BRO API, and allows
filtering on a bounding box or BRO id while reading.

## Available datasets

| Dataset                    | Type     | Command                           | Estimated file size |
| -------------------------- | -------- | --------------------------------- | ------------------- |
| Geotechnical boreholes     | `BHR-GT` | `geost download-bhrgt-geopackage` | 2.7 GiB             |
| Geological boreholes       | `BHR-G`  | `geost download-bhrg-geopackage`  | 150 MiB             |
| Pedological boreholes      | `BHR-P`  | `geost download-bhrp-geopackage`  | 560 MiB             |
| Cone penetration tests     | `CPT`    | `geost download-cpt-geopackage`   | 30 GiB              |
| Soil face research (wall)  | `SFR`    | `geost download-sfr-geopackage`   | 10 MiB              |

## Command line

Installing GeoST also installs the `geost` command. Every download command takes the output
directory as argument:

```
geost download-bhrg-geopackage data/bro
```

The download link is looked up in the PDOK ATOM feed, the file is downloaded to the output
directory (created if needed) and, if it is a zip file, the `.gpkg` is extracted.
Afterwards an index on `bro_id` is created to speed up queries (not for SFR). Use
`geost --help` or `geost <command> --help` to list all commands and options.

| Option                             | Description                                                                              |
| ---------------------------------- | ---------------------------------------------------------------------------------------- |
| `--write-foreign-key-index`, `-fk` | Also write indices on all foreign keys. Recommended: speeds up joins and queries, but increases file size (not available for SFR). |
| `--keep-zip-file`, `-k`            | Keep the downloaded zip after extraction (not available for BHR-G).                      |
| `--timeout`, `-t`                  | Timeout in seconds for the download request. Default is 60.                              |
| `--chunk-size`, `-c`               | Size in megabytes of the chunks used to stream the download. Default is 1 MiB (32 MiB for CPT). |

```
geost download-cpt-geopackage data/bro -fk -k -t 120
```

```{note}
The files can be large, so make sure you have enough disk space. Increase the timeout when
your connection is slow.
```

## Python

The same functionality is available from Python:

```python
from geost.download import pdok_geopackage

gpkg = pdok_geopackage.download("BHR-G", "data/bro")  # returns the path to the .gpkg
pdok_geopackage.create_bro_index(
    gpkg,
    'CREATE INDEX IF NOT EXISTS "idx_bro_id" ON "borehole_research" ("bro_id")',
)
pdok_geopackage.write_fk_index(gpkg)  # optional
```

## Reading a downloaded GeoPackage

### BHR-G

BHR-G GeoPackages can be read directly into a GeoST {class}`~geost.base.Collection`, with
optional filtering on BRO ids and/or a bounding box:

```python
import geost

collection = geost.read_bhrg_geopackage("data/bro/bhrg.gpkg")

# Only read what you need
collection = geost.read_bhrg_geopackage(
    "data/bro/bhrg.gpkg",
    bbox=(120_000, 480_000, 125_000, 485_000),
    bbox_crs=28992,  # Geopackage CRS is ETRS89
)
collection = geost.read_bhrg_geopackage(
    "data/bro/bhrg.gpkg", bro_ids=["BHR000000012345"]
)
```

For more control, the individual tables can be read with the functions in
`geost.io.pdok_geopackage.bhrg`:

```python
from geost.io.pdok_geopackage import bhrg

header = bhrg.read_header(
    "data/bro/bhrg.gpkg", bbox=(120_000, 480_000, 125_000, 485_000), bbox_crs=28992
)
layers = bhrg.read_layers(
    "data/bro/bhrg.gpkg", sql_filter="br.bro_id = 'BHR000000012345'"
)
groundwater = bhrg.read_groundwater_levels("data/bro/bhrg.gpkg")
fractions = bhrg.read_fraction_distributions("data/bro/bhrg.gpkg", kind="standard")
```

### BHR-GT

BHR-GT GeoPackages are read in the same way with {func}`geost.read_bhrgt_geopackage`. The layers
include the soil and grain shape properties. Other tables, such as interval data (as a dictionary
of DataFrames) and particle size distributions, are available in `geost.io.pdok_geopackage.bhrgt`:

```python
import geost
from geost.io.pdok_geopackage import bhrgt

collection = geost.read_bhrgt_geopackage("data/bro/bhrgt.gpkg")

intervals = bhrgt.read_interval_data("data/bro/bhrgt.gpkg", read_geometry=False)
water_content = intervals["water_content"]
distributions = bhrgt.read_particle_distributions(
    "data/bro/bhrgt.gpkg", kind="detailed"
)
```

### BHR-P

BHR-P GeoPackages are read with {func}`geost.read_bhrp_geopackage`. The layers include the soil
type and fraction distribution. Layer components (horizons) with identical boundaries are
collapsed into one layer and a warning is raised; use `bhrp.read_layers` to get all components.
Other tables, such as the sample analysis data (as a dictionary
of DataFrames) and particle size distributions, are available in `geost.io.pdok_geopackage.bhrp`:

```python
import geost
from geost.io.pdok_geopackage import bhrp

collection = geost.read_bhrp_geopackage("data/bro/bhrp.gpkg")

layers = bhrp.read_layers("data/bro/bhrp.gpkg", read_geometry=False)
intervals = bhrp.read_interval_data("data/bro/bhrp.gpkg", read_geometry=False)
dry_bulk_density = intervals["dry_bulk_density"]
```

### CPT

CPT GeoPackages are read in the same way with {func}`geost.read_cpt_geopackage`, which returns
a Collection with the measurements as data. The individual tables, including the zero load
measurements and dissipation test results, are available in `geost.io.pdok_geopackage.cpt`:

```python
import geost
from geost.io.pdok_geopackage import cpt

collection = geost.read_cpt_geopackage("data/bro/cpt.gpkg", bro_ids=["CPT000000012345"])

# List the parameters that can be used to filter CPTs
cpt.list_available_parameters("data/bro/cpt.gpkg")

# Only CPTs that measured specific parameters
collection = geost.read_cpt_geopackage(
    "data/bro/cpt.gpkg",
    with_parameters=["cone_resistance", "friction_ratio", "pore_pressure_u2"],
    parameter_match="all",  # use parameter_match="any" for at least one
)

header = cpt.read_header("data/bro/cpt.gpkg")
data = cpt.read_data("data/bro/cpt.gpkg", sql_filter="gcs.bro_id = 'CPT000000012345'")
zero_load = cpt.read_zero_load_measurements("data/bro/cpt.gpkg")
dissipation = cpt.read_dissipation_test_result("data/bro/cpt.gpkg")
```
