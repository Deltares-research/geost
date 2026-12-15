from typing import Annotated

import typer

app = typer.Typer(no_args_is_help=True)

OutputDir = Annotated[str, typer.Argument(help="Directory to store the result.")]
WriteFk = Annotated[
    bool,
    typer.Option(
        "--write-foreign-key-index",
        "-fk",
        help="Write foreign key indices on all tables.",
    ),
]
KeepZip = Annotated[
    bool,
    typer.Option(
        "--keep-zip-file",
        "-k",
        help="Keep the zip file downloaded from PDOK after extraction.",
    ),
]
TimeOut = Annotated[
    int,
    typer.Option(
        "--timeout",
        "-t",
        help="Timeout for downloading files.",
    ),
]
ChunkSize = Annotated[
    float,
    typer.Option(
        "--chunk-size",
        "-c",
        help="Size in megabytes (MB) of the chunks used to stream the download to disk.",
    ),
]


@app.command()
def download_bhrgt_geopackage(
    output_dir: OutputDir,
    write_foreign_key_index: WriteFk = False,
    keep_zip_file: KeepZip = False,
    timeout: TimeOut = 60,
    chunk_size_mb: ChunkSize = 1,
):
    """
    Download the BRO geotechnical borehole (BHR-GT) GeoPackage from PDOK.

    Creates an index on the BRO id and optionally on all foreign keys.

    Parameters
    ----------
    output_dir : Path
        Directory to save the GeoPackage in.
    write_foreign_key_index : bool, optional
        If True, also create an index on all foreign keys. The default is False.
    keep_zip_file : bool, optional
        If True, keep the downloaded zip file. The default is False.
    timeout : int, optional
        Timeout of the download request in seconds. The default is 60.
    chunk_size_mb : float, optional
        Size in megabytes (MB) of the chunks used to stream the download to disk. The
        default is 1.

    """
    from geost.download import pdok_geopackage

    typer.echo("Downloading BHR-GT geopackage")
    gpkg = pdok_geopackage.download(
        "BHR-GT",
        output_dir,
        delete_zip=not keep_zip_file,
        chunk_size_mb=chunk_size_mb,
        timeout=timeout,
    )

    typer.echo("Create index idx_bro_id")
    pdok_geopackage.create_bro_index(
        gpkg,
        'CREATE INDEX IF NOT EXISTS "idx_bro_id" ON "borehole_research" ("bro_id")',
    )

    if write_foreign_key_index:
        pdok_geopackage.write_fk_index(gpkg)

    typer.echo(f"Saved BHR-GT geopackage in {output_dir}")


@app.command()
def download_bhrg_geopackage(
    output_dir: OutputDir,
    write_foreign_key_index: WriteFk = False,
    timeout: TimeOut = 60,
    chunk_size_mb: ChunkSize = 1,
):
    """
    Download the BRO geological borehole (BHR-G) GeoPackage from PDOK.

    Creates an index on the BRO id and optionally on all foreign keys.

    Parameters
    ----------
    output_dir : Path
        Directory to save the GeoPackage in.
    write_foreign_key_index : bool, optional
        If True, also create an index on all foreign keys. The default is False.
    timeout : int, optional
        Timeout of the download request in seconds. The default is 60.
    chunk_size_mb : int, optional
        Size in megabytes (MB) of the chunks used to stream the download to disk. The
        default is 1.

    """
    from geost.download import pdok_geopackage

    typer.echo("Downloading BHR-G geopackage")
    gpkg = pdok_geopackage.download(
        "BHR-G", output_dir, timeout=timeout, chunk_size_mb=chunk_size_mb
    )

    typer.echo("Create index idx_bro_id")
    pdok_geopackage.create_bro_index(
        gpkg,
        'CREATE INDEX IF NOT EXISTS "idx_bro_id" ON "borehole_research" ("bro_id")',
    )

    if write_foreign_key_index:
        pdok_geopackage.write_fk_index(gpkg)

    typer.echo(f"Saved BHR-G geopackage in {output_dir}")


@app.command()
def download_bhrp_geopackage(
    output_dir: OutputDir,
    write_foreign_key_index: WriteFk = False,
    keep_zip_file: KeepZip = False,
    timeout: TimeOut = 60,
    chunk_size_mb: ChunkSize = 1,
):
    """
    Download the BRO pedological borehole (BHR-P) GeoPackage from PDOK.

    Creates an index on the BRO id and optionally on all foreign keys.

    Parameters
    ----------
    output_dir : Path
        Directory to save the GeoPackage in.
    write_foreign_key_index : bool, optional
        If True, also create an index on all foreign keys. The default is False.
    keep_zip_file : bool, optional
        If True, keep the downloaded zip file. The default is False.
    timeout : int, optional
        Timeout of the download request in seconds. The default is 60.
    chunk_size_mb : int, optional
        Size in megabytes (MB) of the chunks used to stream the download to disk. The
        default is 1.

    """
    from geost.download import pdok_geopackage

    typer.echo("Downloading BHR-P geopackage")
    gpkg = pdok_geopackage.download(
        "BHR-P",
        output_dir,
        delete_zip=not keep_zip_file,
        timeout=timeout,
        chunk_size_mb=chunk_size_mb,
    )

    typer.echo("Create index idx_bro_id")
    pdok_geopackage.create_bro_index(
        gpkg,
        'CREATE INDEX IF NOT EXISTS "idx_bro_id" ON "borehole_research" ("bro_id")',
    )

    if write_foreign_key_index:
        pdok_geopackage.write_fk_index(gpkg)

    typer.echo(f"Saved BHR-P geopackage in {output_dir}")


@app.command()
def download_cpt_geopackage(
    output_dir: OutputDir,
    write_foreign_key_index: WriteFk = False,
    keep_zip_file: KeepZip = False,
    timeout: TimeOut = 60,
    chunk_size_mb: ChunkSize = 32,
):
    """
    Download the BRO cone penetration test (CPT) GeoPackage from PDOK.

    Creates an index on the BRO id (of the "geotechnical_cpt_survey" table) and
    optionally on all foreign keys.

    Parameters
    ----------
    output_dir : Path
        Directory to save the GeoPackage in.
    write_foreign_key_index : bool, optional
        If True, also create an index on all foreign keys. The default is False.
    keep_zip_file : bool, optional
        If True, keep the downloaded zip file. The default is False.
    timeout : int, optional
        Timeout of the download request in seconds. The default is 60.
    chunk_size_mb : int, optional
        Size in megabytes (MB) of the chunks used to stream the download to disk. The
        default is 32.

    """
    from geost.download import pdok_geopackage

    typer.echo("Downloading CPT geopackage")
    gpkg = pdok_geopackage.download(
        "CPT",
        output_dir,
        delete_zip=not keep_zip_file,
        timeout=timeout,
        chunk_size_mb=chunk_size_mb,
    )

    typer.echo("Create index idx_bro_id")
    pdok_geopackage.create_bro_index(
        gpkg,
        'CREATE INDEX IF NOT EXISTS "idx_bro_id" ON "geotechnical_cpt_survey" ("bro_id")',
    )

    if write_foreign_key_index:
        pdok_geopackage.write_fk_index(gpkg)

    typer.echo(f"Saved CPT geopackage in {output_dir}")


@app.command()
def download_sfr_geopackage(
    output_dir: OutputDir,
    keep_zip_file: KeepZip = False,
    timeout: TimeOut = 60,
    chunk_size_mb: ChunkSize = 1,
):
    """
    Download the BRO soil face research (SFR) GeoPackage from PDOK.

    Parameters
    ----------
    output_dir : Path
        Directory to save the GeoPackage in.
    keep_zip_file : bool, optional
        If True, keep the downloaded zip file. The default is False.
    timeout : int, optional
        Timeout of the download request in seconds. The default is 60.
    chunk_size_mb : int, optional
        Size in megabytes (MB) of the chunks used to stream the download to disk. The
        default is 1.

    """
    from geost.download import pdok_geopackage

    typer.echo("Downloading SFR geopackage")
    pdok_geopackage.download(
        "SFR",
        output_dir,
        delete_zip=not keep_zip_file,
        timeout=timeout,
        chunk_size_mb=chunk_size_mb,
    )
    typer.echo(f"Saved SFR geopackage in {output_dir}")
