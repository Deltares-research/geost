from pathlib import Path

import geopandas as gpd
import pandas as pd
import pytest
import xarray as xr

import geost

pytestmark = pytest.mark.xfail(
    reason="Will fail in CI because pooch data can only be found from main branch",
    run=True,
)


@pytest.mark.unittest
def test_boreholes_usp():
    boreholes = geost.data.boreholes_usp()
    assert isinstance(boreholes, geost.Collection)
    boreholes = geost.data.boreholes_usp(pandas=True)
    assert isinstance(boreholes, pd.DataFrame)
    as_filepath = geost.data.boreholes_usp(return_filepath=True)
    assert isinstance(as_filepath, Path)


@pytest.mark.unittest
def test_cpts_usp():
    cpts = geost.data.cpts_usp()
    assert isinstance(cpts, geost.Collection)
    cpts = geost.data.cpts_usp(pandas=True)
    assert isinstance(cpts, pd.DataFrame)
    as_filepath = geost.data.cpts_usp(return_filepath=True)
    assert isinstance(as_filepath, Path)


@pytest.mark.unittest
def test_geotop_usp():
    gtp = geost.data.geotop_usp()
    assert isinstance(gtp, xr.Dataset)
    as_filepath = geost.data.geotop_usp(return_filepath=True)
    assert isinstance(as_filepath, Path)


@pytest.mark.unittest
def test_bhrg_bro():
    bhrg = geost.data.bhrg_bro()
    assert isinstance(bhrg, Path)
    assert bhrg.is_file()


@pytest.mark.unittest
def test_dike_section():
    dike = geost.data.dike_section()
    assert isinstance(dike, gpd.GeoDataFrame)


@pytest.mark.unittest
def test_nllat():
    nllat = geost.data.nllat()
    assert isinstance(nllat, xr.DataArray)
