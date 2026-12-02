import geopandas as gpd
import pytest
from numpy.testing import assert_array_almost_equal
from pyproj import CRS
from shapely.geometry import Point

from geost.io.pdok_geopackage._util import combine_sql_filters, convert_bbox, get_crs

BBOX_RD = (100000, 400000, 101000, 401000)


@pytest.fixture(scope="module")
def gpkg(tmp_path_factory):
    path = tmp_path_factory.mktemp("gpkg") / "points.gpkg"
    gdf = gpd.GeoDataFrame(
        {"id": [1, 2]}, geometry=[Point(100000, 400000), Point(0, 300000)], crs=28992
    )
    gdf.to_file(path, layer="points", driver="GPKG")
    return path


@pytest.fixture(scope="module")
def gpkg_no_crs(tmp_path_factory):
    path = tmp_path_factory.mktemp("gpkg") / "no_crs.gpkg"
    gpd.GeoDataFrame({"id": [1]}, geometry=[Point(1, 1)]).to_file(
        path, layer="points", driver="GPKG"
    )
    return path


@pytest.mark.unittest
def test_get_crs(gpkg):
    assert CRS.from_user_input(get_crs(gpkg, "points")) == CRS.from_epsg(28992)


@pytest.mark.unittest
def test_get_crs_without_crs(gpkg_no_crs):
    assert get_crs(gpkg_no_crs, "points") is None


@pytest.mark.parametrize("bbox_crs", [28992, "EPSG:28992", CRS.from_epsg(28992)])
def test_convert_bbox_same_crs_returns_bbox(gpkg, bbox_crs):
    assert convert_bbox(BBOX_RD, bbox_crs, gpkg, "points") == BBOX_RD


@pytest.mark.unittest
def test_convert_bbox_layer_without_crs_returns_bbox(gpkg_no_crs):
    assert convert_bbox(BBOX_RD, 28992, gpkg_no_crs, "points") == BBOX_RD


@pytest.mark.unittest
def test_convert_bbox(gpkg):
    bbox_wgs84 = (5.0, 52.0, 5.1, 52.1)
    result = convert_bbox(bbox_wgs84, 4326, gpkg, "points")
    assert_array_almost_equal(
        result,
        [128410.08537081015, 445774.6424041781, 135321.21812639208, 456932.2450659604],
    )


@pytest.mark.unittest
def test_convert_bbox_uses_lon_lat_order(gpkg):
    minx, miny, _, _ = convert_bbox(
        (5.387, 52.155, 5.388, 52.156), 4326, gpkg, "points"
    )

    assert 150000 < minx < 160000
    assert 460000 < miny < 470000


@pytest.mark.parametrize(
    "filters, expected",
    [
        ((None, ""), None),
        (("a = 1", None), "(a = 1)"),
        (("WHERE a = 1", " b = 2 "), "(a = 1) AND (b = 2)"),
    ],
)
def test_combine_sql_filters(filters, expected):
    assert combine_sql_filters(*filters) == expected
