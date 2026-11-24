"""Test `pyvista-zstd` library."""

from __future__ import annotations

import ast
import json
from pathlib import Path
import re
import subprocess
import sys
from typing import TYPE_CHECKING
import warnings

import numpy as np
import pytest
import pyvista as pv
from pyvista.core.composite import MultiBlock
from pyvista.core.datasetattributes import DataSetAttributes
from pyvista.core.grid import ImageData
from pyvista.core.grid import RectilinearGrid
from pyvista.core.pointset import ExplicitStructuredGrid
from pyvista.core.pointset import PointSet
from pyvista.core.pointset import PolyData
from pyvista.core.pointset import StructuredGrid
from pyvista.core.pointset import UnstructuredGrid

import pyvista_zstd
from pyvista_zstd import _capi
from pyvista_zstd import pyvista_zstd as impl

if TYPE_CHECKING:
    from pyvista.core.dataset import DataSet


TEST_DATA_DIR = Path(__file__).parent / "test_data"
LEGACY_ZVTK_FIXTURE = TEST_DATA_DIR / "legacy_sphere.zvtk"
SPHERE_FILE_VERSION_0_FIXTURE = TEST_DATA_DIR / "sphere_file_version_0.pv"
ESGRID_BLOCKING_0_5_0_FIXTURE = TEST_DATA_DIR / "esgrid_blocking_0_5_0.pv"
ESGRID_NO_BLOCKING_0_5_0_FIXTURE = TEST_DATA_DIR / "esgrid_no_blocking_0_5_0.pv"
ESGRID_LONE_BLOCK_I_0_5_0_FIXTURE = TEST_DATA_DIR / "esgrid_lone_block_i_0_5_0.pv"
SGRID_0_5_0_FIXTURE = TEST_DATA_DIR / "sgrid_0_5_0.pv"


def _expected_fixture_sphere() -> PolyData:
    """Rebuild the dataset the committed legacy fixtures were generated from."""
    sphere = pv.Sphere(theta_resolution=8, phi_resolution=8)
    sphere.point_data["scalars"] = np.arange(sphere.n_points, dtype=np.float32)
    sphere.cell_data["ids"] = np.arange(sphere.n_cells, dtype=np.int32)
    return sphere


def populate_data(ds: DataSet) -> None:
    """Supply point, cell, and field data to any dataset."""
    rng = np.random.default_rng()

    # point data
    n_points = ds.n_points

    pd = ds.point_data
    pd["int8_data"] = rng.integers(-128, 127, n_points, dtype=np.int8)
    pd["int16_data"] = rng.integers(-32768, 32767, n_points, dtype=np.int16)
    pd["int32_data"] = rng.integers(-2147483648, 2147483647, n_points, dtype=np.int32)
    pd["int64_data"] = rng.integers(-9223372036854775808, 9223372036854775807, n_points, dtype=np.int64)
    pd["uint8_data"] = rng.integers(0, 255, n_points, dtype=np.uint8)
    pd["uint16_data"] = rng.integers(0, 65535, n_points, dtype=np.uint16)
    pd["uint32_data"] = rng.integers(0, 4294967295, n_points, dtype=np.uint32)
    pd["uint64_data"] = rng.integers(0, 18446744073709551615, n_points, dtype=np.uint64)
    pd["float32_data"] = rng.random(n_points, dtype=np.float32)
    pd["float64_data"] = rng.random(n_points, dtype=np.float64)

    # cell data
    n_cells = ds.n_cells
    if n_cells:
        cd = ds.cell_data
        cd["int32_data"] = rng.integers(-2147483648, 2147483647, n_cells, dtype=np.int32)
        cd["float64_data"] = rng.random(n_cells, dtype=np.float64)

    # point data
    scalars_name = "scalars"
    ds.point_data.set_array(np.arange(ds.n_points), scalars_name)
    ds.point_data.active_scalars_name = scalars_name

    vectors_name = "vectors"
    ds.point_data.set_array(rng.random((ds.n_points, 3)), vectors_name)
    ds.point_data.active_vectors_name = vectors_name

    textures_name = "textures"
    ds.point_data.set_array(rng.random((ds.n_points, 2)), textures_name)
    ds.point_data.active_texture_coordinates_name = textures_name

    normals_name = "normals"
    ds.point_data.set_array(rng.random((ds.n_points, 3)), normals_name)
    ds.point_data.active_normals_name = normals_name

    # cell data
    if n_cells:
        scalars_name = "scalars"
        ds.cell_data.set_array(np.arange(ds.n_cells), scalars_name)
        ds.cell_data.active_scalars_name = scalars_name

        vectors_name = "vectors"
        ds.cell_data.set_array(rng.random((ds.n_cells, 3)), vectors_name)
        ds.cell_data.active_vectors_name = vectors_name

        textures_name = "textures"
        ds.cell_data.set_array(rng.random((ds.n_cells, 2)), textures_name)
        ds.cell_data.active_texture_coordinates_name = textures_name

        normals_name = "normals"
        ds.cell_data.set_array(rng.random((ds.n_cells, 3)), normals_name)
        ds.cell_data.active_normals_name = normals_name

    # field data
    n = 10  # arbitrary size for field data
    ds.field_data["int32_field"] = np.arange(n, dtype=np.int32)
    ds.field_data["float64_field"] = rng.random(n, dtype=np.float64)
    ds.field_data["uint8_field"] = rng.integers(0, 255, n, dtype=np.uint8)


def test_ugrid(ugrid: UnstructuredGrid, tmp_path: Path) -> None:
    """Test unstructured grid round-trip (polyhedron-free, all VTK versions)."""
    populate_data(ugrid)

    tmp_filename = tmp_path / "ugrid.pv"
    pyvista_zstd.write(ugrid, tmp_filename)
    ugrid_out = pyvista_zstd.read(tmp_filename)

    assert ugrid.point_data == ugrid_out.point_data
    assert ugrid.cell_data == ugrid_out.cell_data
    assert ugrid.field_data == ugrid_out.field_data
    assert ugrid == ugrid_out


def test_ugrid_polyhedra(ugrid_polyhedra: UnstructuredGrid, tmp_path: Path) -> None:
    """Test unstructured grid containing polyhedra (VTK >= 9.4)."""
    populate_data(ugrid_polyhedra)

    tmp_filename = tmp_path / "ugrid.pv"
    pyvista_zstd.write(ugrid_polyhedra, tmp_filename)
    ugrid_out = pyvista_zstd.read(tmp_filename)

    assert ugrid_polyhedra.point_data == ugrid_out.point_data
    assert ugrid_polyhedra.cell_data == ugrid_out.cell_data
    assert ugrid_polyhedra.field_data == ugrid_out.field_data

    assert np.allclose(ugrid_polyhedra.polyhedron_faces, ugrid_out.polyhedron_faces)
    assert np.allclose(
        ugrid_polyhedra.polyhedron_face_locations,
        ugrid_out.polyhedron_face_locations,
    )

    assert ugrid_polyhedra == ugrid_out


@pytest.mark.parametrize("strip", [False, True])
def test_polydata(polydata: PolyData, tmp_path: Path, *, strip: bool) -> None:
    """Test unstructured grid."""
    # add in separate lines and vertices
    polydata.lines = [2, 0, 1, 2, 1, 2, 2, 8, 9]
    polydata.verts = [1, 0, 1, 1, 1, 2, 1, 3, 1, 4]
    if strip:
        polydata = polydata.strip()

    populate_data(polydata)

    tmp_filename = tmp_path / "polydata.pv"
    pyvista_zstd.write(polydata, tmp_filename)
    polydata_out = pyvista_zstd.read(tmp_filename)

    assert polydata.n_cells == polydata_out.n_cells
    assert polydata.n_strips == polydata_out.n_strips
    assert polydata.n_points == polydata_out.n_points

    assert polydata.point_data == polydata_out.point_data
    assert polydata.cell_data == polydata_out.cell_data
    assert polydata.field_data == polydata_out.field_data
    assert polydata == polydata_out


def test_imagedata(imagedata: ImageData, tmp_path: Path) -> None:
    """Test unstructured grid."""
    populate_data(imagedata)

    tmp_filename = tmp_path / "imagedata.pv"
    pyvista_zstd.write(imagedata, tmp_filename)
    imagedata_out = pyvista_zstd.read(tmp_filename)

    assert imagedata.n_cells == imagedata_out.n_cells
    assert imagedata.n_points == imagedata_out.n_points

    assert imagedata.dimensions == imagedata_out.dimensions
    assert imagedata.spacing == imagedata_out.spacing
    assert imagedata.origin == imagedata_out.origin
    assert np.allclose(imagedata.direction_matrix, imagedata_out.direction_matrix)
    assert imagedata.offset == imagedata_out.offset

    assert imagedata.point_data == imagedata_out.point_data
    assert imagedata.cell_data == imagedata_out.cell_data
    assert imagedata.field_data == imagedata_out.field_data
    assert imagedata == imagedata_out


def test_pointset(pointset: PointSet, tmp_path: Path) -> None:
    """Test compressing a pointset."""
    populate_data(pointset)

    tmp_filename = tmp_path / "pointset.pv"
    pyvista_zstd.write(pointset, tmp_filename)
    pointset_out = pyvista_zstd.read(tmp_filename)

    assert pointset.n_points == pointset_out.n_points

    assert pointset.point_data == pointset_out.point_data
    assert pointset.field_data == pointset_out.field_data
    assert pointset == pointset_out


def test_rectilineargrid(rgrid: RectilinearGrid, tmp_path: Path) -> None:
    """Test compressing a RectilinearGrid."""
    populate_data(rgrid)

    tmp_filename = tmp_path / "rgrid.pv"
    pyvista_zstd.write(rgrid, tmp_filename)
    rgrid_out = pyvista_zstd.read(tmp_filename)

    assert rgrid.dimensions == rgrid_out.dimensions
    assert rgrid.n_points == rgrid_out.n_points
    assert rgrid.n_cells == rgrid_out.n_cells

    assert np.array_equal(rgrid.x, rgrid_out.x)
    assert np.array_equal(rgrid.y, rgrid_out.y)
    assert np.array_equal(rgrid.z, rgrid_out.z)

    assert rgrid.point_data == rgrid_out.point_data
    assert rgrid.cell_data == rgrid_out.cell_data
    assert rgrid.field_data == rgrid_out.field_data
    assert rgrid == rgrid_out


def test_sgrid(sgrid: StructuredGrid, tmp_path: Path) -> None:
    """Test compressing a RectilinearGrid."""
    populate_data(sgrid)

    tmp_filename = tmp_path / "rgrid.pv"
    pyvista_zstd.write(sgrid, tmp_filename)
    sgrid_out = pyvista_zstd.read(tmp_filename)

    assert sgrid.dimensions == sgrid_out.dimensions
    assert sgrid.n_points == sgrid_out.n_points
    assert sgrid.n_cells == sgrid_out.n_cells

    assert np.array_equal(sgrid.x, sgrid_out.x)
    assert np.array_equal(sgrid.y, sgrid_out.y)
    assert np.array_equal(sgrid.z, sgrid_out.z)

    assert sgrid.point_data == sgrid_out.point_data
    assert sgrid.cell_data == sgrid_out.cell_data
    assert sgrid.field_data == sgrid_out.field_data
    assert sgrid == sgrid_out


def _make_offset_grid(ds_type: str) -> DataSet:
    """Return a 4x5x6 structured dataset of ``ds_type`` whose extent starts at (2, -1, 10)."""
    if ds_type == "ExplicitStructuredGrid":
        return _make_esgrid("extent_offset")
    image = pv.ImageData(dimensions=(4, 5, 6))
    grids = {
        "ImageData": image,
        "RectilinearGrid": image.cast_to_rectilinear_grid(),
        "StructuredGrid": image.cast_to_structured_grid(),
    }
    grid = grids[ds_type]
    grid.SetExtent(2, 5, -1, 3, 10, 15)
    return grid


@pytest.mark.parametrize("has_offset_property", [True, False])
@pytest.mark.parametrize("ds_type", ["ImageData", "RectilinearGrid", "StructuredGrid", "ExplicitStructuredGrid"])
def test_structured_offset_round_trip(
    ds_type: str,
    has_offset_property: bool,  # noqa: FBT001
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A structured dataset keeps an extent not starting at 0, whether or not pyvista gives it an offset."""
    grid = _make_offset_grid(ds_type)
    filename = tmp_path / "grid.pv"
    with monkeypatch.context() as patch:
        if has_offset_property and not hasattr(grid, "offset"):
            patch.setattr(type(grid), "offset", property(lambda self: self.GetExtent()[::2]), raising=False)
        elif not has_offset_property:
            # A property without a getter hides offset from hasattr wherever pyvista defines it.
            patch.setattr(type(grid), "offset", property(), raising=False)
        pyvista_zstd.write(grid, filename)

    out = pyvista_zstd.read(filename)
    assert type(out) is type(grid)
    assert out.GetExtent() == grid.GetExtent()
    np.testing.assert_array_equal(out.points, grid.points)
    np.testing.assert_array_equal(out.cell_centers().points, grid.cell_centers().points)


def test_read_sgrid_0_5_0_fixture() -> None:
    """Read a 4x5x6 StructuredGrid file written by ``pyvista-zstd==0.5.0``, which stores no offset."""
    sgrid = pv.ImageData(dimensions=(4, 5, 6)).cast_to_structured_grid()
    sgrid.point_data["point_ids"] = np.arange(sgrid.n_points, dtype=np.int32)

    sgrid_out = pyvista_zstd.read(SGRID_0_5_0_FIXTURE)
    assert sgrid_out.GetExtent() == (0, 3, 0, 4, 0, 5)
    assert sgrid == sgrid_out


def test_reader_array_selection(ugrid: UnstructuredGrid, tmp_path: Path) -> None:
    """Test Reader class with array sub-selection."""
    populate_data(ugrid)

    tmp_filename = tmp_path / "ugrid.pv"
    pyvista_zstd.write(ugrid, tmp_filename)

    reader = pyvista_zstd.Reader(tmp_filename)

    table = reader.show_frame_compression()
    assert "Point Data: int64_data" in table

    # by default, all arrays available
    assert reader.available_point_arrays
    assert reader.available_cell_arrays
    assert reader.available_field_arrays

    # restrict to one array from each category
    point_choice = next(iter(reader.available_point_arrays))
    cell_choice = next(iter(reader.available_cell_arrays))
    field_choice = next(iter(reader.available_field_arrays))

    reader.selected_point_arrays = {point_choice}
    assert reader.selected_point_arrays == {point_choice}
    reader.selected_cell_arrays = {cell_choice}
    assert reader.selected_cell_arrays == {cell_choice}
    reader.selected_field_arrays = {field_choice}
    assert reader.selected_field_arrays == {field_choice}

    out = reader.read()

    # only selected arrays must be present
    assert set(out.point_data.keys()) == {point_choice}
    assert set(out.cell_data.keys()) == {cell_choice}
    assert set(out.field_data.keys()) == {field_choice}

    # test with no arrays

    reader.selected_point_arrays = set()
    reader.selected_cell_arrays = set()
    reader.selected_field_arrays = set()

    out = reader.read()

    # only selected arrays must be present
    assert not out.point_data
    assert not out.cell_data
    assert not out.field_data

    # test wrong arrays
    with pytest.raises(ValueError, match=r"point array\(s\) are not available"):
        reader.selected_point_arrays = {"this is not a point array name"}
    with pytest.raises(ValueError, match=r"cell array\(s\) are not available"):
        reader.selected_cell_arrays = {"this is not a cell array name"}
    with pytest.raises(ValueError, match=r"field array\(s\) are not available"):
        reader.selected_field_arrays = {"this is not a field array name"}


@pytest.mark.parametrize(
    "ds_type",
    [
        ImageData,
        RectilinearGrid,
        PointSet,
        PolyData,
        UnstructuredGrid,
    ],
)
def test_empty_objects(ds_type: type[DataSet], tmp_path: Path) -> None:
    """Test reading/writing empty objects."""
    filename = tmp_path / f"{ds_type.__name__}.pv"
    ds = ds_type()
    pyvista_zstd.write(ds, filename)

    reader = pyvista_zstd.Reader(filename)
    out = reader.read()

    assert isinstance(out, type(ds))
    assert out.n_points == 0
    assert out.n_cells == 0
    assert not out.point_data
    assert not out.cell_data
    assert not out.field_data


def test_invalid_filename(ugrid: UnstructuredGrid, tmp_path: Path) -> None:
    """Test reading and writing with the wrong extension raises an error."""
    with pytest.raises(ValueError, match="Filename must end in"):
        pyvista_zstd.write(ugrid, tmp_path / "tmp.vtk")

    # ensure we can't read in the wrong file type
    vtk_file = tmp_path / "ugrid.vtk"
    ugrid.save(vtk_file)
    with pytest.raises(ValueError, match="Filename must end in"):
        pyvista_zstd.read(vtk_file)

    # even if it's corrupted
    renamed_file = vtk_file.with_suffix(".pv")
    vtk_file.rename(renamed_file)
    with pytest.raises(RuntimeError, match="File may be corrupted"):
        pyvista_zstd.read(renamed_file)

    empty_file = tmp_path / "empty.pv"
    with empty_file.open("wb") as fid:
        fid.write(b"\x00" * 1024)  # write 1 KB of zeros

    with pytest.raises(RuntimeError, match="File may be corrupted"):
        pyvista_zstd.read(empty_file)


def test_read_legacy_zvtk_fixture() -> None:
    """
    Read the committed ``.zvtk`` fixture produced by the retired package.

    ``tests/test_data/legacy_sphere.zvtk`` was generated by ``zvtk==0.1.1``
    from the dataset returned by :func:`_expected_fixture_sphere`. This test
    locks in that pyvista-zstd can still decode that on-disk format and
    emits a deprecation warning steering users to re-save.
    """
    expected = _expected_fixture_sphere()

    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        out = pyvista_zstd.read(LEGACY_ZVTK_FIXTURE)

    future_warns = [wi for wi in w if issubclass(wi.category, FutureWarning)]
    assert any("legacy zvtk file" in str(wi.message) for wi in future_warns)
    assert out == expected
    assert np.array_equal(out.point_data["scalars"], expected.point_data["scalars"])
    assert np.array_equal(out.cell_data["ids"], expected.cell_data["ids"])


def test_legacy_zvtk_warning_visible_under_default_filters() -> None:
    """
    Ensure the legacy warning actually surfaces with Python's default filters.

    DeprecationWarning is ignored by default except when triggered from
    ``__main__``, which means end users reading legacy files in an IPython
    or script context would never see a hidden-by-default warning. This
    test catches a regression to that category by asserting the warning is
    visible under the real default filter state.
    """
    with warnings.catch_warnings(record=True) as w:
        warnings.resetwarnings()
        pyvista_zstd.read(LEGACY_ZVTK_FIXTURE)

    assert any("legacy zvtk file" in str(wi.message) for wi in w), (
        "Legacy-file warning did not surface under default warning filters. "
        "If the warning category was changed back to DeprecationWarning, "
        "it will be silently hidden from end users."
    )


def test_write_zvtk_emits_future_warning(tmp_path: Path) -> None:
    """
    Writing a ``.zvtk`` file emits a :class:`FutureWarning`.

    The legacy extension is still accepted so users can round-trip existing
    files, but the writer steers them toward the current ``.pv`` extension.
    """
    mesh = pv.Sphere()
    path = tmp_path / "sphere.zvtk"

    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        pyvista_zstd.write(mesh, path)

    future_warns = [wi for wi in w if issubclass(wi.category, FutureWarning)]
    assert any("legacy zvtk file" in str(wi.message) for wi in future_warns)
    assert path.exists()


def test_write_pv_does_not_warn(tmp_path: Path) -> None:
    """Writing a ``.pv`` file does not emit a :class:`FutureWarning`."""
    mesh = pv.Sphere()
    path = tmp_path / "sphere.pv"

    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        pyvista_zstd.write(mesh, path)

    assert not [wi for wi in w if issubclass(wi.category, FutureWarning)]


def test_read_file_version_0_pv_fixture() -> None:
    """
    Read the committed ``.pv`` fixture written before any format version bump.

    ``tests/test_data/sphere_file_version_0.pv`` is stamped ``file_version``
    0: no byte filter, no fixed-width cell sizes. Every release since has
    added one of those and moved the number, so what this locks in is that
    the additions stayed backwards compatible and the old layout still reads.
    """
    expected = _expected_fixture_sphere()

    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        out = pyvista_zstd.read(SPHERE_FILE_VERSION_0_FIXTURE)

    assert not [wi for wi in w if issubclass(wi.category, FutureWarning)]
    assert out == expected
    assert np.array_equal(out.point_data["scalars"], expected.point_data["scalars"])
    assert np.array_equal(out.cell_data["ids"], expected.cell_data["ids"])


def test_roundtrip_preserves_connectivity_dtype(ugrid: UnstructuredGrid, tmp_path: Path) -> None:
    """
    A round trip returns the connectivity dtype it was given.

    VTK's cell-array storage width is a property of the build, so asserting
    int64 outright would test the binding. What is asserted instead:
    ``force_int32=False`` does not change the dtype, ``force_int32=True``
    narrows it. Values are compared too.
    """
    populate_data(ugrid)

    tmp_filename = tmp_path / "ugrid.pv"
    source_dtype = ugrid.cell_connectivity.dtype

    pyvista_zstd.write(ugrid, tmp_filename, force_int32=False)
    ugrid_out = pyvista_zstd.read(tmp_filename)
    assert ugrid_out.cell_connectivity.dtype == source_dtype
    assert np.array_equal(ugrid_out.cell_connectivity, ugrid.cell_connectivity)

    pyvista_zstd.write(ugrid, tmp_filename, force_int32=True)
    ugrid_out = pyvista_zstd.read(tmp_filename)
    assert ugrid_out.cell_connectivity.dtype == np.int32
    assert np.array_equal(ugrid_out.cell_connectivity, ugrid.cell_connectivity)


def test_force_int32_declines_when_ids_do_not_fit() -> None:
    """
    ``force_int32`` must bound the values, not the array's length.

    A short cell array in a mesh with more than 2**31 points still holds ids
    that do not fit in int32, and ``astype`` wraps them silently. Asserted at
    the staging helper, since reaching it through :func:`pyvista_zstd.write`
    would need a mesh of 2 billion points.
    """
    connectivity = np.array([0, 1, np.iinfo(np.int32).max + 7], dtype=np.int64)
    offsets = np.array([0, 3], dtype=np.int64)

    int64_vtk = impl.vtkTypeInt64Array().GetDataType()
    cell_array = impl.vtkCellArray()
    cell_array.SetData(
        impl.numpy_to_vtk(offsets, deep=True, array_type=int64_vtk),
        impl.numpy_to_vtk(connectivity, deep=True, array_type=int64_vtk),
    )

    arrays: dict[str, np.ndarray] = {}
    impl._add_cell_array("ds", arrays, "cells", cell_array, {}, force_int32=True)  # noqa: SLF001

    stored = arrays["dscells_connectivity"]
    assert stored.dtype == np.int64, "an id past int32 was narrowed anyway"
    assert np.array_equal(stored, connectivity)


def test_file_version_constant_does_not_gate_reads(ugrid: UnstructuredGrid, tmp_path: Path) -> None:
    """
    ``FILE_VERSION`` is published documentation, not the thing that refuses a file.

    The ceiling lives in the core, so lowering the Python constant below every
    real version must not make a readable file unreadable. The refusal itself
    is exercised in ``test_shuffle.py``.
    """
    filename = tmp_path / "future.pv"
    pyvista_zstd.write(ugrid, filename)

    orig_version = pyvista_zstd.pyvista_zstd.FILE_VERSION
    pyvista_zstd.pyvista_zstd.FILE_VERSION = -1
    try:
        recovered = pyvista_zstd.read(filename)
    finally:
        pyvista_zstd.pyvista_zstd.FILE_VERSION = orig_version

    assert recovered.n_points == ugrid.n_points
    assert recovered.n_cells == ugrid.n_cells


def test_reader_repr(ugrid: UnstructuredGrid, tmp_path: Path) -> None:
    """Test Reader class with array sub-selection."""
    populate_data(ugrid)

    tmp_filename = tmp_path / "ugrid.pv"
    pyvista_zstd.write(ugrid, tmp_filename)
    reader = pyvista_zstd.Reader(tmp_filename)
    repr_str = repr(reader)

    # check key metadata is mentioned
    assert str(tmp_filename) in repr_str
    assert type(ugrid).__name__ in repr_str
    assert str(ugrid.n_points) in repr_str
    assert str(ugrid.n_cells) in repr_str

    # check that some of the point/cell/field arrays are listed
    for arr_name in ugrid.point_data:
        assert arr_name in repr_str
    for arr_name in ugrid.cell_data:
        assert arr_name in repr_str
    for arr_name in ugrid.field_data:
        assert arr_name in repr_str

    ugrid.clear_data()
    tmp_filename = tmp_path / "ugrid-cleared.pv"
    pyvista_zstd.write(ugrid, tmp_filename)
    reader = pyvista_zstd.Reader(tmp_filename)
    repr_no_data_str = repr(reader)

    assert "Point arrays" not in repr_no_data_str
    assert "Cell arrays" not in repr_no_data_str
    assert "Field arrays" not in repr_no_data_str


def test_compression_level(tmp_path: Path) -> None:
    """Test setting compression level changes resulting file size."""
    tmp_filename = tmp_path / "tmp.pv"
    ds = ImageData(dimensions=(30, 30, 30)).cast_to_unstructured_grid()

    cell_bytes = ds.celltypes.nbytes + ds.cell_connectivity.nbytes + ds.offset.nbytes
    nbytes_orig = int(cell_bytes // 2) + ds.points.nbytes

    sizes = []
    for level in [-10, 10, 20]:
        pyvista_zstd.write(ds, tmp_filename, level=level)
        sizes.append(tmp_filename.stat().st_size)

    assert np.array_equal(np.sort(sizes)[::-1], sizes)
    assert (np.array(sizes) < nbytes_orig).all()


def test_multiblock(multi_block: MultiBlock, tmp_path: Path) -> None:
    """Test setting compression level changes resulting file size."""
    tmp_filename = tmp_path / "tmp.pv"
    for ds in multi_block:
        populate_data(ds)

    pyvista_zstd.write(multi_block, tmp_filename)
    multi_block_out = pyvista_zstd.read(tmp_filename)

    assert multi_block.keys() == multi_block_out.keys()
    assert multi_block == multi_block_out


def test_multiblock_reader_class(multi_block: MultiBlock, tmp_path: Path) -> None:
    """Test setting compression level changes resulting file size."""
    tmp_filename = tmp_path / "tmp.pv"
    for ds in multi_block:
        populate_data(ds)

    pyvista_zstd.write(multi_block, tmp_filename)
    reader = pyvista_zstd.Reader(tmp_filename)
    assert "MultiBlock" in repr(reader)

    table = reader.show_frame_compression()
    assert "Point Data: int64_data" in table

    # test selective reading
    for ii in range(len(multi_block)):
        assert reader[ii].read() == multi_block[ii]

    assert reader.read() == multi_block

    leaf_reader = reader[0]
    with pytest.raises(TypeError, match=r"Only MultiBlock nodes are indexable\."):
        _ = leaf_reader[0]

    with pytest.raises(TypeError, match=r"Only MultiBlock nodes have a length\."):
        len(leaf_reader)

    assert type(multi_block[0]).__name__ in repr(reader[0])


def test_multiblock_nested(multi_block_nested: MultiBlock, tmp_path: Path) -> None:
    """Test reading a nested MultiBlock hierarchy."""
    tmp_filename = tmp_path / "tmp_nested.pv"
    for ds in multi_block_nested:
        if isinstance(ds, MultiBlock):
            for sub_ds in ds:
                populate_data(sub_ds)
        else:
            populate_data(ds)

    pyvista_zstd.write(multi_block_nested, tmp_filename)

    multi_block_out = pyvista_zstd.read(tmp_filename)
    assert multi_block_out == multi_block_nested

    reader = pyvista_zstd.Reader(tmp_filename)

    # Check top-level MultiBlock hierarchy (one for dataset type, 4 in hierarchy
    n_expected = 5
    assert repr(reader).count("MultiBlock") == n_expected

    # Test selective reading of top-level blocks
    for ii in range(len(reader._ds_reader)):  # noqa: SLF001
        top_block = reader[ii].read()
        expected_block = multi_block_nested[ii]
        assert top_block == expected_block

    assert len(multi_block_nested)

    # Test recursive reading of nested blocks
    for ii, child_reader in enumerate(reader._ds_reader._children):  # noqa: SLF001
        if isinstance(multi_block_nested[ii], MultiBlock):
            nested_reader = child_reader
            for jj in range(len(nested_reader)):
                nested_ds = nested_reader[jj].read()
                expected_ds = multi_block_nested[ii][jj]
                assert nested_ds == expected_ds

    # Read entire hierarchy
    full_ds = reader.read()
    assert full_ds == multi_block_nested


def test_multiblock_empty(multi_block: MultiBlock, tmp_path: Path) -> None:
    """Test that an empty multiblock is encoded correctly."""
    tmp_filename = tmp_path / "tmp.pv"
    multi_block.append(MultiBlock([None]))

    pyvista_zstd.write(multi_block, tmp_filename)
    multi_block_out = pyvista_zstd.read(tmp_filename)

    assert multi_block.keys() == multi_block_out.keys()
    if pv.vtk_version_info >= (9, 4):
        # Deep equality of MultiBlock containing a nested empty MultiBlock
        # crashes/regresses on VTK < 9.4 due to a VTK PolyData equality bug
        # exposed by int32/int64 connectivity dtype mismatch from
        # ``force_int32=True``. The data still round-trips correctly.
        assert multi_block == multi_block_out

    reader = pyvista_zstd.Reader(tmp_filename)
    assert "None" in repr(reader)
    assert reader[-1][0].read() is None


def test_multiblock_duplicate(ugrid: UnstructuredGrid, tmp_path: Path) -> None:
    """Ensure duplicate blocks save correctly."""
    tmp_filename = tmp_path / "tmp.pv"
    mblock = MultiBlock([ugrid, ugrid])
    assert mblock[0] is mblock[1]

    pyvista_zstd.write(mblock, tmp_filename)
    mblock_out = pyvista_zstd.read(tmp_filename)

    assert mblock_out[0] is mblock_out[1]


def test_multiblock_duplicate_is_indexable(ugrid: UnstructuredGrid, tmp_path: Path) -> None:
    """
    A repeated block is still two slots when reached through the reader index.

    The hierarchy is keyed by dataset UID, so a dataset referenced twice
    shares one; building child readers from that mapping would lose the
    repeat.
    """
    source = MultiBlock([ugrid, ugrid])
    tmp_filename = tmp_path / "tmp.pv"
    pyvista_zstd.write(source, tmp_filename)

    reader = pyvista_zstd.Reader(tmp_filename)
    assert len(reader) == source.n_blocks
    # Equal, not identical: sharing holds within one read, and these are two
    # calls. What is asserted here is that the second slot exists at all.
    assert reader[1].read() == reader[0].read()


def test_multiblock_two_empty_blocks(ugrid: UnstructuredGrid, tmp_path: Path) -> None:
    """Two empty blocks share the empty-dataset UID and must stay two blocks."""
    mblock = MultiBlock()
    mblock["a"] = None
    mblock["real"] = ugrid
    mblock["b"] = None

    tmp_filename = tmp_path / "tmp.pv"
    pyvista_zstd.write(mblock, tmp_filename)
    out = pyvista_zstd.read(tmp_filename)

    assert out.n_blocks == mblock.n_blocks
    assert [out.get_block_name(i) for i in range(out.n_blocks)] == ["a", "real", "b"]
    assert out["a"] is None
    assert out["b"] is None


USER_DICT = {"int": 1, "text": "x", "nested": {"list": [1.5, None, True]}}


@pytest.fixture(params=["scalar", "array"])
def one_value_strings(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> str:
    """
    Return one-value string field arrays as ``str`` or as one-element arrays.

    pyvista < 0.50 returns a string array set from a scalar, such as the user_dict,
    as ``str``; the ``"scalar"`` mode applies that to every one-value string array.
    """
    getitem = DataSetAttributes.__getitem__

    def patched(self: DataSetAttributes, key: str) -> np.ndarray | str:
        """Return the field arrays with one-value string arrays in the selected form."""
        value = getitem(self, key)
        if request.param == "scalar" and isinstance(value, np.ndarray) and value.dtype.kind == "U" and value.size == 1:
            return str(value.item())
        if request.param == "array" and isinstance(value, str):
            return pv.pyvista_ndarray(np.array([value]))
        return value

    monkeypatch.setattr(DataSetAttributes, "__getitem__", patched)
    return request.param


@pytest.mark.filterwarnings("error::pyvista.PyVistaDeprecationWarning")
@pytest.mark.usefixtures("one_value_strings")
def test_user_dict(polydata: PolyData, tmp_path: Path) -> None:
    """A dataset's user_dict survives a write and read."""
    polydata.user_dict.update(USER_DICT)
    tmp_filename = tmp_path / "tmp.pv"
    pyvista_zstd.write(polydata, tmp_filename)
    out = pyvista_zstd.read(tmp_filename)

    assert out.user_dict == polydata.user_dict == USER_DICT
    stored = pyvista_zstd.read_array(tmp_filename, "_PYVISTA_USER_DICT")
    assert stored.shape == (1,)
    assert stored.dtype.kind == "U"
    info = pyvista_zstd.Reader(tmp_filename)._ds_metadata.field_data_keys["_PYVISTA_USER_DICT"]  # noqa: SLF001
    assert tuple(info.shape) == stored.shape


@pytest.mark.filterwarnings("error::pyvista.PyVistaDeprecationWarning")
@pytest.mark.usefixtures("one_value_strings")
def test_user_dict_multiblock(multi_block: MultiBlock, tmp_path: Path) -> None:
    """The user_dict of a MultiBlock and of each of its blocks survives a write and read."""
    multi_block.user_dict.update(USER_DICT)
    for i, ds in enumerate(multi_block):
        ds.user_dict.update(USER_DICT, index=i)
    tmp_filename = tmp_path / "tmp.pv"
    pyvista_zstd.write(multi_block, tmp_filename)
    out = pyvista_zstd.read(tmp_filename)

    assert out.user_dict == multi_block.user_dict == USER_DICT
    info = pyvista_zstd.Reader(tmp_filename)._ds_metadata.field_data_keys["_PYVISTA_USER_DICT"]  # noqa: SLF001
    assert tuple(info.shape) == (1,)
    for i, (ds, ds_out) in enumerate(zip(multi_block, out, strict=True)):
        assert ds_out.user_dict == ds.user_dict == {**USER_DICT, "index": i}


def _multiblock_with_field_data(polydata: PolyData) -> MultiBlock:
    inner = MultiBlock([polydata])
    inner.field_data["ints"] = np.arange(3, dtype=np.int16)
    inner.field_data["text"] = ["inner"]
    mblock = MultiBlock({"poly": polydata, "inner": inner})
    mblock.field_data["floats"] = np.linspace(0, 1, 4)
    mblock.field_data["names"] = ["a", "b"]
    return mblock


def _assert_field_data_equal(out: MultiBlock, expected: MultiBlock) -> None:
    assert out.field_data.keys() == expected.field_data.keys()
    for name in expected.field_data:
        assert type(out.field_data[name]) is type(expected.field_data[name])
        assert np.array_equal(out.field_data[name], expected.field_data[name])
        assert np.asarray(out.field_data[name]).dtype == np.asarray(expected.field_data[name]).dtype


def test_multiblock_field_data(polydata: PolyData, tmp_path: Path) -> None:
    """Field data on a MultiBlock and on a nested MultiBlock survives a write and read."""
    mblock = _multiblock_with_field_data(polydata)
    tmp_filename = tmp_path / "tmp.pv"
    pyvista_zstd.write(mblock, tmp_filename)
    out = pyvista_zstd.read(tmp_filename)

    _assert_field_data_equal(out, mblock)
    _assert_field_data_equal(out["inner"], mblock["inner"])
    assert not out["poly"].field_data

    reader = pyvista_zstd.Reader(tmp_filename)
    _assert_field_data_equal(reader[1].read(), mblock["inner"])
    assert "MultiBlock(children=2, field arrays: floats, names)" in repr(reader)
    assert "MultiBlock(children=1, field arrays: ints, text)" in repr(reader)


@pytest.mark.filterwarnings("error::pyvista.PyVistaDeprecationWarning")
@pytest.mark.usefixtures("one_value_strings")
def test_user_dict_nested_multiblock(polydata: PolyData, ugrid: UnstructuredGrid, tmp_path: Path) -> None:
    """The user_dict of every MultiBlock in a nested hierarchy survives a write and read."""
    innermost = MultiBlock({"ugrid": ugrid})
    inner = MultiBlock({"poly": polydata, "innermost": innermost, "empty": None})
    root = MultiBlock({"inner": inner, "poly": polydata})
    for depth, mblock in enumerate([root, inner, innermost]):
        mblock.user_dict.update(USER_DICT, depth=depth)
        mblock.field_data["depth"] = np.array([depth])
    polydata.user_dict["leaf"] = True

    tmp_filename = tmp_path / "tmp.pv"
    pyvista_zstd.write(root, tmp_filename)
    out = pyvista_zstd.read(tmp_filename)

    nested_out = [out, out["inner"], out["inner"]["innermost"]]
    for depth, (mblock, mblock_out) in enumerate(zip([root, inner, innermost], nested_out, strict=True)):
        assert mblock_out.user_dict == mblock.user_dict == {**USER_DICT, "depth": depth}
        assert mblock_out.field_data["depth"].tolist() == [depth]
    assert out["poly"].user_dict == out["inner"]["poly"].user_dict == {"leaf": True}
    assert not out["inner"]["innermost"]["ugrid"].user_dict

    reader = pyvista_zstd.Reader(tmp_filename)
    assert reader[0].read().user_dict == inner.user_dict
    assert reader[0][1].read().user_dict == innermost.user_dict


@pytest.mark.parametrize("shuffle", [False, True])
@pytest.mark.parametrize("owner", ["root", "nested"])
@pytest.mark.parametrize(("block_name", "field_name"), [("a", "b"), ("a", "témp"), ("a", "😀"), ("café", "b")])
def test_multiblock_field_data_file_version(  # noqa: PLR0913
    polydata: PolyData,
    tmp_path: Path,
    owner: str,
    block_name: str,
    field_name: str,
    *,
    shuffle: bool,
) -> None:
    """Field data on any MultiBlock stamps the MultiBlock field-data file version, whatever its names."""
    inner = MultiBlock({block_name: polydata})
    root = MultiBlock({block_name: inner})
    (root if owner == "root" else inner).field_data[field_name] = np.arange(3.0)
    tmp_filename = tmp_path / "tmp.pv"
    pyvista_zstd.write(root, tmp_filename, shuffle=shuffle)

    reader = pyvista_zstd.Reader(tmp_filename)
    assert reader._metadata.file_version == impl.FILE_VERSION_MULTIBLOCK_FIELD_DATA  # noqa: SLF001


@pytest.mark.parametrize(("member", "expected"), [("", 0), (',"field_data_keys":{}', 3)])
def test_multiblock_field_data_member_presence_sets_file_version(tmp_path: Path, member: str, expected: int) -> None:
    """The field_data_keys member stamps version 3 by its presence, even when empty."""
    doc = f'{{"uid":"{"0" * 16}","children":[],"children_keys":[],"children_ds":null{member}}}'
    filename = tmp_path / "tmp.pv"
    with _capi.CoreWriter() as writer:
        writer.add_array(f"{'0' * 16}{impl.MULTIBLOCK_METADATA_KEY}", np.frombuffer(doc.encode(), dtype=np.uint8))
        writer.write(filename)

    assert pyvista_zstd.Reader(filename)._metadata.file_version == expected  # noqa: SLF001


@pytest.mark.parametrize("suffix", [impl.DS_METADATA_KEY, impl.MULTIBLOCK_METADATA_KEY])
@pytest.mark.parametrize("doc", ["", " \n\t", '{"ds_type":', "[]", '{"uid":"x"} trailing'])
def test_non_object_staged_metadata_is_refused(tmp_path: Path, suffix: str, doc: str) -> None:
    """A staged metadata document that is not a JSON object is refused, and nothing is written."""
    filename = tmp_path / "tmp.pv"
    with _capi.CoreWriter() as writer:
        writer.add_array(f"{'0' * 16}{suffix}", np.frombuffer(doc.encode(), dtype=np.uint8))
        with pytest.raises(_capi.PvzstdError, match="invalid argument"):
            writer.write(filename)
    assert not filename.exists()


def test_multiblock_block_field_data_keeps_file_version(polydata: PolyData, tmp_path: Path) -> None:
    """Field data only on a MultiBlock's datasets leaves the file version unchanged."""
    polydata.user_dict["a"] = 1
    pyvista_zstd.write(polydata, tmp_path / "alone.pv")
    pyvista_zstd.write(MultiBlock([MultiBlock([polydata])]), tmp_path / "nested.pv")

    alone = pyvista_zstd.Reader(tmp_path / "alone.pv")._metadata.file_version  # noqa: SLF001
    nested = pyvista_zstd.Reader(tmp_path / "nested.pv")._metadata.file_version  # noqa: SLF001
    assert nested == alone != impl.FILE_VERSION_MULTIBLOCK_FIELD_DATA


def test_multiblock_metadata_without_field_data(multi_block: MultiBlock, tmp_path: Path) -> None:
    """MultiBlock metadata without field data has no field-data entry."""
    tmp_filename = tmp_path / "tmp.pv"
    pyvista_zstd.write(multi_block, tmp_filename)
    reader = pyvista_zstd.Reader(tmp_filename)

    raw = reader._metadata_documents[f"{reader._ds_metadata.uid}{impl.MULTIBLOCK_METADATA_KEY}"]  # noqa: SLF001
    assert "field_data_keys" not in json.loads(raw)
    assert "field arrays" not in repr(reader)


def _reproducible_polydata() -> PolyData:
    mesh = pv.Sphere(theta_resolution=6, phi_resolution=6)
    mesh.point_data["temperature"] = np.arange(mesh.n_points, dtype=np.float32)
    mesh.cell_data["region"] = np.arange(mesh.n_cells, dtype=np.int32)
    mesh.field_data["tag"] = np.array([7])
    return mesh


def _reproducible_ugrid() -> UnstructuredGrid:
    return pv.ImageData(dimensions=(4, 4, 4)).cast_to_unstructured_grid()


def _reproducible_multiblock() -> MultiBlock:
    shared = _reproducible_ugrid()
    rgrid = pv.RectilinearGrid(np.arange(3.0), np.arange(2.0), np.arange(2.0))
    inner = MultiBlock([shared, None, rgrid])
    return MultiBlock([_reproducible_polydata(), inner, shared, pv.ImageData(dimensions=(3, 3, 3))])


@pytest.mark.parametrize("build", [_reproducible_polydata, _reproducible_ugrid, _reproducible_multiblock])
def test_write_is_reproducible(build, tmp_path: Path) -> None:
    """
    Two separately constructed, content-identical datasets write identical bytes.

    Writing one object twice is stable even when the UID leaks its address,
    so the two datasets here must be distinct objects.
    """
    first, second = build(), build()
    assert first is not second
    pyvista_zstd.write(first, tmp_path / "first.pv")
    pyvista_zstd.write(second, tmp_path / "second.pv")
    assert (tmp_path / "first.pv").read_bytes() == (tmp_path / "second.pv").read_bytes()


def test_write_is_reproducible_across_processes(tmp_path: Path) -> None:
    """The payload carries no process state: two interpreters write the same bytes."""
    script = (
        "import sys, pyvista as pv, pyvista_zstd\n"
        "pyvista_zstd.write(pv.Sphere(theta_resolution=6, phi_resolution=6), sys.argv[1])\n"
    )
    paths = [tmp_path / "first.pv", tmp_path / "second.pv"]
    for path in paths:
        subprocess.run([sys.executable, "-c", script, str(path)], check=True)  # noqa: S603
    assert paths[0].read_bytes() == paths[1].read_bytes()


def test_dataset_uids_are_traversal_order(ugrid: UnstructuredGrid, polydata: PolyData, tmp_path: Path) -> None:
    """UIDs are indices assigned in write order, and a block referenced twice keeps one."""
    inner = MultiBlock([polydata, ugrid])
    mblock = MultiBlock([ugrid, inner, None])
    tmp_filename = tmp_path / "tmp.pv"
    pyvista_zstd.write(mblock, tmp_filename)

    reader = pyvista_zstd.Reader(tmp_filename)
    frame_names = reader._metadata.frame_names  # noqa: SLF001
    metadata_uids = [
        name[: impl.UID_N_CHAR]
        for name in frame_names
        if name.endswith((impl.DS_METADATA_KEY, impl.MULTIBLOCK_METADATA_KEY))
    ]
    assert metadata_uids == [f"{i:0{impl.UID_N_CHAR}x}" for i in range(4)]
    assert reader[0].uid == reader[1][1].uid
    assert reader[2].uid == impl.EMPTY_DS


def test_esgrid(esgrid: ExplicitStructuredGrid, tmp_path: Path) -> None:
    """Test read/write explicit structured grid."""
    populate_data(esgrid)

    tmp_filename = tmp_path / "esgrid.pv"
    pyvista_zstd.write(esgrid, tmp_filename)
    reader = pyvista_zstd.Reader(tmp_filename)
    repr_str = repr(reader)

    # check key metadata is mentioned
    assert str(tmp_filename) in repr_str
    assert type(esgrid).__name__ in repr_str
    assert str(esgrid.n_points) in repr_str
    assert str(esgrid.n_cells) in repr_str

    # check that some of the point/cell/field arrays are listed
    for arr_name in esgrid.point_data:
        assert arr_name in repr_str
    for arr_name in esgrid.cell_data:
        assert arr_name in repr_str
    for arr_name in esgrid.field_data:
        assert arr_name in repr_str

    esgrid.clear_data()
    tmp_filename = tmp_path / "esgrid-cleared.pv"
    pyvista_zstd.write(esgrid, tmp_filename)
    reader = pyvista_zstd.Reader(tmp_filename)
    repr_no_data_str = repr(reader)

    assert "Point arrays" not in repr_no_data_str
    assert "Cell arrays" not in repr_no_data_str
    assert "Field arrays" not in repr_no_data_str


def _make_esgrid(kind: str) -> ExplicitStructuredGrid:
    """Return an ExplicitStructuredGrid for the round-trip tests."""
    esgrid = pv.ImageData(dimensions=(4, 5, 6)).cast_to_structured_grid().cast_to_explicit_structured_grid()
    if kind == "user_arrays":
        esgrid.cell_data["cell_ids"] = np.arange(esgrid.n_cells, dtype=np.int64)
        esgrid.cell_data["centers"] = esgrid.cell_centers().points
        esgrid.point_data["point_ids"] = np.arange(esgrid.n_points, dtype=np.int32)
    elif kind == "own_blocking":
        esgrid = esgrid.cast_to_unstructured_grid().cast_to_explicit_structured_grid()
    elif kind == "unrelated_blocking":
        esgrid.cell_data["BLOCK_I"] = np.zeros(esgrid.n_cells, dtype=np.int32)
    elif kind == "hidden_cells":
        esgrid.hide_cells([0, 7], inplace=True)
    elif kind == "connectivity_flags":
        esgrid.compute_connectivity(inplace=True)
    elif kind == "custom_flags_name":
        esgrid.SetFacesConnectivityFlagsArrayName("Neighbours")
        esgrid.compute_connectivity(inplace=True)
    elif kind == "no_flags_name":
        esgrid.SetFacesConnectivityFlagsArrayName(None)
    elif kind == "extent_offset":
        # vtkExplicitStructuredGrid.SetExtent replaces the cells.
        cells = esgrid.GetCells()
        esgrid.SetExtent(2, 5, -1, 3, 10, 15)
        esgrid.SetCells(cells)
    elif kind != "cast":
        msg = f"Unknown ExplicitStructuredGrid kind {kind!r}"
        raise ValueError(msg)
    return esgrid


def _assert_esgrid_round_trip(out: DataSet, esgrid: ExplicitStructuredGrid) -> None:
    """Assert that a read-back grid matches the ExplicitStructuredGrid that was written."""
    assert isinstance(out, ExplicitStructuredGrid)
    assert out.GetExtent() == esgrid.GetExtent()
    np.testing.assert_array_equal(out.points, esgrid.points)
    np.testing.assert_array_equal(out.cell_centers().points, esgrid.cell_centers().points)
    assert set(out.cell_data) == set(esgrid.cell_data)
    assert set(out.point_data) == set(esgrid.point_data)
    for name, array in esgrid.cell_data.items():
        np.testing.assert_array_equal(out.cell_data[name], array)
    for name, array in esgrid.point_data.items():
        np.testing.assert_array_equal(out.point_data[name], array)
    assert out.GetFacesConnectivityFlagsArrayName() == esgrid.GetFacesConnectivityFlagsArrayName()
    expected = esgrid.compute_connectivity()
    flags_name = expected.GetFacesConnectivityFlagsArrayName()
    np.testing.assert_array_equal(out.compute_connectivity().cell_data[flags_name], expected.cell_data[flags_name])


@pytest.mark.parametrize("force_int32", [True, False])
@pytest.mark.parametrize(
    "kind",
    [
        "example",
        "cast",
        "user_arrays",
        "own_blocking",
        "unrelated_blocking",
        "hidden_cells",
        "connectivity_flags",
        "custom_flags_name",
        "no_flags_name",
        "extent_offset",
    ],
)
def test_esgrid_round_trip(
    kind: str,
    force_int32: bool,  # noqa: FBT001
    tmp_path: Path,
    request: pytest.FixtureRequest,
) -> None:
    """An ExplicitStructuredGrid reads back with its geometry, blocking and data intact."""
    esgrid = request.getfixturevalue("esgrid") if kind == "example" else _make_esgrid(kind)
    filename = tmp_path / "esgrid.pv"
    pyvista_zstd.write(esgrid, filename, force_int32=force_int32)

    reader = pyvista_zstd.Reader(filename)
    assert reader.available_cell_arrays == set(esgrid.cell_data)
    assert not [name for name in reader._metadata.frame_names if name.endswith(impl.CELL_TYPES_KEY)]  # noqa: SLF001
    _assert_esgrid_round_trip(pyvista_zstd.read(filename), esgrid)


@pytest.mark.parametrize(
    ("grid_type", "extent"),
    [
        (ExplicitStructuredGrid, None),
        (ExplicitStructuredGrid, (0, 2, 0, 2, 0, 2)),
        (ExplicitStructuredGrid, (2, 4, -1, 1, 10, 12)),
        (pv.StructuredGrid, (0, 1, 0, 1, 0, 1)),
        (pv.StructuredGrid, (2, 3, -1, 0, 10, 11)),
    ],
)
def test_empty_structured_grid_round_trip(
    tmp_path: Path, grid_type: type[pv.DataSet], extent: tuple[int, int, int, int, int, int] | None
) -> None:
    """A structured grid without points is stored and read back empty."""
    grid = grid_type()
    if extent is not None:
        grid.SetExtent(*extent)
        grid.cell_data["c"] = np.arange(grid.n_cells)
    filename = tmp_path / "grid.pv"
    pyvista_zstd.write(grid, filename)

    with _capi.CoreReader(filename) as reader:
        documents = reader.metadata_documents()
    (document,) = (json.loads(doc) for name, doc in documents if name.endswith(impl.DS_METADATA_KEY))
    assert document["dimensions"] == [0, 0, 0]
    assert document["offset"] == [0, 0, 0]
    assert document["n_cells"] == 0

    out = pyvista_zstd.read(filename)
    assert isinstance(out, grid_type)
    assert out.GetExtent() == (0, -1, 0, -1, 0, -1)
    assert out.n_points == 0
    assert not out.cell_data
    if isinstance(out, ExplicitStructuredGrid):
        # VTK before 9.4 counts one cell for an empty ExplicitStructuredGrid extent.
        assert out.n_cells == (0 if pv.vtk_version_info >= (9, 4) else 1)
        assert out.GetCells().GetNumberOfCells() == 0
    else:
        assert out.n_cells == 0


@pytest.mark.parametrize("dimensions", [(10, 10, 10), (2, 2, 2), (2, 6, 10)])
def test_esgrid_dimensions_must_match_cells(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, dimensions: tuple[int, int, int]
) -> None:
    """An ExplicitStructuredGrid's dimensions must describe its stored cells."""
    esgrid = _make_esgrid("cast")
    filename = tmp_path / "esgrid.pv"
    with monkeypatch.context() as patch:
        patch.setattr(ExplicitStructuredGrid, "dimensions", property(lambda _: dimensions))
        pyvista_zstd.write(esgrid, filename)

    with pytest.raises(ValueError, match=rf"dimensions {re.escape(str(dimensions))} do not match its 60 cells"):
        pyvista_zstd.read(filename)


@pytest.mark.parametrize("dimensions", [(0, 0, 10), (-1, -1, 2), (1, 1)])
def test_esgrid_invalid_dimensions_without_cells(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, dimensions: tuple[int, ...]
) -> None:
    """Only three positive dimensions or the canonical empty extent are accepted."""
    esgrid = ExplicitStructuredGrid()
    esgrid.SetExtent(0, 0, 0, 0, 0, 0)
    esgrid.points = np.zeros((1, 3))
    filename = tmp_path / "esgrid.pv"
    with monkeypatch.context() as patch:
        patch.setattr(ExplicitStructuredGrid, "dimensions", property(lambda _: dimensions))
        pyvista_zstd.write(esgrid, filename)

    with pytest.raises(ValueError, match=rf"dimensions {re.escape(str(dimensions))} do not match its 0 cells"):
        pyvista_zstd.read(filename)


@pytest.mark.parametrize("source", ["file", "buffer"])
@pytest.mark.parametrize("force_int32", [True, False])
def test_esgrid_independent_points_round_trip(tmp_path: Path, source: str, *, force_int32: bool) -> None:
    """Explicit cells can have independent corners with point and cell data."""
    esgrid = (
        pv.ImageData(dimensions=(3, 2, 2))
        .cast_to_structured_grid()
        .cast_to_explicit_structured_grid()
        .cast_to_unstructured_grid()
        .explode(0.1)
        .cast_to_explicit_structured_grid()
    )
    esgrid.point_data["point_ids"] = np.arange(esgrid.n_points, dtype=np.int32)
    esgrid.cell_data["values"] = np.array([10.0, 20.0])
    esgrid.field_data["label"] = np.array(["independent corners"])
    assert esgrid.dimensions == (3, 2, 2)
    assert esgrid.n_points > np.prod(esgrid.dimensions)
    filename = tmp_path / "independent_points.pv"
    pyvista_zstd.write(esgrid, filename, force_int32=force_int32)

    out = pyvista_zstd.read(filename) if source == "file" else pyvista_zstd.read_buffer(filename.read_bytes())

    assert out == esgrid
    _assert_esgrid_round_trip(out, esgrid)


def test_esgrid_in_multiblock_round_trip(tmp_path: Path) -> None:
    """An ExplicitStructuredGrid nested in a MultiBlock reads back intact."""
    esgrid = _make_esgrid("user_arrays")
    filename = tmp_path / "esgrid_multiblock.pv"
    pyvista_zstd.write(MultiBlock({"esgrid": esgrid, "sphere": pv.Sphere()}), filename)

    out = pyvista_zstd.read(filename)
    _assert_esgrid_round_trip(out["esgrid"], esgrid)
    assert isinstance(out["sphere"], PolyData)


@pytest.mark.parametrize("container", [False, True])
@pytest.mark.parametrize("extent_start", [(2, -1, 10), (0, 0, -6), (0, 0, 0)])
@pytest.mark.parametrize("ds_type", ["ImageData", "RectilinearGrid", "StructuredGrid"])
def test_structured_extent_offset_file_version(
    tmp_path: Path,
    ds_type: str,
    extent_start: tuple[int, int, int],
    *,
    container: bool,
) -> None:
    """A StructuredGrid or RectilinearGrid extent away from 0 on any axis stamps version 3; ImageData's does not."""
    grid = _make_offset_grid(ds_type)
    (i, j, k), (ni, nj, nk) = extent_start, grid.dimensions
    grid.SetExtent(i, i + ni - 1, j, j + nj - 1, k, k + nk - 1)
    filename = tmp_path / "grid.pv"
    pyvista_zstd.write(MultiBlock([grid]) if container else grid, filename)

    promoted = any(extent_start) and ds_type != "ImageData"
    expected = impl.FILE_VERSION_STRUCTURED_EXTENT_OFFSET if promoted else impl.FILE_VERSION_UNFILTERED
    assert pyvista_zstd.Reader(filename)._metadata.file_version == expected  # noqa: SLF001
    out = pyvista_zstd.read(filename)
    assert (out[0] if container else out).GetExtent() == grid.GetExtent()


@pytest.mark.parametrize("shuffle", [False, True])
@pytest.mark.parametrize("kind", ["grid", "empty", "multiblock"])
def test_esgrid_file_version(tmp_path: Path, kind: str, *, shuffle: bool) -> None:
    """Any ExplicitStructuredGrid stamps the ExplicitStructuredGrid file version."""
    esgrid = ExplicitStructuredGrid() if kind == "empty" else _make_esgrid("cast")
    ds = MultiBlock([pv.Sphere(), esgrid]) if kind == "multiblock" else esgrid
    filename = tmp_path / "esgrid.pv"
    pyvista_zstd.write(ds, filename, shuffle=shuffle)

    reader = pyvista_zstd.Reader(filename)
    assert reader._metadata.file_version == impl.FILE_VERSION_EXPLICIT_STRUCTURED_GRID  # noqa: SLF001


def test_esgrid_deselected_blocking_arrays(tmp_path: Path) -> None:
    """A grid's own blocking arrays are ordinary cell data and can be deselected."""
    esgrid = _make_esgrid("own_blocking")
    filename = tmp_path / "esgrid.pv"
    pyvista_zstd.write(esgrid, filename)

    reader = pyvista_zstd.Reader(filename)
    reader.selected_cell_arrays = set()
    esgrid.clear_data()
    _assert_esgrid_round_trip(reader.read(), esgrid)


@pytest.mark.parametrize("id_type_width", [True, False])
def test_vtk_esgrid_needs_id_type_cell_storage(id_type_width: bool) -> None:  # noqa: FBT001
    """Pin stock VTK issue 20126 while checking cvista's corrected connectivity."""
    esgrid = _make_esgrid("cast")
    cells = impl.vtkCellArray()
    cells.DeepCopy(esgrid.GetCells())
    if id_type_width:
        cells.ConvertToDefaultStorage()
    elif np.dtype(pv.ID_TYPE) == np.int64:
        cells.ConvertTo32BitStorage()
    else:
        cells.ConvertTo64BitStorage()
    grid = ExplicitStructuredGrid()
    grid.SetDimensions(*esgrid.dimensions)
    grid.points = esgrid.points
    grid.SetCells(cells)

    # Every cell of this grid has a neighbour, so correct flags are all nonzero.
    flags = grid.compute_connectivity().cell_data["ConnectivityFlags"]
    uses_cvista = hasattr(pv, "vtk_backend") and pv.vtk_backend() == "cvista"
    if id_type_width or uses_cvista:
        assert flags.all()
        np.testing.assert_array_equal(flags, esgrid.compute_connectivity().cell_data["ConnectivityFlags"])
    else:
        assert not flags.any()


# DataSetMetadata fields pyvista-zstd 0.5.0 accepts; it rejects any other key.
DS_METADATA_FIELDS_0_5_0 = {
    "ds_type",
    "uid",
    "n_points",
    "points_dtype",
    "n_cells",
    "celltypes_dtype",
    "point_data_keys",
    "cell_data_keys",
    "field_data_keys",
    "fixed_cell_sizes",
    "point_data_active_scalars_name",
    "point_data_active_vectors_name",
    "point_data_active_texture_coordinates_name",
    "point_data_active_normals_name",
    "cell_data_active_scalars_name",
    "cell_data_active_vectors_name",
    "cell_data_active_texture_coordinates_name",
    "cell_data_active_normals_name",
    "dimensions",
    "origin",
    "spacing",
    "direction_matrix",
    "offset",
}


@pytest.mark.parametrize("fixture", ["polydata", "ugrid", "imagedata", "sgrid", "rgrid", "pointset", "multi_block"])
def test_ds_metadata_keys_readable_by_0_5_0(fixture: str, request: pytest.FixtureRequest, tmp_path: Path) -> None:
    """Dataset metadata adds no key beyond what pyvista-zstd 0.5.0 accepts except the informational bounds."""
    filename = tmp_path / "ds.pv"
    pyvista_zstd.write(request.getfixturevalue(fixture), filename)

    with _capi.CoreReader(filename) as reader:
        documents = [
            json.loads(document)
            for name, document in reader.metadata_documents()
            if name.endswith(impl.DS_METADATA_KEY) and not name.endswith(impl.MULTIBLOCK_METADATA_KEY)
        ]
    assert documents
    for document in documents:
        assert set(document) <= DS_METADATA_FIELDS_0_5_0 | {"bounds"}


def test_read_esgrid_0_5_0_fixtures() -> None:
    """Read 4x5x6 ExplicitStructuredGrid files written by ``pyvista-zstd==0.5.0``, with and without blocking."""
    esgrid = _make_esgrid("cast")

    out = pyvista_zstd.read(ESGRID_BLOCKING_0_5_0_FIXTURE)
    assert isinstance(out, ExplicitStructuredGrid)
    assert set(out.cell_data) == {"BLOCK_I", "BLOCK_J", "BLOCK_K", "cell_ids"}
    assert out.GetExtent() == esgrid.GetExtent()
    np.testing.assert_array_equal(out.points, esgrid.points)
    np.testing.assert_array_equal(out.cell_centers().points, esgrid.cell_centers().points)
    np.testing.assert_array_equal(out.cell_data["cell_ids"], np.arange(esgrid.n_cells))

    reader = pyvista_zstd.Reader(ESGRID_BLOCKING_0_5_0_FIXTURE)
    reader.selected_cell_arrays = {"cell_ids"}
    with pytest.raises(ValueError, match=r"Select \['BLOCK_I', 'BLOCK_J', 'BLOCK_K'\] in selected_cell_arrays"):
        reader.read()

    with pytest.raises(ValueError, match=r"does not store \['BLOCK_I', 'BLOCK_J', 'BLOCK_K'\]; rewrite it"):
        pyvista_zstd.read(ESGRID_NO_BLOCKING_0_5_0_FIXTURE)


@pytest.mark.parametrize("deselect", [False, True])
def test_read_esgrid_lone_block_i_0_5_0_fixture(deselect: bool) -> None:  # noqa: FBT001
    """A ``pyvista-zstd==0.5.0`` file storing only ``BLOCK_I`` asks to be rewritten, never to select arrays."""
    reader = pyvista_zstd.Reader(ESGRID_LONE_BLOCK_I_0_5_0_FIXTURE)
    if deselect:
        reader.selected_cell_arrays = set()
    with pytest.raises(ValueError, match=r"does not store \['BLOCK_J', 'BLOCK_K'\]; rewrite it") as excinfo:
        reader.read()
    assert "selected_cell_arrays" not in str(excinfo.value)


def test_vtk_imports_route_through_pyvista() -> None:
    """
    VTK must be imported through PyVista, never from ``vtkmodules`` or ``vtk``.

    On a PyVista built against a non-stock binding, a ``vtkmodules`` cell array
    is a different C++ type from the one ``PolyData`` accepts. A single-binding
    install cannot catch that at run time, so assert on the imports themselves.
    """
    tree = ast.parse(Path(impl.__file__).read_text(encoding="utf-8"))
    roots = {(node.module or "").split(".")[0] for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)} | {
        alias.name.split(".")[0] for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names
    }
    assert "vtkmodules" not in roots
    assert "vtk" not in roots


def test_cell_array_binds_to_pyvista_polydata() -> None:
    """
    Smoke-test the pairing the reader relies on: the cell array must bind.

    Only has teeth where PyVista is built against a non-stock binding.
    """
    polydata = PolyData()
    polydata.points = np.zeros((3, 3))
    polydata.SetPolys(impl.vtkCellArray())


@pytest.mark.parametrize(
    "fixture",
    ["ugrid", "ugrid_polyhedra", "polydata", "esgrid", "multi_block_nested"],
)
def test_declared_int32_bounds_hold_over_the_corpus(
    fixture: str,
    request: pytest.FixtureRequest,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Every bound the staging declares must actually bound the values it stands for.

    ``_add_cell_array`` narrows on a bound derived from what the entries mean,
    not from scanning them; too small a bound would wrap ids silently. Here the
    bounds are intercepted as declared and scanned against. Too large a bound
    only declines to narrow, so it is not asserted.
    """
    ds = request.getfixturevalue(fixture)
    recorded: list[tuple[np.ndarray, int | None]] = []
    unbounded = impl._narrowed_to_int32  # noqa: SLF001

    def _recording(values: np.ndarray, *, upper_bound: int | None = None) -> np.ndarray:
        recorded.append((np.asarray(values).copy(), upper_bound))
        return unbounded(values, upper_bound=upper_bound)

    monkeypatch.setattr(impl, "_narrowed_to_int32", _recording)
    pyvista_zstd.write(ds, tmp_path / "bounds.pv")

    declared = [(values, bound) for values, bound in recorded if bound is not None]
    assert declared, "no cell array was staged with a declared bound; the wiring is gone"
    for values, bound in declared:
        if values.size:
            assert int(values.max()) <= bound, f"declared bound {bound} is below the largest entry {int(values.max())}"


def _with_unknown_key(s: str) -> str:
    """Return the JSON document ``s`` with an extra key no release declares."""
    raw = json.loads(s)
    raw["unknown_future_key"] = 1
    return json.dumps(raw)


@pytest.mark.parametrize(
    "meta",
    [
        impl.ZstdFileMetadata(frame_names=["a", "b"], compression_level=3, file_version=2),
        impl.MultiBlockMetadata(uid="0", children=["1"], children_keys=["block"]),
        impl.MultiBlockMetadata(
            uid="0",
            children=["1"],
            children_keys=["block"],
            field_data_keys={"a": impl.ArrayInfo(shape=(1,), dtype="float32")},
        ),
        impl.DataSetMetadata(
            ds_type="PolyData",
            uid="0",
            n_points=1,
            points_dtype="float32",
            n_cells=0,
            celltypes_dtype=None,
            point_data_keys={"a": impl.ArrayInfo(shape=(1,), dtype="float32")},
        ),
    ],
    ids=lambda meta: type(meta).__name__,
)
def test_metadata_from_json_ignores_unknown_keys(
    meta: impl.ZstdFileMetadata | impl.MultiBlockMetadata | impl.DataSetMetadata,
) -> None:
    """Test that a metadata document carrying an unknown key decodes to the original metadata."""
    raw = json.loads(_with_unknown_key(meta.to_json()))
    if "point_data_keys" in raw:
        raw["point_data_keys"]["a"]["unknown_future_key"] = 1
    if "field_data_keys" in raw and "a" in raw["field_data_keys"]:
        raw["field_data_keys"]["a"]["unknown_future_key"] = 1
    assert type(meta).from_json(json.dumps(raw)).to_json() == meta.to_json()


def test_read_ignores_unknown_metadata_keys(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that a file whose dataset metadata carries unknown keys reads back."""
    for cls in (impl.DataSetMetadata, impl.MultiBlockMetadata):
        to_json = cls.to_json
        monkeypatch.setattr(cls, "to_json", lambda self, to_json=to_json: _with_unknown_key(to_json(self)))
    mesh = pv.Sphere()
    mesh["values"] = np.arange(mesh.n_points)
    pyvista_zstd.write(pv.MultiBlock({"sphere": mesh}), tmp_path / "unknown.pv")
    monkeypatch.undo()

    assert pyvista_zstd.read(tmp_path / "unknown.pv")["sphere"] == mesh


@pytest.mark.parametrize(
    ("getter", "kind", "expected"), [("GetPointData", "Point", 842), ("GetCellData", "Cell", 1680)]
)
def test_read_rejects_array_of_wrong_length(tmp_path: Path, getter: str, kind: str, expected: int) -> None:
    """Test that a point or cell array whose tuple count disagrees with the dataset is refused on read."""
    mesh = pv.Sphere()
    bad = impl.numpy_to_vtk(np.zeros(10, dtype=np.float32), deep=True)
    bad.SetName("bad")
    getattr(mesh, getter)().AddArray(bad)
    path = tmp_path / "bad.pv"
    pyvista_zstd.write(mesh, path)

    match = rf"{kind} array 'bad' has 10 tuples but the dataset has {expected} {kind.lower()}s"
    with pytest.raises(ValueError, match=match):
        pyvista_zstd.read(path)
    with pytest.raises(ValueError, match=match):
        pyvista_zstd.read_buffer(path.read_bytes())
