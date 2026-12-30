"""Tests for the Dask backend of compute_shifts."""

import logging
from unittest.mock import patch

import cftime
import dask
import numpy as np
import pytest
import xarray as xr

from toad import TOAD
from toad.shifts import (
    ASDETECT,
    EDGE,
    ShiftsMethod,
    _build_dask_chunks,
    _dask_compute_kwargs,
    _process_with_dask,
    _rechunk_for_dask,
)


def _step_dataset(nt=90, ny=6, nx=7, seed=0, dtype=np.float64):
    rng = np.random.default_rng(seed)
    data = rng.normal(size=(nt, ny, nx)).astype(dtype)
    for j in range(ny):
        for i in range(nx):
            data[20 + 3 * j + i :, j, i] += 5.0
    return xr.Dataset(
        {"x": (("time", "lat", "lon"), data)},
        coords={
            "time": np.arange(nt, dtype=float),
            "lat": np.linspace(-60, 60, ny),
            "lon": np.linspace(0, 300, nx),
        },
    )


class TestBuildDaskChunks:
    def test_chunks_time_to_minus_one_and_splits_unsplit_space(self):
        da = _step_dataset(nt=60, ny=12, nx=20)["x"].chunk({"time": 15})
        chunks = _build_dask_chunks(da, time_dim="time", space_dims=["lat", "lon"])
        assert chunks == {"time": -1, "lat": 3, "lon": 5}

        rechunked = _rechunk_for_dask(da, time_dim="time", space_dims=["lat", "lon"])
        assert rechunked.chunksizes["time"] == (60,)
        assert rechunked.chunksizes["lat"] == (3, 3, 3, 3)
        assert rechunked.chunksizes["lon"] == (5, 5, 5, 5)

    def test_preserves_existing_multi_chunk_spatial_layout(self):
        da = _step_dataset(nt=60, ny=12, nx=20)["x"].chunk(
            {"time": 20, "lat": 4, "lon": 7}
        )
        chunks = _build_dask_chunks(da, time_dim="time", space_dims=["lat", "lon"])
        assert chunks == {"time": -1}

        rechunked = _rechunk_for_dask(da, time_dim="time", space_dims=["lat", "lon"])
        assert rechunked.chunksizes["time"] == (60,)
        assert rechunked.chunksizes["lat"] == (4, 4, 4)
        assert rechunked.chunksizes["lon"] == (7, 7, 6)

    def test_already_optimal_chunks_returns_same_array(self):
        da = _step_dataset(nt=60, ny=8, nx=10)["x"].chunk(
            {"time": -1, "lat": 4, "lon": 5}
        )
        rechunked = _rechunk_for_dask(da, time_dim="time", space_dims=["lat", "lon"])
        assert rechunked is da

    @pytest.mark.parametrize("ny,nx", [(1, 1), (2, 3), (3, 2), (4, 7)])
    def test_small_spatial_dims_never_produce_zero_chunk(self, ny, nx):
        da = _step_dataset(nt=40, ny=ny, nx=nx)["x"].chunk({"time": 10})
        chunks = _build_dask_chunks(da, time_dim="time", space_dims=["lat", "lon"])
        assert chunks["time"] == -1
        assert chunks["lat"] >= 1
        assert chunks["lon"] >= 1
        rechunked = _rechunk_for_dask(da, time_dim="time", space_dims=["lat", "lon"])
        assert rechunked.chunksizes["time"] == (40,)
        assert sum(rechunked.chunksizes["lat"]) == ny
        assert sum(rechunked.chunksizes["lon"]) == nx

    def test_non_square_spatial_dims_use_each_dims_own_size(self):
        da = _step_dataset(nt=40, ny=2, nx=40)["x"].chunk({"time": 10})
        chunks = _build_dask_chunks(da, time_dim="time", space_dims=["lat", "lon"])
        assert chunks == {"time": -1, "lat": 1, "lon": 10}


class TestDaskBackendParity:
    @pytest.mark.parametrize(
        "chunks",
        [
            {"time": 15},
            {"time": -1, "lat": 2, "lon": 3},
            {"time": 30, "lat": 3, "lon": 2},
            {},
        ],
    )
    @pytest.mark.parametrize("run_parallel", [True, False])
    def test_asdetect_matches_serial_and_keeps_input_chunked(
        self, chunks, run_parallel
    ):
        ds = _step_dataset()
        td_ref = TOAD(ds.copy(), log_level="ERROR")
        td_ref.compute_shifts(
            "x",
            method=ASDETECT(segmentation="two_sided"),
            run_parallel=False,
            show_progress=False,
        )

        ds_chunked = ds.chunk(chunks)
        td_dask = TOAD(ds_chunked, log_level="ERROR")
        td_dask.compute_shifts(
            "x",
            method=ASDETECT(segmentation="two_sided"),
            run_parallel=run_parallel,
            n_jobs=2,
            show_progress=False,
        )

        # Input variable stays chunked; shifts output is materialized and identical
        assert td_dask.data["x"].chunks is not None
        assert td_dask.data["x_dts"].chunks is None
        assert td_dask.data["x_dts"].dims == td_ref.data["x_dts"].dims
        assert td_dask.data["x_dts"].dtype == np.float64
        np.testing.assert_allclose(
            td_dask.data["x_dts"].values,
            td_ref.data["x_dts"].values,
            rtol=1e-12,
            atol=1e-12,
        )
        assert td_dask.data["x_dts"].attrs == td_ref.data["x_dts"].attrs

    @pytest.mark.parametrize(
        "method_factory",
        [
            lambda: ASDETECT(segmentation="original"),
            lambda: EDGE(lmin=5, lmax=15, lcutoff=2, smoothing_scale=None),
            lambda: EDGE(),
        ],
    )
    def test_edge_and_original_asdetect_match_serial(self, method_factory):
        ds = _step_dataset()
        td_ref = TOAD(ds.copy(), log_level="ERROR")
        td_ref.compute_shifts(
            "x", method=method_factory(), run_parallel=False, show_progress=False
        )

        td_dask = TOAD(ds.chunk({"time": 20}), log_level="ERROR")
        td_dask.compute_shifts(
            "x",
            method=method_factory(),
            run_parallel=True,
            n_jobs=2,
            show_progress=False,
        )

        np.testing.assert_allclose(
            td_dask.data["x_dts"].values,
            td_ref.data["x_dts"].values,
            rtol=1e-12,
            atol=1e-12,
        )
        assert td_dask.data["x_dts"].attrs == td_ref.data["x_dts"].attrs

    @pytest.mark.parametrize(
        "method_factory,rtol",
        [
            (lambda: ASDETECT(segmentation="two_sided"), 1e-6),
            (lambda: EDGE(lmin=5, lmax=15, lcutoff=2), 1e-6),
        ],
    )
    def test_float32_input_preserves_float32_output_and_matches_joblib(
        self, method_factory, rtol
    ):
        ds = _step_dataset(dtype=np.float32)
        td_joblib = TOAD(ds.copy(), log_level="ERROR")
        td_joblib.compute_shifts(
            "x",
            method=method_factory(),
            run_parallel=True,
            n_jobs=2,
            show_progress=False,
        )

        td_dask = TOAD(ds.chunk({"time": 30, "lat": 2}), log_level="ERROR")
        td_dask.compute_shifts(
            "x",
            method=method_factory(),
            run_parallel=True,
            n_jobs=2,
            show_progress=False,
        )

        assert td_dask.data["x_dts"].dtype == np.float32
        np.testing.assert_allclose(
            td_dask.data["x_dts"].values,
            td_joblib.data["x_dts"].values,
            rtol=rtol,
            atol=1e-6,
        )

    def test_integer_input_promotes_cleanly(self):
        rng = np.random.default_rng(7)
        data = rng.integers(0, 10, size=(60, 4, 4), dtype=np.int64)
        data[30:, :, :] += 50
        ds = xr.Dataset(
            {"x": (("time", "lat", "lon"), data)},
            coords={
                "time": np.arange(60, dtype=float),
                "lat": np.arange(4, dtype=float),
                "lon": np.arange(4, dtype=float),
            },
        )
        td_ref = TOAD(ds.copy(), log_level="ERROR")
        td_ref.compute_shifts("x", run_parallel=False, show_progress=False)

        td_dask = TOAD(ds.chunk({"time": 20}), log_level="ERROR")
        td_dask.compute_shifts("x", run_parallel=True, n_jobs=2, show_progress=False)

        assert td_dask.data["x_dts"].dtype == np.float64
        np.testing.assert_allclose(
            td_dask.data["x_dts"].values,
            td_ref.data["x_dts"].values,
            rtol=1e-12,
            atol=1e-12,
        )


class TestDaskMasksAndEdgeCases:
    def test_nan_constant_leading_trailing_and_internal_nan_cells(self):
        ds = _step_dataset(nt=60, ny=4, nx=5, seed=3)
        arr = ds["x"].values.copy()
        arr[:, 0, 0] = np.nan  # all-NaN cell -> skipped (NaN output)
        arr[:, 0, 1] = 42.0  # constant cell -> skipped (NaN output)
        arr[25, 0, 2] = np.nan  # internal NaN gap -> skipped + warning
        arr[:5, 0, 3] = np.nan  # leading NaN padding -> processable
        arr[-4:, 0, 4] = np.nan  # trailing NaN padding -> processable
        ds["x"].values = arr

        td_ref = TOAD(ds.copy(), log_level="ERROR")
        td_ref.compute_shifts("x", run_parallel=False, show_progress=False)

        records: list[str] = []
        handler = logging.Handler(level=logging.WARNING)
        handler.emit = lambda r: records.append(r.getMessage())  # type: ignore
        toad_logger = logging.getLogger("TOAD")
        toad_logger.addHandler(handler)
        try:
            td_dask = TOAD(ds.chunk({"time": 20}), log_level="WARNING")
            td_dask.compute_shifts(
                "x", run_parallel=True, n_jobs=2, show_progress=False
            )
        finally:
            toad_logger.removeHandler(handler)

        ref_vals = td_ref.data["x_dts"].values
        dask_vals = td_dask.data["x_dts"].values
        np.testing.assert_allclose(dask_vals, ref_vals, rtol=1e-12, atol=1e-12)
        assert np.isnan(dask_vals[:, 0, 0]).all()
        assert np.isnan(dask_vals[:, 0, 1]).all()
        assert np.isnan(dask_vals[:, 0, 2]).all()
        assert np.isfinite(dask_vals[:, 0, 3]).all()
        assert np.isfinite(dask_vals[:, 0, 4]).all()
        assert any("1 valid grid cells contain internal NaN gaps" in m for m in records)

    def test_all_invalid_dataset_returns_all_nan_shifts(self):
        data = np.full((40, 3, 3), np.nan)
        data[:, 0, 0] = 5.0  # constant
        ds = xr.Dataset(
            {"x": (("time", "lat", "lon"), data)},
            coords={
                "time": np.arange(40, dtype=float),
                "lat": np.arange(3, dtype=float),
                "lon": np.arange(3, dtype=float),
            },
        )
        td = TOAD(ds.chunk({"time": 10}), log_level="ERROR")
        td.compute_shifts("x", run_parallel=True, n_jobs=2, show_progress=False)
        assert np.isnan(td.data["x_dts"].values).all()
        assert td.data["x_dts"].shape == (40, 3, 3)

    def test_non_standard_dim_order_and_custom_dim_names(self):
        ds = _step_dataset(nt=60, ny=5, nx=4, seed=2)
        ds = ds.rename({"time": "forcing", "lat": "y", "lon": "x_coord"})
        ds["x"] = ds["x"].transpose("x_coord", "forcing", "y")

        td_ref = TOAD(ds.copy(), time_dim="forcing", log_level="ERROR")
        td_ref.compute_shifts("x", run_parallel=False, show_progress=False)

        td_dask = TOAD(ds.chunk({"forcing": 15}), time_dim="forcing", log_level="ERROR")
        td_dask.compute_shifts("x", run_parallel=True, n_jobs=2, show_progress=False)

        assert td_dask.data["x_dts"].dims == td_ref.data["x_dts"].dims
        np.testing.assert_allclose(
            td_dask.data["x_dts"].values,
            td_ref.data["x_dts"].values,
            rtol=1e-12,
            atol=1e-12,
        )

    def test_cftime_axis_with_dask(self):
        ds = _step_dataset(nt=60, ny=4, nx=4, seed=5)
        times = [cftime.DatetimeNoLeap(2000 + i, 1, 1) for i in range(60)]
        ds = ds.assign_coords(time=times)

        td_ref = TOAD(ds.copy(), log_level="ERROR")
        td_ref.compute_shifts("x", run_parallel=False, show_progress=False)

        td_dask = TOAD(ds.chunk({"time": 20}), log_level="ERROR")
        td_dask.compute_shifts("x", run_parallel=True, n_jobs=2, show_progress=False)

        np.testing.assert_allclose(
            td_dask.data["x_dts"].values,
            td_ref.data["x_dts"].values,
            rtol=1e-12,
            atol=1e-12,
        )

    def test_method_not_modified_and_overwrite_failure_preserves_state(self):
        from sklearn.cluster import HDBSCAN  # type: ignore

        ds = _step_dataset(nt=60, ny=5, nx=5, seed=1)
        method = ASDETECT(lmax=1000)
        before = dict(vars(method))
        td = TOAD(ds.chunk({"time": 20}), log_level="ERROR")
        td.compute_shifts(
            "x", method=method, run_parallel=True, n_jobs=2, show_progress=False
        )
        assert vars(method) == before

        td.compute_clusters("x_dts", method=HDBSCAN(min_cluster_size=5))
        prev_shifts = td.data["x_dts"].copy()

        class Failing(ShiftsMethod):
            def fit_predict(self, values_1d, times_1d):
                raise RuntimeError("dask detector failed")

        with pytest.raises(RuntimeError, match="dask detector failed"):
            td.compute_shifts(
                "x",
                method=Failing(),
                overwrite=True,
                run_parallel=True,
                n_jobs=2,
                show_progress=False,
            )

        assert "x_dts_cluster" in td.data
        xr.testing.assert_identical(td.data["x_dts"], prev_shifts)

    def test_bad_fit_predict_shape_raises_value_error(self):
        class BadShape(ShiftsMethod):
            def fit_predict(self, values_1d, times_1d):
                return np.zeros(len(values_1d) - 1)

        td = TOAD(
            _step_dataset(nt=40, ny=3, nx=3).chunk({"time": 20}), log_level="ERROR"
        )
        with pytest.raises(ValueError, match="length equal to the time dimension"):
            td.compute_shifts(
                "x", method=BadShape(), run_parallel=True, n_jobs=2, show_progress=False
            )

    def test_schedulers_n_jobs_progress_and_errors(self):
        ds = _step_dataset(nt=50, ny=4, nx=4, seed=4)
        td_ref = TOAD(ds.copy(), log_level="ERROR")
        td_ref.compute_shifts("x", run_parallel=False, show_progress=False)

        # Explicitly exercise synchronous, threads, and processes schedulers
        for sched in ("synchronous", "threads", "processes"):
            with dask.config.set(scheduler=sched):
                td = TOAD(ds.chunk({"time": 25}), log_level="ERROR")
                td.compute_shifts(
                    "x",
                    run_parallel=True,
                    n_jobs=2 if sched != "synchronous" else -1,
                    show_progress=(sched == "threads"),
                )
            np.testing.assert_allclose(
                td.data["x_dts"].values,
                td_ref.data["x_dts"].values,
                rtol=1e-12,
                atol=1e-12,
            )

        # Negative n_jobs (< -1) resolves cleanly; n_jobs=0 raises ValueError
        da = ds["x"].chunk({"time": 25})
        assert (
            _dask_compute_kwargs(da, run_parallel=True, n_jobs=-2)["num_workers"] >= 1
        )
        assert _dask_compute_kwargs(da, run_parallel=False, n_jobs=0) == {
            "scheduler": "synchronous"
        }
        with pytest.raises(ValueError, match="n_jobs cannot be 0"):
            TOAD(ds.chunk({"time": 25}), log_level="ERROR").compute_shifts(
                "x", run_parallel=True, n_jobs=0, show_progress=False
            )

        # Distributed client scheduler should not receive num_workers kwarg
        def _fake_dist_get(*args, **kwargs):
            return None

        _fake_dist_get.__module__ = "distributed.client"
        with patch("dask.base.get_scheduler", return_value=_fake_dist_get):
            assert _dask_compute_kwargs(da, run_parallel=True, n_jobs=2) == {}

        # _process_with_dask rejects unchunked DataArrays
        with pytest.raises(RuntimeError, match="Dask backend requires chunked data"):
            _process_with_dask(
                ASDETECT(),
                da=ds["x"],
                time_dim="time",
                space_dims=["lat", "lon"],
                times_1d=ds["time"].values,
            )
