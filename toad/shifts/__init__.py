"""
Shifts module for TOAD.

This module provides functionality for detecting abrupt shifts in climate data. The main function
`compute_shifts` takes a dataset and a method for detecting abrupt shifts and returns the detected
shifts as an xarray object.

Currently implemented methods:
- ASDETECT: Implementation of the [Boulton+Lenton2019]_
"""

import copy
import logging
from contextlib import nullcontext
from typing import TYPE_CHECKING

import dask
import dask.base
import numpy as np
import xarray as xr
from dask.diagnostics import ProgressBar
from joblib import Parallel, cpu_count, delayed
from tqdm_joblib import tqdm_joblib

from toad._version import __version__
from toad.utils import _attrs, get_unique_variable_name

from .methods.asdetect import ASDETECT, leading_trailing_nan_processable
from .methods.base import ShiftsMethod
from .methods.edge import EDGE

# Currently implemented methods:
# - ASDETECT: Implementation of the [Boulton+Lenton2019]_ algorithm for detecting abrupt shifts

# Expose all methods here
__all__ = ["ASDETECT", "EDGE", "compute_shifts", "ShiftsMethod"]

logger = logging.getLogger("TOAD")

# to avoid circular import we use TYPE_CHECKING for importing TOAD obj
if TYPE_CHECKING:
    from toad.core import TOAD


def compute_shifts(
    td: "TOAD",
    var: str,
    method: ShiftsMethod,
    output_label_suffix: str = "",
    overwrite: bool = False,
    run_parallel: bool = True,
    n_jobs: int = -1,
    show_progress: bool = True,
) -> xr.Dataset:
    """Apply an abrupt shift detection algorithm to a dataset along the specified temporal dimension.

    Args:
        td: TOAD object
        var: Name of the variable in the dataset to analyze for abrupt shifts
        method: The abrupt shift detection algorithm to use. Choose from predefined method objects
            in toad.shifts or create your own following the base class in toad.shifts.methods.base
        output_label_suffix: A suffix to add to the output label. Defaults to "".
        overwrite: Whether to overwrite existing variable. Defaults to False.
        run_parallel: Whether to run the shift detection in parallel. Defaults to True.
            For in-memory arrays, uses Joblib when True and sequential evaluation when
            False. For Dask-backed chunked arrays, uses Dask's active scheduler when
            True and the synchronous (single-threaded) Dask scheduler when False.
        n_jobs: Number of jobs to run in parallel. Defaults to -1 (all available cores
            for Joblib, or the active Dask scheduler/client configuration for Dask).
        show_progress: Whether to show a progress bar during parallel processing. Defaults to True.

    Returns:
        Union[xr.Dataset, xr.DataArray]: If merge_input is True, returns an xarray.Dataset containing
            the original data and the detected shifts. If merge_input is False, returns an
            xarray.DataArray containing the detected shifts.

    Raises:
        ValueError: If data is invalid or required parameters are missing
    """

    """
    Overview of the shifts detection process:
    1. Input validation
    2. Apply the detector
    3. Rename the output variable
    4. Save details as attributes
    5. Merge the detected shifts with the original data or return the detected shifts

    The input data is not modified.
    """

    # check if var is in data
    data_array = td.data.get(var)
    if data_array is None:
        raise ValueError(f"variable {var} not found in dataset!")

    # check that data_array is not empty
    if data_array.size == 0:
        raise ValueError(f"data array for variable {var} is empty!")

    # check that data_array is 3-dimensional
    if data_array.ndim != 3:
        raise ValueError("data must be 3-dimensional: time/forcing x space x space")

    use_dask = data_array.chunks is not None
    if use_dask and run_parallel and n_jobs == 0:
        raise ValueError("n_jobs cannot be 0.")

    # Work on a private copy so the user's method object is never modified
    # (e.g. by a method that keeps a warn-once flag on itself). A custom method
    # is used as given, as before: it may hold state that cannot be copied, or
    # that its author reads back after the call.
    if isinstance(method, (ASDETECT, EDGE)):
        method = _clone_method(method)

    # Record the lmin/lmax actually used. Do not write them back onto ``method``:
    # an automatic lmax must be recomputed for the next series. Resolved before
    # the detector runs, so invalid settings fail early and warn-once flags are
    # already set on the copy that each parallel block clones.
    times_1d = td.numeric_time_values
    resolved_params: dict[str, str] = {}
    if hasattr(method, "_get_segment_lengths"):
        resolved_lmin, resolved_lmax = method._get_segment_lengths(times_1d)
        resolved_params["shifts_lmin"] = str(resolved_lmin)
        resolved_params["shifts_lmax"] = str(resolved_lmax)
    elif isinstance(method, EDGE):
        n = len(times_1d)
        resolved_lmin = method.lmin if method.lmin is not None else int(0.1 * n)
        resolved_lmax = method.lmax if method.lmax is not None else int(0.2 * n)
        resolved_lcutoff = (
            method.lcutoff if method.lcutoff is not None else int(0.02 * n)
        )
        resolved_params["shifts_lmin"] = str(resolved_lmin)
        resolved_params["shifts_lmax"] = str(resolved_lmax)
        resolved_params["shifts_lcutoff"] = str(resolved_lcutoff)

    # Check if the output_label is already in the data
    output_label = f"{var}_dts{output_label_suffix}"
    if not overwrite:
        output_label = get_unique_variable_name(output_label, td.data, logger)
    stale_vars: list[str] = []
    if overwrite and output_label in td.data:
        # Cluster variables computed from the old shifts would be paired with
        # the new shift values by name, so they are dropped too, together with
        # consensus variables built from them. Dropped only once the detector
        # has run, so a failing detector loses nothing.
        dependent = [
            str(name)
            for name, da in td.data.data_vars.items()
            if da.attrs.get(_attrs.SHIFTS_VARIABLE) == output_label
        ]
        dependent += [
            str(name)
            for name, da in td.data.data_vars.items()
            if set(np.atleast_1d(da.attrs.get(_attrs.CLUSTER_VARS, [])).tolist())
            & set(dependent)
        ]
        if dependent:
            logger.warning(
                f"Overwriting {output_label}: dropping cluster variable(s) computed "
                f"from the old shifts: {', '.join(dependent)}."
            )
        stale_vars = [output_label, *dependent]

    # Apply the detector
    logger.debug(f"Applying detector {method.__class__.__name__} to {var}")

    # Create a mask for non-constant, non-NaN, and internal-NaN-free cells, then
    # apply the detector. For Dask-backed arrays, rechunk once (time=-1, chunked
    # space) and evaluate the 2D boolean masks in a single fused Dask pass.
    if use_dask:
        chunked_data = _rechunk_for_dask(
            data_array,
            time_dim=td.time_dim,
            space_dims=td.space_dims,
        )
        mask_compute_kwargs = _dask_compute_kwargs(
            chunked_data, run_parallel=run_parallel, n_jobs=n_jobs
        )
        constant_mask_lazy = chunked_data.min(dim=td.time_dim) == chunked_data.max(
            dim=td.time_dim
        )
        nan_mask_lazy = chunked_data.isnull().all(dim=td.time_dim)
        has_any_nan_lazy = chunked_data.isnull().any(dim=td.time_dim)
        processable_mask_lazy = xr.apply_ufunc(
            leading_trailing_nan_processable,
            chunked_data,
            input_core_dims=[[td.time_dim]],
            vectorize=True,
            dask="parallelized",
            output_dtypes=[bool],
        )
        constant_mask, nan_mask, has_any_nan, processable_mask = dask.compute(
            constant_mask_lazy,
            nan_mask_lazy,
            has_any_nan_lazy,
            processable_mask_lazy,
            **mask_compute_kwargs,
        )

        valid_mask = ~(constant_mask | nan_mask)
        internal_nan_mask = has_any_nan & valid_mask & ~processable_mask
        n_internal_nan = int(internal_nan_mask.sum().item())
        if n_internal_nan > 0:
            logger.warning(
                f"{n_internal_nan} valid grid cells contain internal NaN gaps in their "
                "time series and will be skipped."
            )

        fully_valid_mask = valid_mask & processable_mask
        masked_data_array = chunked_data.where(fully_valid_mask)
        shifts = _process_with_dask(
            method,
            da=masked_data_array,
            time_dim=td.time_dim,
            space_dims=td.space_dims,
            times_1d=td.numeric_time_values,
            fully_valid_mask=fully_valid_mask,
            run_parallel=run_parallel,
            n_jobs=n_jobs,
            show_progress=show_progress,
        )
    else:
        # Create separate masks for constant values and NaN values
        constant_mask = data_array.min(dim=td.time_dim) == data_array.max(
            dim=td.time_dim
        )
        nan_mask = data_array.isnull().all(dim=td.time_dim)

        # Combine masks to get valid cells (not constant and not all NaN)
        valid_mask = ~(constant_mask | nan_mask)

        # Cells with internal NaN gaps are skipped; leading/trailing NaN padding is OK.
        processable_mask = xr.apply_ufunc(
            leading_trailing_nan_processable,
            data_array,
            input_core_dims=[[td.time_dim]],
            vectorize=True,
            dask="allowed",
        )
        internal_nan_mask = (
            data_array.isnull().any(dim=td.time_dim) & valid_mask & ~processable_mask
        )
        n_internal_nan = int(internal_nan_mask.sum().item())
        if n_internal_nan > 0:
            logger.warning(
                f"{n_internal_nan} valid grid cells contain internal NaN gaps in their "
                "time series and will be skipped."
            )

        fully_valid_mask = valid_mask & processable_mask
        masked_data_array = data_array.where(fully_valid_mask)

        # Initialize output array with NaN values
        shifts = xr.full_like(data_array, fill_value=np.nan)

        # Apply detector only to fully valid cells (no all-NaNs, no constants, and no NaNs inside time series)
        if run_parallel:
            valid_shifts = _process_with_joblib(
                method,  # only pass method object here
                da=masked_data_array,
                time_dim=td.time_dim,
                space_dims=td.space_dims,
                times_1d=td.numeric_time_values,
                n_jobs=n_jobs,
                show_progress=show_progress,
            )
        else:
            valid_shifts = xr.apply_ufunc(
                method.fit_predict,
                masked_data_array,
                kwargs={"times_1d": td.numeric_time_values},
                input_core_dims=[[td.time_dim]],
                output_core_dims=[[td.time_dim]],
                vectorize=True,
            ).transpose(*data_array.dims)

        # Update only the valid cells in the output array
        shifts = shifts.where(~fully_valid_mask, valid_shifts)

    # Rename the output variable
    shifts = shifts.rename(output_label)

    # Save method params
    method_params = {
        f"shifts_{param}": str(value)
        for param, value in dict(sorted(vars(method).items())).items()
        if value is not None and not param.startswith("_")
    }
    method_params.update(resolved_params)

    # Save details as attributes
    shifts.attrs.update(
        {
            _attrs.TIME_DIM: td.time_dim,
            _attrs.METHOD_NAME: method.__class__.__name__,
            _attrs.TOAD_VERSION: __version__,
            _attrs.BASE_VARIABLE: var,
            _attrs.VARIABLE_TYPE: _attrs.TYPE_SHIFT,
            **method_params,
        }
    )

    n_constants = int((constant_mask).sum().values)
    n_nans = int((nan_mask).sum().values)
    n_true = int(valid_mask.sum().values)
    skipped_ratio = float(100 * (1 - n_true / valid_mask.size))
    min_shift = float(shifts.min().values)
    mean_shift = float(shifts.mean().values)
    max_shift = float(shifts.max().values)

    logger.info(
        f"New shifts variable \033[1m{output_label}\033[0m: min/mean/max={min_shift:.3f}/{mean_shift:.3f}/{max_shift:.3f} using {n_true} grid cells. "
        f"Skipped {skipped_ratio:.1f}% grid cells: {int(n_nans)} NaN, {int(n_constants)} constant."
    )

    # 6. Merge the detected shifts with the original data
    return xr.merge(
        [td.data.drop_vars(stale_vars), shifts],
        combine_attrs="override",
        compat="override",
    )


def _clone_method(m: ShiftsMethod) -> ShiftsMethod:
    """
    Return an independent deep copy of a ShiftsMethod instance.

    Used when running shift detection on multiple blocks of data in parallel, so that each
    block gets a safe-to-modify copy with exactly the same configuration. A deep copy keeps
    attributes that are None (e.g. ``EDGE(smoothing_scale=None)``), which re-calling the
    constructor without them would replace with the constructor default.
    """
    return copy.deepcopy(m)


def _run_block(
    method: ShiftsMethod,
    block: np.ndarray,
    times_1d: np.ndarray,
    start: int,
) -> tuple[int, np.ndarray]:
    """Run ``fit_predict`` on each row of a ``(cell, time)`` block in a worker."""
    # Make local copy of the method to avoid state issues in the worker
    local_method = _clone_method(method)

    n_time = block.shape[1]
    out = np.empty(block.shape, dtype=np.float32)
    for i, ts in enumerate(block):
        res = local_method.fit_predict(ts, times_1d=times_1d)
        if res.shape != (n_time,):
            raise ValueError(
                "fit_predict must return a 1D array with length equal to the time dimension"
            )
        out[i] = res

    return start, out


def _process_with_joblib(
    method: ShiftsMethod,
    da: xr.DataArray,
    time_dim: str,
    space_dims: list[str],
    times_1d: np.ndarray,
    n_jobs: int = -1,
    show_progress: bool = True,
) -> xr.DataArray:
    """
    Parallelise per-cell fit_predict(ts) with joblib/loky and return an xarray DataArray
    with the same dims as `da` (including time_dim).

    Assumes: method.fit_predict(ts, times_1d=...) -> 1D array of length len(time).
    """

    if da.chunks is not None:
        raise RuntimeError(
            "Joblib backend requires in-memory data. "
            "Chunked arrays should use the Dask backend."
        )

    # Ensure (cell, time) layout
    x = da.transpose(*space_dims, time_dim).stack(cell=space_dims)
    data = np.asarray(x.transpose("cell", time_dim).data)
    n_cell, n_time = data.shape

    # compute block_cells
    # having more blocks/tasks than cores allows joblib to rebalance tasks if one is stalling. 4 is a good number.
    n_workers = cpu_count() if n_jobs == -1 else n_jobs
    n_workers = max(1, min(n_workers, n_cell))
    n_blocks = 4 * n_workers
    block_cells = int(np.ceil(n_cell / n_blocks))

    # guard rails against tiny and huge memory chunks
    block_cells = max(block_cells, 64)  # avoid tiny blocks
    block_cells = min(block_cells, 8192)  # avoid huge memory chunks

    # Partition cells into blocks to reduce scheduler overhead.
    blocks = [(i, min(i + block_cells, n_cell)) for i in range(0, n_cell, block_cells)]
    n_blocks = len(blocks)

    # Use tqdm_joblib for progress bar if enabled
    ctx = (
        tqdm_joblib(
            desc=f"Shift detection ({n_cell} grid cells in {n_blocks} blocks)",
            total=n_blocks,
        )
        if show_progress
        else nullcontext()
    )

    with ctx:  # conditional context
        results = Parallel(
            n_jobs=n_jobs,
            backend="loky",
        )(
            # Pass each block's slice as an argument, so a worker receives only
            # its own cells rather than the whole array captured in a closure.
            delayed(_run_block)(method, data[s:e], times_1d, s)
            for s, e in blocks
        )

    # Reassemble in correct order
    out = np.empty((n_cell, n_time), dtype=np.float32)
    for start, block_out in results:  # type: ignore
        out[start : start + block_out.shape[0], :] = block_out

    # Wrap back to xarray and restore original dims/order
    out_da = xr.DataArray(
        out,
        dims=("cell", time_dim),
        coords={
            "cell": x.coords["cell"],
            time_dim: x.coords[time_dim],
        },
        name=f"{da.name}_shifts" if da.name else "shifts",
        attrs=da.attrs,
    ).unstack("cell")

    # Match original dim order exactly
    return out_da.transpose(*da.dims)


def _build_dask_chunks(
    da: xr.DataArray,
    time_dim: str,
    space_dims: list[str],
) -> dict[str, int]:
    """Build a chunking dictionary for Dask-backed shift detection.

    The temporal dimension is always a single chunk (``-1``) because shift
    detectors operate on full 1D time series. Spatial dimensions that are not
    already split across multiple chunks are divided into up to four chunks
    (``ceil(size / 4)``, at least 1), while caller-supplied multi-chunk spatial
    layouts are preserved.
    """
    chunk_dict: dict[str, int] = {time_dim: -1}
    chunksizes = da.chunksizes if da.chunks is not None else {}
    for space_dim in space_dims:
        existing = chunksizes.get(space_dim, ())
        if len(existing) > 1:
            continue
        size = da.sizes[space_dim]
        chunk_dict[space_dim] = max(1, (size + 3) // 4)
    return chunk_dict


def _rechunk_for_dask(
    da: xr.DataArray,
    time_dim: str,
    space_dims: list[str],
) -> xr.DataArray:
    """Ensure ``da`` has a single chunk along ``time_dim`` and chunked spatial dims."""
    chunk_dict = _build_dask_chunks(da, time_dim=time_dim, space_dims=space_dims)
    if (
        da.chunks is not None
        and len(chunk_dict) == 1
        and len(da.chunksizes[time_dim]) == 1
    ):
        return da
    return da.chunk(chunk_dict)


def _is_distributed_scheduler(da: xr.DataArray) -> bool:
    """Return True if Dask will execute ``da`` on a distributed client."""
    scheduler = dask.base.get_scheduler(collections=[da])
    return scheduler is not None and getattr(scheduler, "__module__", "").startswith(
        "distributed"
    )


def _dask_compute_kwargs(
    da: xr.DataArray,
    run_parallel: bool,
    n_jobs: int,
) -> dict[str, object]:
    """Build keyword arguments passed to Dask ``compute()``."""
    if not run_parallel:
        return {"scheduler": "synchronous"}
    if n_jobs == 0:
        raise ValueError("n_jobs cannot be 0.")
    if n_jobs == -1:
        return {}
    if _is_distributed_scheduler(da):
        logger.debug(
            "Ignoring n_jobs=%s because an active Dask distributed client "
            "manages workers.",
            n_jobs,
        )
        return {}
    num_workers = max(1, cpu_count() + 1 + n_jobs) if n_jobs < 0 else n_jobs
    return {"num_workers": num_workers}


def _fit_predict_1d(
    values_1d: np.ndarray,
    method: ShiftsMethod,
    times_1d: np.ndarray,
    output_dtype: np.dtype,
) -> np.ndarray:
    """Run ``method.fit_predict`` on one 1D series, validating shape and dtype."""
    res = np.asarray(method.fit_predict(values_1d, times_1d=times_1d))
    if res.shape != (values_1d.shape[0],):
        raise ValueError(
            "fit_predict must return a 1D array with length equal to the time dimension"
        )
    if res.dtype != output_dtype:
        res = res.astype(output_dtype, copy=False)
    return res


def _process_with_dask(
    method: ShiftsMethod,
    da: xr.DataArray,
    time_dim: str,
    space_dims: list[str],
    times_1d: np.ndarray,
    fully_valid_mask: xr.DataArray | None = None,
    run_parallel: bool = True,
    n_jobs: int = -1,
    show_progress: bool = True,
) -> xr.DataArray:
    """Parallelise per-cell ``fit_predict`` on a chunked DataArray using Dask.

    Rechunks ``da`` so that ``time_dim`` is a single chunk and unsplit spatial
    dimensions are chunked, applies ``method.fit_predict`` via
    ``xr.apply_ufunc(..., dask="parallelized")``, masks invalid cells to NaN if
    ``fully_valid_mask`` is provided, and computes the result in one pass.
    """
    if da.chunks is None:
        raise RuntimeError(
            "Dask backend requires chunked data. "
            "In-memory arrays should use the Joblib or serial backend."
        )

    chunked_da = _rechunk_for_dask(da, time_dim=time_dim, space_dims=space_dims)
    output_dtype = np.result_type(chunked_da.dtype, np.float32)

    valid_shifts = xr.apply_ufunc(
        _fit_predict_1d,
        chunked_da,
        kwargs={
            "method": method,
            "times_1d": times_1d,
            "output_dtype": output_dtype,
        },
        input_core_dims=[[time_dim]],
        output_core_dims=[[time_dim]],
        vectorize=True,
        dask="parallelized",
        output_dtypes=[output_dtype],
    ).transpose(*da.dims)

    if fully_valid_mask is not None:
        valid_shifts = valid_shifts.where(fully_valid_mask)

    compute_kwargs = _dask_compute_kwargs(
        valid_shifts, run_parallel=run_parallel, n_jobs=n_jobs
    )
    use_progress = show_progress and not _is_distributed_scheduler(valid_shifts)
    ctx = ProgressBar() if use_progress else nullcontext()
    with ctx:
        return valid_shifts.compute(**compute_kwargs)
