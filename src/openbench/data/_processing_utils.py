"""Small processing utilities kept outside the DatasetProcessing classes."""

from __future__ import annotations

import functools
import logging
import os
import re
import time
from typing import Callable

from .coordinates import COORDINATE_MAP

logger = logging.getLogger(__name__)

try:
    import psutil

    _HAS_PSUTIL = True
except ImportError:
    _HAS_PSUTIL = False
    logging.warning("psutil not available. Performance monitoring will be limited.")


def regional_grid(processor, datasource):
    """Only grid-to-grid evaluations may discard cells outside the project bounds."""
    return (
        datasource in {"ref", "sim"}
        and getattr(processor, "ref_data_type", None) == getattr(processor, "sim_data_type", None) == "grid"
        and all(getattr(processor, k, None) is not None for k in ("min_lat", "max_lat", "min_lon", "max_lon"))
        and (processor.min_lat > -90 or processor.max_lat < 90 or processor.min_lon > -180 or processor.max_lon < 180)
    )


def regional_grid_masks(processor, lat, lon):
    """Use the same remapping neighbours for planning reads and clipping fields."""
    import numpy as np

    target_step = float(getattr(processor, "compare_grid_res", None) or 0)

    def mask(values, lo, hi, *, cyclic=False):
        if values.size < 2:
            return np.ones(values.size, dtype=bool)
        steps = np.diff(np.sort(values.astype(float, copy=False)))
        # Cutting an irregular axis can change inferred cell edges or close a real gap.
        if np.ptp(steps) > 1e-4:
            return np.ones(values.size, dtype=bool)
        halo = max(1, steps.max(), target_step)
        lo, hi = lo - halo, hi + halo
        inside = (values >= lo) & (values <= hi)
        if cyclic:
            for shift in (-360, 360):
                inside |= (values >= lo + shift) & (values <= hi + shift)
        if inside.sum() < 2:
            inside[:] = True
        return inside

    rows = mask(lat, processor.min_lat, processor.max_lat)
    # Pole padding uses the mean over the entire outer latitude band.
    if lat.size > 1:
        dy = np.max(np.abs(np.diff(lat.astype(float, copy=False))))
        south, north = lat.min(), lat.max()
        if (processor.min_lat <= south <= -90 + dy) or (processor.max_lat >= north >= 90 - dy):
            return rows, np.ones(lon.size, dtype=bool)
    return rows, mask(lon, processor.min_lon, processor.max_lon, cyclic=True)


def parse_time_offset(offset_str: str):
    """Parse a strict calendar-aware offset including years.

    The zero offset is handled by the caller (it need not have a unit).
    Invalid nonzero configuration must not silently shift to zero.
    """
    import pandas as pd

    match = re.fullmatch(
        r"([+-]?\d+)\s*(hours?|days?|months?|years?)",
        str(offset_str).strip(),
        flags=re.IGNORECASE,
    )
    if match is None:
        raise ValueError(f"Invalid time offset: {offset_str!r}")

    value = int(match.group(1))
    unit = match.group(2).lower()
    if unit.startswith("hour"):
        return pd.DateOffset(hours=value)
    if unit.startswith("day"):
        return pd.DateOffset(days=value)
    if unit.startswith("month"):
        return pd.DateOffset(months=value)
    return pd.DateOffset(years=value)


def get_coordinate_map() -> dict[str, str]:
    """Return a copy of the shared coordinate mapping."""
    return dict(COORDINATE_MAP)


def performance_monitor(func: Callable = None, *, silent_on_error: bool = False) -> Callable:
    """Enhanced decorator to monitor function performance with error handling.

    Args:
        func: The function to decorate
        silent_on_error: If True, don't log errors (only re-raise them)
    """

    def decorator(f: Callable) -> Callable:
        @functools.wraps(f)
        def wrapper(*args, **kwargs):
            start_time = time.time()
            if _HAS_PSUTIL:
                try:
                    process = psutil.Process(os.getpid())
                    start_mem = process.memory_info().rss / 1024 / 1024 / 1024  # Convert to GB
                    start_cpu = process.cpu_percent()
                except Exception as e:
                    logging.warning(f"Failed to get system resources: {e}")
                    start_mem = 0
                    start_cpu = 0
            else:
                start_mem = 0
                start_cpu = 0

            try:
                # Execute the function
                result = f(*args, **kwargs)

                end_time = time.time()
                execution_time = end_time - start_time

                if _HAS_PSUTIL:
                    try:
                        end_mem = process.memory_info().rss / 1024 / 1024 / 1024  # Convert to GB
                        end_cpu = process.cpu_percent()
                        memory_used = end_mem - start_mem
                        cpu_used = end_cpu - start_cpu
                    except Exception as e:
                        logging.warning(f"Failed to get end system resources: {e}")
                        memory_used = 0
                        cpu_used = 0
                else:
                    memory_used = 0
                    cpu_used = 0

                # Log performance
                logging.debug(f"Performance for {f.__name__}:")
                logging.debug(f"  Execution time: {execution_time:.2f} seconds")
                if _HAS_PSUTIL:
                    logging.debug(f"  Memory usage: {memory_used:.3f} GB")
                    logging.debug(f"  CPU usage: {cpu_used:.1f}%")

                # Log warning if memory usage is high
                if _HAS_PSUTIL:
                    try:
                        total_memory = psutil.virtual_memory().total / (1024**3)
                        if memory_used > 0.8 * total_memory:  # 80% of total memory
                            logging.warning(f"High memory usage detected in {f.__name__}: {memory_used:.3f} GB")
                    except Exception as e:
                        logging.debug(f"Failed to check total memory: {e}")

                return result

            except Exception as e:
                # Log error with performance context (unless silent)
                end_time = time.time()
                execution_time = end_time - start_time

                if _HAS_PSUTIL:
                    try:
                        end_mem = process.memory_info().rss / 1024 / 1024 / 1024
                        memory_used = end_mem - start_mem
                    except Exception as e:
                        logger.debug("Failed to read end memory usage: %s", e)
                        memory_used = 0
                else:
                    memory_used = 0

                if not silent_on_error:
                    if isinstance(e, (FileNotFoundError, ValueError)):
                        # Expected errors: log at debug to avoid noisy cascaded messages
                        logging.debug(f"Error in {f.__name__} after {execution_time:.2f}s: {e}")
                    else:
                        logging.error(
                            f"Error in {f.__name__} after {execution_time:.2f}s and using {memory_used:.3f} GB:"
                        )
                        logging.error(str(e))
                raise

        return wrapper

    # Support both @performance_monitor and @performance_monitor(silent_on_error=True)
    if func is None:
        return decorator
    return decorator(func)
