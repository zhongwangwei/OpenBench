"""System resource sizing helpers for dataset processing."""

from __future__ import annotations

from functools import lru_cache
import logging
import os
from math import ceil
from pathlib import Path, PurePosixPath
import re
from typing import Any, Dict

logger = logging.getLogger(__name__)

try:
    import psutil
except ImportError:  # pragma: no cover - optional dependency fallback
    psutil = None


def _cgroup_cpu_limit() -> int | None:
    """Return the Linux cgroup CPU quota when exposed by the current mount."""
    try:
        quota, period = Path("/sys/fs/cgroup/cpu.max").read_text(encoding="utf-8").split()[:2]
        if quota != "max":
            return max(1, int(float(quota) / float(period)))
    except (FileNotFoundError, OSError, ValueError):
        pass
    try:
        quota = float(Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us").read_text(encoding="utf-8"))
        period = float(Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us").read_text(encoding="utf-8"))
        if quota > 0 and period > 0:
            return max(1, int(quota / period))
    except (FileNotFoundError, OSError, ValueError):
        pass
    return None


def effective_cpu_count(host_count: int | None = None) -> int:
    """Return CPUs available to this process, respecting affinity and cgroups."""
    counts = [max(1, int(host_count or os.cpu_count() or 1))]
    try:
        counts.append(max(1, len(os.sched_getaffinity(0))))
    except (AttributeError, OSError):
        pass
    cgroup_limit = _cgroup_cpu_limit()
    if cgroup_limit is not None:
        counts.append(cgroup_limit)
    return min(counts)


_CGROUP_ROOT = Path("/sys/fs/cgroup")
_SELF_CGROUP = Path("/proc/self/cgroup")
_SELF_MOUNTINFO = Path("/proc/self/mountinfo")


@lru_cache(maxsize=1)
def _memory_mounts(mountinfo: Path) -> tuple[tuple[bool, PurePosixPath, Path], ...]:
    """Cache mount topology only. Membership and usage can change between tasks."""
    try:
        lines = mountinfo.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeError):
        return ()

    def unescape(value):
        return re.sub(r"\\(040|011|012|134)", lambda m: chr(int(m[1], 8)), value)

    mounts = []
    for line in lines:
        left, _, right = line.partition(" - ")
        fields, fs = left.split(), right.split()
        if len(fields) < 5 or len(fs) < 3:
            continue
        v1 = fs[0] == "cgroup"
        if fs[0] != "cgroup2" and not (v1 and "memory" in fs[2].split(",")):
            continue
        root, mount = PurePosixPath(unescape(fields[3])), Path(unescape(fields[4]))
        if root.is_absolute() and mount.is_absolute():
            mounts.append((v1, root, mount))
    return tuple(mounts)


def _cgroup_available_memory() -> int | None:
    """Find the tightest remaining v1/v2 memory quota, including parent groups."""
    mounts = _memory_mounts(_SELF_MOUNTINFO)
    if not mounts:
        if not _CGROUP_ROOT.is_dir():
            return None
        mounts = ((False, PurePosixPath("/"), _CGROUP_ROOT), (True, PurePosixPath("/"), _CGROUP_ROOT / "memory"))
    try:
        entries = _SELF_CGROUP.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeError):
        entries = []
    remaining = []
    for v1, root, mount in mounts:
        limit, usage = ("memory.limit_in_bytes", "memory.usage_in_bytes") if v1 else ("memory.max", "memory.current")
        directories = {mount}
        for line in entries:
            fields = line.split(":", 2)
            if len(fields) != 3 or ("memory" if v1 else "") not in fields[1].split(","):
                continue
            path = PurePosixPath(fields[2])
            if path.anchor != "/" or ".." in path.parts:
                continue
            # A bind mount strips its hierarchy root. A cgroup namespace
            # can already express membership relative to the mounted subtree.
            relative = path.relative_to(root) if path.is_relative_to(root) else path.relative_to("/")
            directory = mount
            for part in relative.parts:
                directory = directory / part
                directories.add(directory)
        for directory in directories:
            try:
                maximum = int((directory / limit).read_text(encoding="ascii"))
                if maximum < 0 or maximum >= 2**60:  # v1 unlimited sentinel
                    continue
                current = int((directory / usage).read_text(encoding="ascii"))
            except (OSError, ValueError):
                continue
            remaining.append(max(0, maximum - current))
    return min(remaining, default=None)


def streamflow_worker_limit() -> int:
    """Budget for plots, grid reads and the parent using currently free RAM."""
    try:
        available = psutil.virtual_memory().available if psutil is not None else None
    except Exception:
        available = None
    # If system memory is unknown, allow at most two workers.
    available = available if available is not None else 5 * 1024**3
    quota = _cgroup_available_memory()
    if quota is not None:
        available = min(available, quota)
    # Leave about 2 GiB for the parent and allow 1.5 GiB per worker.
    return 4 if available >= 8 * 1024**3 else 2 if available >= 5 * 1024**3 else 1


def station_worker_budget(core_budget: int | None, *, item: str = "") -> int:
    """Resolve automatic worker sentinels before applying the memory limit."""
    if core_budget is None or core_budget <= 0:
        core_budget = effective_cpu_count()
    if item.casefold() == "streamflow":
        core_budget = min(core_budget, streamflow_worker_limit())
    return core_budget


def auto_station_workers(core_budget: int | None, station_count: int, *, item: str = "") -> int:
    """Amortize process startup over roughly 16 stations per worker."""
    return max(1, min(station_worker_budget(core_budget, item=item), ceil(station_count / 16)))


_NATIVE_THREAD_LIMITER = None


def limit_native_threads() -> None:
    """Limit BLAS/OpenMP thread pools inside a process worker."""
    global _NATIVE_THREAD_LIMITER
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[name] = "1"
    try:
        from threadpoolctl import threadpool_limits

        _NATIVE_THREAD_LIMITER = threadpool_limits(limits=1)
    except ImportError:  # pragma: no cover - scikit-learn normally provides it
        _NATIVE_THREAD_LIMITER = None


def get_system_resources():
    """
    Get system resources information with cross-platform compatibility.

    Returns:
        dict: Dictionary containing system resource information
    """
    import platform

    result = {
        "total_memory_gb": 8,  # Default values
        "available_memory_gb": 4,
        "cpu_count": 4,
        "cpu_freq_mhz": 0,
    }

    # psutil is optional; keep quiet defaults when it is not installed.
    cpu_freq_from_psutil = False
    if psutil is not None:
        try:
            memory_info = psutil.virtual_memory()
            result["total_memory_gb"] = memory_info.total / (1024**3)
            result["available_memory_gb"] = memory_info.available / (1024**3)
        except Exception as e:
            logging.warning(f"Failed to get memory info: {e}")

        try:
            cpu_count = psutil.cpu_count(logical=False)
            if cpu_count is not None:
                result["cpu_count"] = effective_cpu_count(cpu_count)
            else:
                result["cpu_count"] = effective_cpu_count(psutil.cpu_count(logical=True) or 4)
        except Exception as e:
            logging.warning(f"Failed to get CPU count: {e}")

        try:
            cpu_freq_info = psutil.cpu_freq()
            if cpu_freq_info is not None and hasattr(cpu_freq_info, "max") and cpu_freq_info.max:
                result["cpu_freq_mhz"] = cpu_freq_info.max
                cpu_freq_from_psutil = True
            elif cpu_freq_info is not None and hasattr(cpu_freq_info, "current") and cpu_freq_info.current:
                result["cpu_freq_mhz"] = cpu_freq_info.current
                cpu_freq_from_psutil = True
        except Exception as e:
            logging.debug(f"psutil.cpu_freq() failed: {e}")

    # If psutil didn't work, try platform-specific fallbacks
    if not cpu_freq_from_psutil:
        try:
            system = platform.system().lower()
            if system == "darwin":  # macOS
                result["cpu_freq_mhz"] = _get_macos_cpu_freq()
            elif system == "linux":
                result["cpu_freq_mhz"] = _get_linux_cpu_freq()
            elif system == "windows":
                result["cpu_freq_mhz"] = _get_windows_cpu_freq()
        except Exception as e:
            logging.debug(f"Platform-specific CPU frequency detection failed: {e}")
            # CPU frequency is optional, so we continue with 0

    return result


def _get_macos_cpu_freq():
    """Get CPU frequency on macOS."""
    try:
        import subprocess

        # For Apple Silicon Macs, try sysctl to get CPU frequency
        try:
            result = subprocess.run(["sysctl", "-n", "hw.cpufrequency_max"], capture_output=True, text=True, timeout=5)
            if result.returncode == 0 and result.stdout.strip().isdigit():
                # Convert Hz to MHz
                return float(result.stdout.strip()) / 1000000
        except Exception as e:
            logger.debug("sysctl hw.cpufrequency_max failed: %s", e)

        # Try alternative sysctl commands for Apple Silicon
        try:
            result = subprocess.run(["sysctl", "-n", "hw.cpufrequency"], capture_output=True, text=True, timeout=5)
            if result.returncode == 0 and result.stdout.strip().isdigit():
                # Convert Hz to MHz
                return float(result.stdout.strip()) / 1000000
        except Exception as e:
            logger.debug("sysctl hw.cpufrequency failed: %s", e)

        # For Intel Macs or fallback, try system_profiler
        result = subprocess.run(["system_profiler", "SPHardwareDataType"], capture_output=True, text=True, timeout=5)
        if result.returncode == 0:
            import re

            for line in result.stdout.split("\n"):
                if "Processor Speed" in line:
                    # Extract frequency (e.g., "2.3 GHz" -> 2300)
                    match = re.search(r"(\d+\.?\d*)\s*GHz", line)
                    if match:
                        return float(match.group(1)) * 1000
                elif "Chip:" in line and "Apple" in line:
                    # For Apple Silicon, provide estimated frequencies based on chip model
                    if "M1" in line:
                        return 3200  # M1 estimated max frequency
                    elif "M2" in line:
                        return 3500  # M2 estimated max frequency
                    elif "M3" in line:
                        return 4000  # M3 estimated max frequency
                    elif "M4" in line:
                        return 4400  # M4 estimated max frequency

        return 0
    except Exception as e:
        logger.debug("macOS CPU frequency detection failed: %s", e)
        return 0


def _get_linux_cpu_freq():
    """Get CPU frequency on Linux."""
    try:
        # Try reading from /proc/cpuinfo
        with open("/proc/cpuinfo", "r") as f:
            for line in f:
                if line.startswith("cpu MHz"):
                    return float(line.split(":")[1].strip())
        return 0
    except Exception as e:
        logger.debug("Linux CPU frequency detection failed: %s", e)
        return 0


def _get_windows_cpu_freq():
    """Get CPU frequency on Windows."""
    try:
        import subprocess

        # Try wmic command
        result = subprocess.run(
            ["wmic", "cpu", "get", "MaxClockSpeed", "/format:value"], capture_output=True, text=True, timeout=5
        )
        if result.returncode == 0:
            for line in result.stdout.split("\n"):
                if "MaxClockSpeed=" in line:
                    freq = line.split("=")[1].strip()
                    if freq.isdigit():
                        return float(freq)  # Already in MHz
        return 0
    except Exception as e:
        logger.debug("Windows CPU frequency detection failed: %s", e)
        return 0


def calculate_optimal_chunk_size(dataset_size_gb: float, available_memory_gb: float) -> Dict[str, Any]:
    """
    Calculate optimal chunk size based on dataset size and available memory.

    For small datasets that fit in memory, returns no chunking (None).
    For larger datasets, lets xarray handle chunking via 'auto'.

    Args:
        dataset_size_gb: Size of the dataset in GB
        available_memory_gb: Available memory in GB

    Returns:
        dict: Chunk sizes for time/lat/lon dimensions, or None values for no chunking.
    """
    if dataset_size_gb < available_memory_gb * 0.3:
        # Dataset fits comfortably in memory — no chunking needed
        return {"time": None, "lat": None, "lon": None}
    # Large dataset — let xarray decide chunk sizes
    return {"time": "auto", "lat": "auto", "lon": "auto"}


def calculate_optimal_cores(cpu_count: int, available_memory_gb: float, dataset_size_gb: float) -> int:
    """
    Calculate optimal number of cores based on system resources and dataset size.

    Args:
        cpu_count (int): Number of CPU cores
        available_memory_gb (float): Available memory in GB
        dataset_size_gb (float): Size of the dataset in GB

    Returns:
        int: Optimal number of cores to use
    """
    memory_per_core = dataset_size_gb / cpu_count

    # If memory per core is too high, reduce number of cores
    if memory_per_core > available_memory_gb * 0.8:
        optimal_cores = max(1, int(available_memory_gb * 0.8 / memory_per_core))
    else:
        # Leave one core free for system processes
        optimal_cores = max(1, cpu_count - 1)

    return optimal_cores


__all__ = [
    "get_system_resources",
    "effective_cpu_count",
    "limit_native_threads",
    "calculate_optimal_chunk_size",
    "calculate_optimal_cores",
]
