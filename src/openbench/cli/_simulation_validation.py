"""Shared validation helpers for simulation inputs used by CLI commands."""

from __future__ import annotations

import os
import re
from pathlib import Path

from openbench.config.schema import OpenBenchConfig

_UNRESOLVED_ENV_RE = re.compile(r"(\$\{?[A-Za-z_][A-Za-z0-9_]*\}?|%[A-Za-z_][A-Za-z0-9_]*%)")


def simulation_root_errors(cfg: OpenBenchConfig) -> list[tuple[str, str]]:
    """Return validation errors for local simulation root directories."""
    errors: list[tuple[str, str]] = []
    for label, entry in cfg.simulation.items():
        raw = str(entry.root_dir).strip()
        if not raw:
            errors.append((label, "Simulation root is empty"))
            continue

        expanded = os.path.expandvars(os.path.expanduser(raw))
        if _UNRESOLVED_ENV_RE.search(expanded):
            errors.append(
                (
                    label,
                    f"Simulation root contains unresolved environment variable: {raw}",
                )
            )
            continue

        path = Path(expanded)
        if not path.exists() or not path.is_dir():
            errors.append((label, f"Simulation root does not exist: {path}"))
        elif str(getattr(entry, "model", "")).lower() in {"mpas", "mpas_colm", "mpas-colm"} and not getattr(
            entry, "mpas", None
        ):
            from openbench.data.mpas_discovery import has_native_snapshots

            try:
                if has_native_snapshots(path.resolve()):
                    errors.append(
                        (
                            label,
                            "Native MPAS snapshots require mpas.mesh_file. "
                            "Use openbench init --sim-root DIR to detect the mesh.",
                        )
                    )
            except (OSError, ValueError) as exc:
                errors.append((label, str(exc)))

    return errors
