"""Controller-aware registry access for local and remote GUI sessions."""

from __future__ import annotations

import json
import logging
from typing import Any

logger = logging.getLogger(__name__)

from openbench.data.registry.manager import (
    _auto_resolve_variant,
    _build_model,
    _build_reference,
    canonical_model_key,
    model_snapshot_overlay,
    reference_choices,
    reference_lookup_key,
)
from openbench.data.registry.schema import ModelProfile, ReferenceDataset
from openbench.data.registry.station_names import canonical_station_name, canonical_station_overlays, station_products
from openbench.util.names import canonical_variable_name, normalize_name

_REMOTE_CACHE: dict[tuple, "RemoteRegistrySnapshot"] = {}


_SNAPSHOT_SCRIPT = """
import json
from openbench.data.registry.manager import get_registry

registry = get_registry()
try:  # servers on an older OpenBench have no hints; the snapshot must still load
    from openbench.data.registry.overlay_audit import overlay_hints
    hints = overlay_hints()
except Exception:
    hints = []
print(json.dumps({
    "references": [ref.to_dict() for ref in getattr(registry, "all_references", registry.list_references)()],
    "deleted_references": sorted(getattr(registry, "_deleted_references", ())),
    "models": [model.to_dict() for model in registry.list_models()],
    "model_aliases": getattr(registry, "_model_aliases", {}),
    "overlay_hints": hints,
}, ensure_ascii=False))
"""


def _remote_crud_script(action: str, name: str, payload: dict | None = None) -> str:
    return f"""
import json
from openbench.data.registry.manager import get_registry, _build_model, _build_reference

registry = get_registry()
action = {action!r}
name = {name!r}
payload = json.loads({json.dumps(payload or {})!r})
if action == "save_reference":
    registry.save_reference(name, _build_reference(payload))
elif action == "delete_reference":
    registry.delete_reference(name)
elif action == "save_model":
    registry.save_model(name, _build_model(payload))
elif action == "delete_model":
    registry.delete_model(name)
else:
    raise ValueError("unknown registry action: %s" % action)
print(json.dumps({{"ok": True}}, ensure_ascii=False))
"""


def _is_remote_controller(controller) -> bool:
    checker = getattr(controller, "is_remote_mode", None)
    if callable(checker):
        return bool(checker())
    return False


def _remote_settings(controller) -> dict[str, Any]:
    getter = getattr(controller, "remote_settings", None)
    if callable(getter):
        return getter() or {}
    return {}


def _configured_source_path(settings: dict[str, Any]) -> str:
    source_path = str(settings.get("openbench_source_path") or "").strip()
    package_path = str(settings.get("openbench_package_path") or "").strip().replace("\\", "/").rstrip("/")
    if not source_path and package_path.endswith("/src/openbench"):
        source_path = package_path[: -len("/src/openbench")]
    return source_path


def _ssh_manager(controller):
    if hasattr(controller, "storage"):
        from openbench.gui.path_utils import get_remote_ssh_manager

        ssh = get_remote_ssh_manager(controller)
    else:  # lightweight controller doubles used outside the GUI
        ssh = getattr(controller, "ssh_manager", None)
    if ssh is None:
        raise RuntimeError("Remote registry requires a connected SSH manager")
    return ssh


def _target_identity(ssh_manager) -> tuple:
    getter = getattr(ssh_manager, "get_active_target_identity", None)
    identity = getter() if callable(getter) else None
    if identity is None:
        raise RuntimeError("Remote registry requires an active SSH target")
    return tuple(identity)


def _execution_context(settings: dict[str, Any]) -> tuple[str, str, str]:
    return (
        str(settings.get("python_path") or ""),
        str(settings.get("conda_env") or ""),
        _configured_source_path(settings),
    )


def _cache_key(controller, ssh_manager) -> tuple:
    return (_target_identity(ssh_manager),) + _execution_context(_remote_settings(controller))


def _remote_bootstrap(openbench_source_path: str) -> str:
    if not openbench_source_path:
        return ""
    root = openbench_source_path.rstrip("/")
    return (
        "import os\n"
        "import sys\n"
        f"for _path in ({json.dumps(root)}, {json.dumps(root + '/src')}):\n"
        "    _path = os.path.expanduser(_path)\n"
        "    if _path not in sys.path:\n"
        "        sys.path.insert(0, _path)\n"
    )


def _remote_json(controller, script: str):
    from openbench.gui import remote_python

    settings = _remote_settings(controller)
    script = _remote_bootstrap(_configured_source_path(settings)) + script
    return remote_python.run_remote_python_json(
        _ssh_manager(controller),
        script,
        python_path=settings.get("python_path", ""),
        conda_env=settings.get("conda_env", ""),
    )


def _load_remote_snapshot(controller, cache_key: tuple) -> "RemoteRegistrySnapshot":
    payload = _remote_json(controller, _SNAPSHOT_SCRIPT)
    return RemoteRegistrySnapshot(controller, cache_key[0], payload, cache_key=cache_key)


def _build_remote_reference(data: dict) -> ReferenceDataset:
    """Rehydrate remote data without resolving its paths against local settings."""
    return _build_reference(data, expand_paths=False)


class RemoteRegistrySnapshot:
    """Read-only in-memory registry mirror with remote write-through methods."""

    supports_variable_grid_resolution = True
    RESOLUTION_SUFFIXES = ("_LowRes", "_MidRes", "_HigRes")

    def __init__(self, controller, identity: tuple, payload: dict[str, Any], *, cache_key: tuple | None = None):
        self._controller = controller
        self._identity = identity
        self._cache_key = cache_key or (identity, "", "", "")
        self.last_resolve_reason = ""
        self._references: dict[str, ReferenceDataset] = {}
        self._models: dict[str, ModelProfile] = {}
        self._model_aliases: dict[str, str] = {}
        self._var_index: dict[str, list[str]] = {}
        self.overlay_hints: list[str] = []
        self._replace(payload)

    @property
    def target_identity(self) -> tuple:
        return self._identity

    def _replace(self, payload: dict[str, Any]) -> None:
        self._references.clear()
        self._models.clear()
        items = payload.get("references", []) if isinstance(payload, dict) else []
        deleted = payload.get("deleted_references") if isinstance(payload, dict) else None
        self._deleted_references = {normalize_name(name) for name in deleted or ()}
        raw_refs = {item["name"]: item for item in items if isinstance(item, dict) and "name" in item}
        try:
            canonical_refs = canonical_station_overlays(raw_refs, rename_lists=False)
        except ValueError as exc:
            logger.warning("Remote registry station alias migration skipped due to conflict: %s", exc)
            canonical_refs = {}
            for name, item in raw_refs.items():
                try:
                    canonical_refs.update(canonical_station_overlays({name: item}, rename_lists=False))
                except ValueError as item_exc:
                    logger.warning("Skipping conflicting remote reference '%s': %s", name, item_exc)
        for item in canonical_refs.values():
            ref = _build_remote_reference(item)
            self._references[normalize_name(ref.name)] = ref
        for item in payload.get("models", []) if isinstance(payload, dict) else []:
            model = _build_model(item)
            # Older servers expose both CoLM and its versioned copy.
            key = canonical_model_key(model.name)
            if key == "colm":
                model.name = "CoLM"
            self._models[key] = model
        self._model_aliases = {
            normalize_name(alias): canonical_model_key(target)
            for alias, target in (payload.get("model_aliases", {}) if isinstance(payload, dict) else {}).items()
        }
        hints = payload.get("overlay_hints") if isinstance(payload, dict) else None
        self.overlay_hints = [str(hint) for hint in hints] if isinstance(hints, list) else []
        self._build_var_index()

    def _build_var_index(self) -> None:
        self._var_index.clear()
        for key, ref in self._references.items():
            for var_name in ref.variables:
                self._var_index.setdefault(normalize_name(canonical_variable_name(var_name)), []).append(key)

    def _ensure_current_target(self) -> None:
        current = _cache_key(self._controller, _ssh_manager(self._controller))
        if current != self._cache_key:
            raise RuntimeError("Remote registry target or execution context changed; refresh the controller registry")

    def refresh(self) -> "RemoteRegistrySnapshot":
        self._ensure_current_target()
        fresh = _load_remote_snapshot(self._controller, self._cache_key)
        self._replace(
            {
                "references": [ref.to_dict() for ref in fresh._references.values()],
                "deleted_references": fresh._deleted_references,
                "models": [model.to_dict() for model in fresh.list_models()],
                "model_aliases": fresh._model_aliases,
                "overlay_hints": fresh.overlay_hints,
            }
        )
        return self

    def list_references(self) -> list[ReferenceDataset]:
        self._ensure_current_target()
        return reference_choices("", sorted(self._references.values(), key=lambda ref: ref.name))

    def get_reference(
        self,
        name: str,
        sim_tim_res: str | None = None,
        sim_grid_res: float | None = None,
        *,
        var_name: str | None = None,
        resolve_retired_alias: bool = True,
    ) -> ReferenceDataset | None:
        self._ensure_current_target()
        key = reference_lookup_key(
            name,
            self._references,
            var_name,
            deleted=self._deleted_references,
            resolve_retired_alias=resolve_retired_alias,
        )
        if key in self._references:
            self.last_resolve_reason = ""
            return self._references[key]

        variants = self.get_resolution_variants(key, resolve_retired_alias=resolve_retired_alias)
        if not variants:
            self.last_resolve_reason = ""
            return None
        if sim_tim_res is None and sim_grid_res is None:
            self.last_resolve_reason = ""
            return None
        ref, reason = _auto_resolve_variant(
            variants, sim_tim_res=sim_tim_res, sim_grid_res=sim_grid_res, var_name=var_name
        )
        self.last_resolve_reason = reason
        return ref

    def get_resolution_variants(
        self,
        base_name: str,
        *,
        resolve_retired_alias: bool = True,
    ) -> dict[str, ReferenceDataset]:
        self._ensure_current_target()
        variants = {}
        base_key = reference_lookup_key(
            base_name,
            self._references,
            deleted=self._deleted_references,
            resolve_retired_alias=resolve_retired_alias,
        )
        for suffix in self.RESOLUTION_SUFFIXES:
            full_key = reference_lookup_key(
                f"{base_key}{suffix}",
                self._references,
                deleted=self._deleted_references,
                resolve_retired_alias=resolve_retired_alias,
            )
            if full_key in self._references:
                variants[suffix[1:]] = self._references[full_key]
        if base_key in self._references and not variants:
            variants["default"] = self._references[base_key]
        return variants

    def references_for_variable(self, variable: str) -> list[ReferenceDataset]:
        self._ensure_current_target()
        variable_key = normalize_name(canonical_variable_name(variable))
        refs = [self._references[key] for key in self._var_index.get(variable_key, []) if key in self._references]
        return reference_choices(variable_key, refs)

    def reference_statuses(self, variables, years, *, data_root="", overrides=None, zenodo=None):
        """Check paths on the selected server in one call, never on the desktop."""
        self._ensure_current_target()
        params = dict(variables=variables, years=years, data_root=data_root, overrides=overrides)
        if zenodo is not None:
            params["zenodo"] = zenodo
        request = json.dumps(params)
        script = f"""
import inspect
import json
from importlib import import_module
try:
    guidance = import_module("openbench.data.path_guidance")
except ModuleNotFoundError as exc:
    if exc.name != "openbench.data.path_guidance":
        raise
    guidance = None
reference_statuses = getattr(guidance, "reference_statuses", None)
request = json.loads({request!r})
if reference_statuses is None or ("zenodo" in request and "zenodo" not in inspect.signature(reference_statuses).parameters):
    print("null")
else:
    from openbench.data.registry.manager import get_registry
    print(json.dumps(reference_statuses(get_registry(), **request)))
"""
        result = _remote_json(self._controller, script)
        self._ensure_current_target()
        if result is None:
            return None
        return {
            variable: {canonical_station_name(name, variable): status for name, status in statuses.items()}
            for variable, statuses in result.items()
        }

    def list_models(self) -> list[ModelProfile]:
        self._ensure_current_target()
        return sorted(self._models.values(), key=lambda model: model.name)

    def get_model(self, name: str) -> ModelProfile | None:
        self._ensure_current_target()
        key = canonical_model_key(name)
        result = self._models.get(key)
        if result is not None:
            return result
        alias = self._model_aliases.get(key)
        return self._models.get(alias) if alias else None

    def save_reference(self, name: str, dataset: ReferenceDataset) -> None:
        self._ensure_current_target()
        name = canonical_station_name(name)
        if station_products(name):
            raise ValueError("Select an individual station product before saving.")
        _remote_json(self._controller, _remote_crud_script("save_reference", name, {**dataset.to_dict(), "name": name}))
        self.refresh()

    def delete_reference(self, name: str) -> None:
        self._ensure_current_target()
        name = canonical_station_name(name)
        if station_products(name):
            raise ValueError("Select an individual station product before deleting.")
        _remote_json(self._controller, _remote_crud_script("delete_reference", name))
        self.refresh()

    def save_model(self, name: str, profile: ModelProfile) -> None:
        self._ensure_current_target()
        _remote_json(self._controller, _remote_crud_script("save_model", name, model_snapshot_overlay(profile)))
        self.refresh()

    def delete_model(self, name: str) -> None:
        self._ensure_current_target()
        _remote_json(self._controller, _remote_crud_script("delete_model", name))
        self.refresh()


def get_registry(controller=None, *, refresh: bool = False):
    """Return the local RegistryManager or a cached remote snapshot for ``controller``."""
    if controller is None or not _is_remote_controller(controller):
        from openbench.data.registry.manager import get_registry as get_local_registry

        return get_local_registry()

    ssh = _ssh_manager(controller)
    key = _cache_key(controller, ssh)
    if refresh or key not in _REMOTE_CACHE:
        _REMOTE_CACHE[key] = _load_remote_snapshot(controller, key)
    return _REMOTE_CACHE[key]


def refresh_registry(controller=None):
    """Force reload the registry backing ``controller`` and return it."""
    if controller is None or not _is_remote_controller(controller):
        from openbench.data.registry.manager import clear_registry_cache, get_registry as get_local_registry

        clear_registry_cache()
        return get_local_registry()
    return get_registry(controller, refresh=True)


def clear_remote_cache_for_target(ssh_manager) -> None:
    """Drop all cached snapshots for the active SSH target."""
    identity = _target_identity(ssh_manager)
    for key in list(_REMOTE_CACHE):
        if key and key[0] == identity:
            _REMOTE_CACHE.pop(key, None)


def clear_registry(controller=None) -> None:
    """Clear local or remote registry cache for ``controller``."""
    if controller is None or not _is_remote_controller(controller):
        from openbench.data.registry.manager import clear_registry_cache

        clear_registry_cache()
        return
    try:
        clear_remote_cache_for_target(_ssh_manager(controller))
    except RuntimeError:
        _REMOTE_CACHE.clear()
