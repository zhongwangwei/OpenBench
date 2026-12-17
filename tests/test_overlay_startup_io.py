"""Startup checks need bundled catalogs only for overlays with entries."""

from openbench.data.registry import manager
from openbench.data.registry import overlay_audit as audit


def test_empty_sync_and_audit_skip_bundled_catalogs(tmp_path, monkeypatch):
    refs = tmp_path / "references"
    refs.mkdir()
    overlay = refs / "reference_catalog.yaml"
    overlay.write_text("{}\n", encoding="utf-8")
    original = audit._load_yaml
    reads = []

    def track(path, **kwargs):
        reads.append(path)
        return original(path, **kwargs)

    monkeypatch.setattr(audit, "_load_yaml", track)
    audit._sync_catalog("references", manager.REGISTRY_DIR / overlay.name, overlay)
    result = audit.audit_overlays(tmp_path)
    assert result.references.exists and not result.models.exists
    assert not result.references.entries
    assert not any(path.parent == manager.REGISTRY_DIR for path in reads)


def test_separate_entry_alone_loads_only_its_bundled_catalog(tmp_path, monkeypatch):
    refs = tmp_path / "references"
    refs.mkdir()
    (refs / "custom.yaml").write_text("Custom: {description: sample}\n", encoding="utf-8")
    original = audit._load_yaml
    reads = []

    def track(path, **kwargs):
        if path.parent == manager.REGISTRY_DIR:
            reads.append(path.name)
        return original(path, **kwargs)

    monkeypatch.setattr(audit, "_load_yaml", track)
    result = audit.audit_overlays(tmp_path)
    assert reads == ["reference_catalog.yaml"]
    assert result.references.per_file[0].name == "Custom"
