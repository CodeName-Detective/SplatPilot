import json
import os
from pathlib import Path

from splatpilot.web.catalog import ROOTS_ENV, default_asset_roots, discover_assets


def _manifest(scene_id: str, actors=("0", "1"), **overrides) -> dict:
    data = {
        "format": "autonomous_world_renderer", "format_version": 1,
        "backend": {"name": "hugsim_emd", "version": 1},
        "dataset": {"name": "kitscenes", "scene_id": scene_id},
        "training": {"ground_iteration": 30000, "world_iteration": 30000},
        "ego_layer": {"type": "pca", "path": "ego/pca", "rank": 16, "feather_px": 4.0},
        "dynamic_actors": {"actor_ids": list(actors), "pose_overrides_supported": True},
    }
    data.update(overrides)
    return data


def _write(root: Path, relative: str, manifest: dict) -> Path:
    asset_dir = root / relative
    asset_dir.mkdir(parents=True, exist_ok=True)
    (asset_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return asset_dir


def test_discovers_build_layout_and_reports_invalid_manifests(tmp_path: Path) -> None:
    root = tmp_path / "RENDERER_BUILDS"
    good = _write(root, "kitscenes/scene_b_f000_049/renderer_asset", _manifest("scene_b_f000_049"))
    static = _write(root, "kitscenes/scene_a_f000_049/renderer_asset", _manifest("scene_a_f000_049", actors=()))
    _write(root, "kitscenes/broken/renderer_asset", {"format": "something_else"})
    (root / "kitscenes/not_json/renderer_asset").mkdir(parents=True)
    (root / "kitscenes/not_json/renderer_asset/manifest.json").write_text("{", encoding="utf-8")
    too_deep = _write(root, "a/b/c/d/renderer_asset", _manifest("too_deep"))

    entries, problems = discover_assets([root, tmp_path / "missing"])

    assert [entry.scene_id for entry in entries] == ["scene_a_f000_049", "scene_b_f000_049"]
    assert entries[0].actor_count == 0 and entries[1].actor_count == 2
    assert entries[1].path == str(good.resolve()) and entries[0].path == str(static.resolve())
    assert entries[1].label == "scene_b_f000_049 — kitscenes, 2 actors, world 30000"
    assert entries[1].to_dict()["id"] == "scene_b_f000_049"
    assert {problem["path"] for problem in problems} == {
        str((root / "kitscenes/broken/renderer_asset").resolve()),
        str((root / "kitscenes/not_json/renderer_asset").resolve()),
    }
    assert str(too_deep.resolve()) not in {entry.path for entry in entries}


def test_direct_asset_root_symlinks_and_duplicate_scene_ids(tmp_path: Path) -> None:
    first = _write(tmp_path / "one", "renderer_asset", _manifest("scene_x"))
    second = _write(tmp_path / "two", "renderer_asset", _manifest("scene_x"))
    link_root = tmp_path / "links"
    link_root.mkdir()
    os.symlink(first.parent, link_root / "one")

    entries, problems = discover_assets([first, first, link_root, second.parent])

    assert problems == []
    assert [entry.id for entry in entries] == ["scene_x", "scene_x#2"]
    assert {entry.path for entry in entries} == {str(first.resolve()), str(second.resolve())}


def test_default_roots_include_env_and_extra_without_duplicates(tmp_path: Path, monkeypatch) -> None:
    extra = tmp_path / "extra"
    monkeypatch.setenv(ROOTS_ENV, f"{tmp_path / 'env'}{os.pathsep}{extra}")
    roots = default_asset_roots([extra, tmp_path / "extra"])
    assert roots.count(extra.resolve()) == 1
    assert (tmp_path / "env").resolve() in roots
    assert roots[0].name == "RENDERER_BUILDS"
