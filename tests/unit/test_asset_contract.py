import json
import tempfile
import unittest
from pathlib import Path

from splatpilot.assets import AssetValidationError, RendererAsset
from splatpilot.assets.manifest import AssetManifest
from splatpilot.datasets.kitscenes.ego import CAMERA_NAMES
from splatpilot.runtime.video import recorded_timeline


def _matrix():
    return [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]


class AssetContractTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name) / "renderer_asset"
        self.root.mkdir()
        for filename in ("scene.pth", "cfg.yaml", "ground_param.pkl", "dynamic_0.pth"):
            (self.root / filename).touch()
        pca = self.root / "ego" / "pca"
        pca.mkdir(parents=True)
        (pca / "timestamps.npy").touch()
        for camera in CAMERA_NAMES:
            (pca / f"{camera}_pca_rank16.npz").touch()

        frames = []
        for camera in CAMERA_NAMES:
            frames.append({
                "rgb_path": f"images/{camera}/0000000000.jpg",
                "camtoworld": _matrix(),
                "intrinsics": _matrix(),
                "width": 732,
                "height": 388,
                "timestamp": 0.0,
                "dynamics": {"0": _matrix()},
            })
        (self.root / "meta_data.json").write_text(
            json.dumps({"camera_model": "pinhole", "frames": frames, "verts": {"0": []}}),
            encoding="utf-8",
        )
        AssetManifest.from_dict({
            "format": "autonomous_world_renderer",
            "format_version": 1,
            "backend": {"name": "hugsim_emd", "version": 1},
            "dataset": {"name": "kitscenes", "scene_id": "portable-scene"},
            "training": {"ground_iteration": 30000, "world_iteration": 30000},
            "ego_layer": {"type": "pca", "path": "ego/pca", "rank": 16, "feather_px": 4.0},
            "dynamic_actors": {"actor_ids": ["0"], "pose_overrides_supported": True},
        }).write_atomic(self.root / "manifest.json")

    def tearDown(self):
        self.temporary.cleanup()

    def test_portable_asset_loads_and_groups_complete_timestep(self):
        asset = RendererAsset.load(self.root)
        self.assertEqual(len(asset.frames), 6)
        self.assertIs(asset.frames, asset.frames)
        timeline = recorded_timeline(asset, CAMERA_NAMES)
        self.assertEqual(len(timeline), 1)
        self.assertEqual(set(timeline[0][1]), set(CAMERA_NAMES))

    def test_asset_path_cannot_escape_root(self):
        asset = RendererAsset.load(self.root)
        with self.assertRaises(AssetValidationError):
            asset.path("../outside")

    def test_manifest_actor_set_must_match_metadata(self):
        metadata = json.loads((self.root / "meta_data.json").read_text(encoding="utf-8"))
        metadata["verts"] = {"1": []}
        (self.root / "meta_data.json").write_text(json.dumps(metadata), encoding="utf-8")
        with self.assertRaises(AssetValidationError):
            RendererAsset.load(self.root)

    def test_missing_dynamic_actor_file_fails_loudly(self):
        (self.root / "dynamic_0.pth").unlink()
        with self.assertRaises(FileNotFoundError):
            RendererAsset.load(self.root)

    def test_recorded_actor_pose_interpolates_and_exact_override_source_is_preserved(self):
        metadata = json.loads((self.root / "meta_data.json").read_text(encoding="utf-8"))
        moved = _matrix()
        moved[0][3] = 2.0
        for camera in CAMERA_NAMES:
            metadata["frames"].append({
                "rgb_path": f"images/{camera}/0000000001.jpg",
                "camtoworld": _matrix(), "intrinsics": _matrix(),
                "width": 732, "height": 388, "timestamp": 1.0,
                "dynamics": {"0": moved},
            })
        (self.root / "meta_data.json").write_text(json.dumps(metadata), encoding="utf-8")
        asset = RendererAsset.load(self.root)
        first = next(frame for frame in asset.frames if frame.timestamp == 0.0)
        self.assertIs(asset.recorded_frame(first.camera_name, 0.0), first)
        self.assertIs(asset.recorded_actor_poses(0.0), first.actor_poses)
        self.assertIs(asset.recorded_actor_poses(0.0)["0"], first.actor_poses["0"])
        self.assertAlmostEqual(asset.recorded_actor_poses(0.5)["0"][0][3], 1.0)
        self.assertEqual(asset.recorded_actor_poses(2.0)["0"][0][3], 2.0)
        self.assertEqual(asset._actor_timestamps["0"].tolist(), [0.0, 1.0])
        self.assertEqual(asset._actor_pose_arrays["0"].shape, (2, 4, 4))


if __name__ == "__main__":
    unittest.main()
