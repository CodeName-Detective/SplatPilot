import hashlib
import unittest

import numpy as np

from splatpilot.assets.manifest import AssetManifest, ManifestError
from splatpilot.datasets import get_dataset_adapter
from splatpilot.core.actors import resolve_actor_poses
from splatpilot.datasets.kitscenes.actors import lateral_pose_offset

VALID_MANIFEST = {
    "format": "autonomous_world_renderer",
    "format_version": 1,
    "backend": {"name": "hugsim_emd", "version": 1},
    "dataset": {"name": "kitscenes", "scene_id": "scene"},
    "training": {"ground_iteration": 30000, "world_iteration": 30000},
    "ego_layer": {"type": "pca", "path": "ego/pca", "rank": 16, "feather_px": 4.0},
    "dynamic_actors": {"actor_ids": ["0", "1"], "pose_overrides_supported": True},
}


class FoundationTests(unittest.TestCase):
    def test_kitscenes_registry_and_masks(self):
        masks = get_dataset_adapter("KITScenes").canonical_ego_masks()
        self.assertEqual(len(masks), 6)
        self.assertTrue(all(path.is_file() for path in masks.values()))
        digest = hashlib.sha256(masks["back_camera"].read_bytes()).hexdigest()
        self.assertEqual(digest, "635f0c8c9eb355123bd4248a129628a286cf7164319479b80383f885f3acab7f")

    def test_manifest_round_trip(self):
        manifest = AssetManifest.from_dict(VALID_MANIFEST)
        self.assertEqual(manifest.dynamic_actors.count, 2)
        self.assertEqual(AssetManifest.from_dict(manifest.to_dict()), manifest)

    def test_manifest_rejects_unknown_version(self):
        with self.assertRaises(ManifestError):
            AssetManifest.from_dict(dict(VALID_MANIFEST, format_version=99))

    def test_manifest_rejects_absolute_ego_path(self):
        invalid = {**VALID_MANIFEST, "ego_layer": {**VALID_MANIFEST["ego_layer"], "path": "/tmp/pca"}}
        with self.assertRaises(ManifestError):
            AssetManifest.from_dict(invalid)

    def test_actor_override_replaces_recorded_pose(self):
        recorded = {"1": "recorded-one", "2": "recorded-two"}
        result = resolve_actor_poses(recorded, {"2": "controlled-two"}, {"1", "2"})
        self.assertEqual(result, {"1": "recorded-one", "2": "controlled-two"})

    def test_actor_override_rejects_unknown_actor(self):
        with self.assertRaises(ValueError):
            resolve_actor_poses({}, {"99": "pose"}, {"1", "2"})

    def test_scene1_actor_control_convention(self):
        recorded = np.eye(4, dtype=np.float32)
        controlled = lateral_pose_offset(recorded, 2.0)
        np.testing.assert_array_equal(recorded[:3, 3], np.zeros(3))
        np.testing.assert_array_equal(controlled[:3, 3], np.array([2.0, 0.0, 0.0]))
        merged = resolve_actor_poses({"2": recorded}, {"2": controlled}, {"2"})
        self.assertEqual(set(merged), {"2"})


if __name__ == "__main__":
    unittest.main()
