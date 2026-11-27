from pathlib import Path

from omegaconf import OmegaConf

from splatpilot.backends.hugsim.training.config import build_training_config, normalized_training_config
from splatpilot.configs import DEFAULT_TRAINING_CONFIG, PHYSICAL_ROUTING_TRAINING_CONFIG
from splatpilot.datasets.kitscenes.ego import canonical_ego_training_masks


ROOT = Path(__file__).resolve().parents[2]
FIXTURES = ROOT / "tests" / "fixtures"


def test_generated_config_matches_validated_reference_config(tmp_path: Path) -> None:
    """The packaged defaults reproduce the validated HUGSIM+EMD configuration exactly (paths aside)."""
    masks = canonical_ego_training_masks()
    generated = build_training_config(
        DEFAULT_TRAINING_CONFIG,
        source_path=tmp_path / "prepared_scene",
        model_path=tmp_path / "build",
        training_mask_dir=next(iter(masks.values())).parent,
    )
    reference = OmegaConf.merge(
        OmegaConf.load(FIXTURES / "reference_hugsim_emd_base.yaml"),
        OmegaConf.load(FIXTURES / "reference_hugsim_emd_scene.yaml"),
    )
    generated_core = normalized_training_config(generated)
    # SplatPilot keys on top of the validated configuration: the actor representation and the (disabled) experimental
    # gradient routing; everything else must match exactly
    assert generated_core.pop("actor_representation") == "historical"
    assert generated_core.pop("gradient_routing") == {"enabled": False}
    assert generated_core == normalized_training_config(reference)


def test_experimental_physical_config_differs_only_in_actor_keys() -> None:
    default = OmegaConf.to_container(OmegaConf.load(DEFAULT_TRAINING_CONFIG))
    physical = OmegaConf.to_container(OmegaConf.load(PHYSICAL_ROUTING_TRAINING_CONFIG))
    assert physical.pop("actor_representation") == "physical" and physical.pop("gradient_routing") == {"enabled": True}
    default.pop("actor_representation"), default.pop("gradient_routing")
    assert physical == default


def test_training_masks_are_plugin_owned_and_complete() -> None:
    masks = canonical_ego_training_masks()
    assert len(masks) == 6
    assert all(path.is_file() for path in masks.values())
