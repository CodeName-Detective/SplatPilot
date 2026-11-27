import os
import random
import tempfile
from pathlib import Path

import numpy as np
import torch

from splatpilot.backends.hugsim.native.scene.ground_model import GroundModel


CHECKPOINT_VERSION = 1


def _clone_tensor(x):
    if torch.is_tensor(x):
        return x.detach().clone()
    return x


def _aux_state(model):
    required = (
        "xyz_gradient_accum",
        "denom",
        "max_radii2D",
    )

    if not all(hasattr(model, name) for name in required):
        return None

    return {
        "xyz_gradient_accum": _clone_tensor(
            model.xyz_gradient_accum
        ),
        "denom": _clone_tensor(model.denom),
        "max_radii2D": _clone_tensor(
            model.max_radii2D
        ),
    }


def _restore_aux_state(model, state):
    if state is None:
        return

    model.xyz_gradient_accum = (
        state["xyz_gradient_accum"].cuda()
    )
    model.denom = state["denom"].cuda()
    model.max_radii2D = (
        state["max_radii2D"].cuda()
    )


def capture_rng_state():
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all()
        if torch.cuda.is_available()
        else None,
    }


def restore_rng_state(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"])

    if (
        torch.cuda.is_available()
        and state.get("torch_cuda") is not None
    ):
        torch.cuda.set_rng_state_all(state["torch_cuda"])


def capture_training_state(
    *,
    iteration,
    cfg,
    scene,
    unicycles,
    train_cams,
):
    gaussians = scene.gaussians

    state = {
        "version": CHECKPOINT_VERSION,
        "iteration": int(iteration),

        "scene": {
            "model": gaussians.capture(),
            "optimizer": gaussians.optimizer.state_dict(),
            "aux": _aux_state(gaussians),
        },

        "dynamic": {},

        "rng": capture_rng_state(),

        # Scene() performs a one-time random shuffle. Preserve the exact
        # resulting camera order so dataset indexing is identical on resume.
        "train_camera_order": [
            cam.image_name for cam in train_cams
        ],

        "training": {
            "iterations": int(cfg.train.iterations),
            "position_lr_max_steps": int(
                cfg.opt.position_lr_max_steps
            ),
        },

        "unicycles": {},
    }

    if gaussians.ground_model is not None:
        ground = gaussians.ground_model
        state["ground"] = {
            # The model itself is already embedded inside
            # gaussians.capture(); these fields preserve optimization state.
            "optimizer": ground.optimizer.state_dict(),
            "aux": _aux_state(ground),
        }
    else:
        state["ground"] = None

    for iid, model in scene.dynamic_gaussians.items():
        state["dynamic"][str(iid)] = {
            "model": model.capture(),
            "optimizer": model.optimizer.state_dict(),
            "aux": _aux_state(model),
        }

    for track_id, pkg in unicycles.items():
        entry = {
            "model": pkg["model"].capture(),
        }

        optimizer = pkg.get("optimizer")
        if optimizer is not None:
            entry["optimizer"] = optimizer.state_dict()

        state["unicycles"][str(track_id)] = entry

    return state


def atomic_torch_save(state, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    fd, tmp_path = tempfile.mkstemp(
        prefix=path.name + ".tmp.",
        dir=str(path.parent),
    )
    os.close(fd)

    try:
        torch.save(state, tmp_path)
        os.replace(tmp_path, path)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def save_training_checkpoint(
    *,
    path,
    iteration,
    cfg,
    scene,
    unicycles,
    train_cams,
):
    state = capture_training_state(
        iteration=iteration,
        cfg=cfg,
        scene=scene,
        unicycles=unicycles,
        train_cams=train_cams,
    )

    atomic_torch_save(state, path)


def reorder_train_cameras(train_cams, saved_order):
    by_name = {}

    for cam in train_cams:
        if cam.image_name in by_name:
            raise RuntimeError(
                f"Duplicate camera image_name: {cam.image_name}"
            )
        by_name[cam.image_name] = cam

    if set(by_name) != set(saved_order):
        missing = set(saved_order) - set(by_name)
        extra = set(by_name) - set(saved_order)

        raise RuntimeError(
            "Camera set differs from checkpoint. "
            f"missing={sorted(missing)}, "
            f"extra={sorted(extra)}"
        )

    return [by_name[name] for name in saved_order]


def restore_training_checkpoint(
    *,
    checkpoint,
    cfg,
    scene,
    unicycles,
):
    if checkpoint["version"] != CHECKPOINT_VERSION:
        raise RuntimeError(
            "Unsupported checkpoint version: "
            f"{checkpoint['version']}"
        )

    gaussians = scene.gaussians

    # Restore tensors first. Build optimizers only after the restored
    # Parameters are in place, otherwise Adam would reference stale tensors.
    gaussians.restore(
        checkpoint["scene"]["model"],
        None,
    )

    # GaussianModel.restore() reconstructs GroundModel with its
    # default finetune=False optimizer layout. World training,
    # however, originally creates it with finetune=True.
    #
    # Rebuild it here with the exact world-training parameter groups
    # BEFORE training_setup() and before restoring Adam state.
    scene_model_state = checkpoint["scene"]["model"]
    ground_model_params = scene_model_state[-1]

    if ground_model_params is not None:
        gaussians.ground_model = GroundModel(
            gaussians.max_sh_degree,
            model_args=ground_model_params,
            finetune=True,
        )

    gaussians.training_setup(cfg.opt)

    gaussians.optimizer.load_state_dict(
        checkpoint["scene"]["optimizer"]
    )
    _restore_aux_state(
        gaussians,
        checkpoint["scene"]["aux"],
    )

    if checkpoint["ground"] is not None:
        if gaussians.ground_model is None:
            raise RuntimeError(
                "Checkpoint contains ground state but model does not."
            )

        gaussians.ground_model.optimizer.load_state_dict(
            checkpoint["ground"]["optimizer"]
        )
        gaussians.ground_optimizer = (
            gaussians.ground_model.optimizer
        )

        _restore_aux_state(
            gaussians.ground_model,
            checkpoint["ground"]["aux"],
        )

    checkpoint_dynamic = checkpoint["dynamic"]

    if set(map(str, scene.dynamic_gaussians.keys())) != set(
        checkpoint_dynamic.keys()
    ):
        raise RuntimeError(
            "Dynamic actor set differs from checkpoint."
        )

    for iid, model in scene.dynamic_gaussians.items():
        state = checkpoint_dynamic[str(iid)]

        model.restore(
            state["model"],
            None,
        )
        model.training_setup(cfg.opt)

        model.optimizer.load_state_dict(
            state["optimizer"]
        )
        _restore_aux_state(
            model,
            state["aux"],
        )

    # KITScenes currently has unicycle=False. Keep the state in the
    # checkpoint so this format remains extensible.
    if checkpoint.get("unicycles") and not unicycles:
        raise RuntimeError(
            "Checkpoint contains unicycle state but no "
            "unicycle models were constructed."
        )

    for track_id, pkg in unicycles.items():
        key = str(track_id)
        if key not in checkpoint.get("unicycles", {}):
            raise RuntimeError(
                f"Missing unicycle {track_id} in checkpoint."
            )

        state = checkpoint["unicycles"][key]
        pkg["model"].restore(state["model"])

        if (
            "optimizer" in state
            and pkg.get("optimizer") is not None
        ):
            pkg["optimizer"].load_state_dict(
                state["optimizer"]
            )

    return int(checkpoint["iteration"])
