import os
import numpy as np
import torch
from splatpilot.backends.hugsim.native.utils.loss_utils import l1_loss, ssim, ssim_loss

import cv2


from splatpilot.backends.hugsim.native.utils.ego_training_mask import load_ego_train_mask

from splatpilot.backends.hugsim.native.gaussian_renderer import render
from splatpilot.backends.hugsim.native.scene import Scene, GaussianModel
import uuid
from torchmetrics.image import PeakSignalNoiseRatio
from torchmetrics.image import StructuralSimilarityIndexMeasure
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity
from argparse import ArgumentParser
from torch.nn import CrossEntropyLoss
import json
import pickle
import torchvision
from splatpilot.backends.hugsim.native.utils.dataset import HUGSIM_dataset, hugsim_collate, tocuda
from omegaconf import OmegaConf
from torch.utils.data import DataLoader
from functools import partial
from tqdm import tqdm as std_tqdm
from splatpilot.backends.hugsim.native.utils.dynamic_utils import create_unicycle_model
from splatpilot.backends.hugsim.native.utils.general_utils import seedEverything
from splatpilot.backends.hugsim.native.utils.training_checkpoint import (
    reorder_train_cameras,
    restore_rng_state,
    restore_training_checkpoint,
    save_training_checkpoint,
)
from splatpilot.backends.hugsim.training.gradient_routing import (
    masked_rgb_loss,
    masked_rgb_terms,
    masked_semantic_loss,
    render_composite_detached,
    render_static_only,
)
tqdm = partial(std_tqdm, dynamic_ncols=True)

results = {'train': {}, 'test': {}}

# metrics
m_psnr = PeakSignalNoiseRatio(data_range=1.0).to('cuda')
m_ssim = StructuralSimilarityIndexMeasure(data_range=1.0).to('cuda')
m_lpips = LearnedPerceptualImagePatchSimilarity().to('cuda')

def routing_enabled(cfg) -> bool:
    routing = cfg.get("gradient_routing", None)
    return bool(routing is not None and routing.get("enabled", False))


def check_actor_representation(cfg) -> None:
    """The prepared scene must carry the actor representation the training config selects."""
    expected = str(cfg.get("actor_representation", "historical"))
    meta_path = os.path.join(cfg.source_path, "meta_data.json")
    with open(meta_path) as handle:
        meta = json.load(handle)
    actual = str(meta.get("actor_representation", "historical"))
    if actual != expected:
        raise RuntimeError(
            f"training config selects actor_representation={expected!r} but {meta_path} was prepared with "
            f"{actual!r}; rebuild the preparation or change the configuration explicitly"
        )


def compute_losses(cfg, viewpoint_cam, gaussians, dynamic_gaussians, unicycles, background, gt_image, gt_semantic,
                   ego_train_mask, semantic_ce=None):
    """RGB (L1 + D-SSIM) and semantic CE for one view.

    Legacy path (``gradient_routing.enabled`` false): one joint render, losses on every non-ego pixel (validated HUGSIM).
    Routed path: static-only render supervised on ``~M_static_exclude & ~ego`` (only static parameters learn) and a
    composite render with the static background detached supervised on ``M_actor_supervise & ~ego`` (only actor
    parameters learn).  Pixels with exclude=1 and supervise=0 (removal-only transient vehicles) train neither branch.
    Returns ``(loss, parts, static_pkg, composite_pkg)``.
    """
    rescale = ego_train_mask is not None and bool(cfg.ego_training_mask.get("rescale_loss", True))
    ego = ego_train_mask if ego_train_mask is not None else torch.zeros(gt_image.shape[-2:], dtype=torch.bool, device=gt_image.device)
    parts = {}
    if not routing_enabled(cfg):
        render_pkg = render(viewpoint_cam, None, gaussians, dynamic_gaussians, unicycles, background)
        image = render_pkg["render"]
        loss = 0
        if cfg.semantic and gt_semantic is not None:
            semantic_map = render_pkg["feats"]
            semantic_for_loss = semantic_map
            if ego_train_mask is not None:
                semantic_for_loss = semantic_map.clone()
                semantic_for_loss[:, ego_train_mask] = semantic_map[:, ego_train_mask].detach()
            semantic_loss = semantic_ce(semantic_for_loss.permute(1, 2, 0).view(-1, 20), gt_semantic.view(-1)) * 0.01
            if rescale:
                semantic_loss = semantic_loss / (~ego_train_mask).float().mean().clamp_min(1e-6)
            parts["semantic"] = semantic_loss
            loss = loss + semantic_loss
        image_for_loss = image
        if ego_train_mask is not None:
            image_for_loss = image.clone()
            image_for_loss[:, ego_train_mask] = gt_image[:, ego_train_mask].detach()
        rgb_loss = (1.0 - cfg.opt.lambda_dssim) * l1_loss(image_for_loss, gt_image) + cfg.opt.lambda_dssim * ssim_loss(image_for_loss, gt_image)
        if rescale:
            rgb_loss = rgb_loss / (~ego_train_mask).float().mean().clamp_min(1e-6)
        parts["rgb"] = rgb_loss
        return loss + rgb_loss, parts, render_pkg, render_pkg
    if viewpoint_cam.static_exclude is None or viewpoint_cam.actor_supervise is None:
        raise RuntimeError(
            f"gradient routing is enabled but {viewpoint_cam.image_name} has no masks/<camera>/<frame>.npz "
            "(M_static_exclude / M_actor_supervise); rebuild the preparation with the physical actor layer"
        )
    # masks live on model.data_device (cpu in production); the losses run on the render device
    static_exclude = viewpoint_cam.static_exclude.to(gt_image.device)
    actor_supervise = viewpoint_cam.actor_supervise.to(gt_image.device)
    static_valid = ~static_exclude & ~ego
    actor_valid = actor_supervise & ~ego
    n_pixels = float(ego.numel())
    parts["pixels"] = {
        "static_valid": int(static_valid.sum()), "actor_supervised": int(actor_valid.sum()),
        "removal_only": int((static_exclude & ~actor_supervise & ~ego).sum()), "total": int(n_pixels),
    }
    static_pkg = render_static_only(viewpoint_cam, gaussians, background)
    lam = cfg.opt.lambda_dssim
    parts["static_l1"], parts["static_dssim"] = masked_rgb_terms(static_pkg["render"], gt_image, static_valid, rescale=rescale)
    parts["static_rgb"] = (1.0 - lam) * parts["static_l1"] + lam * parts["static_dssim"]
    loss = parts["static_rgb"]
    if cfg.semantic and gt_semantic is not None:
        parts["static_semantic"] = masked_semantic_loss(static_pkg["feats"], gt_semantic, static_valid, 0.01, rescale=rescale)
        loss = loss + parts["static_semantic"]
    composite_pkg = None
    if len(viewpoint_cam.dynamics) > 0 and len(dynamic_gaussians) > 0:
        composite_pkg = render_composite_detached(viewpoint_cam, gaussians, dynamic_gaussians, unicycles, background)
        parts["actor_l1"], parts["actor_dssim"] = masked_rgb_terms(composite_pkg["render"], gt_image, actor_valid, rescale=rescale)
        parts["actor_rgb"] = (1.0 - lam) * parts["actor_l1"] + lam * parts["actor_dssim"]
        loss = loss + parts["actor_rgb"]
        if cfg.semantic and gt_semantic is not None:
            parts["actor_semantic"] = masked_semantic_loss(composite_pkg["feats"], gt_semantic, actor_valid, 0.01, rescale=rescale)
            loss = loss + parts["actor_semantic"]
    return loss, parts, static_pkg, composite_pkg


PARAM_NAMES = ("_xyz", "_features_dc", "_features_rest", "_scaling", "_rotation", "_opacity", "_feats3D")


def _grad_norm(models) -> float:
    total = 0.0
    for model in models:
        for name in PARAM_NAMES:
            tensor = getattr(model, name, None)
            if torch.is_tensor(tensor) and tensor.grad is not None:
                total += float(tensor.grad.detach().double().pow(2).sum())
    return total ** 0.5


def _zero_grads(models) -> None:
    for model in models:
        for name in PARAM_NAMES:
            tensor = getattr(model, name, None)
            if torch.is_tensor(tensor) and tensor.grad is not None:
                tensor.grad = None


def _as_float(value):
    return float(value.detach()) if torch.is_tensor(value) else float(value)


def smoke_diagnostics_enabled(cfg) -> bool:
    block = cfg.get("smoke_diagnostics", None)
    return bool(block is not None and block.get("enabled", False))


def branch_gradient_check(loss_parts, gaussians, dynamic_gaussians):
    """Back-propagate the static-branch and the actor-branch losses separately (graph retained) and report norms.

    Diagnostics only: gradients are cleared afterwards and the caller performs the normal joint backward."""
    static_models = [gaussians]
    actor_models = list(dynamic_gaussians.values())
    result = {}
    static_loss = sum(loss_parts[k] for k in ("static_rgb", "static_semantic") if k in loss_parts)
    actor_loss = sum(loss_parts[k] for k in ("actor_rgb", "actor_semantic") if k in loss_parts)
    if torch.is_tensor(static_loss) and static_loss.requires_grad:
        static_loss.backward(retain_graph=True)
        result["static_branch"] = {"static_grad_norm": _grad_norm(static_models), "actor_grad_norm": _grad_norm(actor_models)}
        _zero_grads(static_models + actor_models)
    if torch.is_tensor(actor_loss) and actor_loss.requires_grad:
        actor_loss.backward(retain_graph=True)
        result["actor_branch"] = {"static_grad_norm": _grad_norm(static_models), "actor_grad_norm": _grad_norm(actor_models)}
        _zero_grads(static_models + actor_models)
    return result


def training(cfg, resume_checkpoint_path="", seed=0):

    resume_checkpoint = None

    if not resume_checkpoint_path:
        print(f"Seeding fresh training run with seed={seed}")
        seedEverything(seed)

    if resume_checkpoint_path:
        print(
            "Loading full training checkpoint:",
            resume_checkpoint_path,
        )

        resume_checkpoint = torch.load(
            resume_checkpoint_path,
            weights_only=False,
        )

        saved_iter = int(
            resume_checkpoint["iteration"]
        )

        if int(cfg.train.iterations) <= saved_iter:
            raise ValueError(
                "Target iterations must be greater than "
                f"checkpoint iteration {saved_iter}."
            )

        # Preserve the scheduler horizon of the original run.
        # get_expon_lr_func clamps after max_steps, so a
        # 30K -> 50K extension remains at the final 30K LR.
        saved_lr_steps = int(
            resume_checkpoint["training"][
                "position_lr_max_steps"
            ]
        )

        if (
            int(cfg.opt.position_lr_max_steps)
            != saved_lr_steps
        ):
            print(
                "Preserving checkpoint LR horizon:",
                saved_lr_steps,
            )

        cfg.opt.position_lr_max_steps = (
            saved_lr_steps
        )

    if cfg.semantic:
        semantic_ce = CrossEntropyLoss()

    with open(os.path.join(cfg.source_path, 'ground_param.pkl'), 'rb') as f:
        cam_poses, _, _ = pickle.load(f)
        cam_positions = torch.tensor(cam_poses[:, :3, 3]).float().cuda()

    first_iter = 0
    prepare_output(cfg)
    (ground_model_params, _) = torch.load(os.path.join(cfg.model_path, "ckpts", f"ground_chkpnt30000.pth"))
    check_actor_representation(cfg)
    gaussians = GaussianModel(cfg.model.sh_degree, feat_mutable=True, affine=cfg.affine, ground_args=ground_model_params)
    scene = Scene(cfg, gaussians, data_type=cfg.data_type)

    if resume_checkpoint is None:
        scene.gaussians.training_setup(cfg.opt)

        for iid, dynamic_gaussian in scene.dynamic_gaussians.items():
            dynamic_gaussian.training_setup(cfg.opt)

    if cfg.unicycle:
        unicycles = create_unicycle_model(scene.getTrainCameras(), cfg.model_path, cfg.uc_fit_iter, cfg.uc_opt_pos, cfg.data_type)
    else:
        unicycles = {}

    if resume_checkpoint is not None:
        first_iter = restore_training_checkpoint(
            checkpoint=resume_checkpoint,
            cfg=cfg,
            scene=scene,
            unicycles=unicycles,
        )

        print(
            "Full training state restored through "
            f"iteration {first_iter}. "
            f"Next iteration: {first_iter + 1}"
        )

    bg_color = [1, 1, 1] if cfg.model.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

    iter_start = torch.cuda.Event(enable_timing = True)
    iter_end = torch.cuda.Event(enable_timing = True)

    progress_bar = tqdm(range(first_iter, cfg.train.iterations), desc="Training progress")
    first_iter += 1

    os.makedirs(os.path.join(scene.model_path, "save_train"), exist_ok=True)

    train_cams = scene.getTrainCameras().copy()

    if resume_checkpoint is not None:
        train_cams = reorder_train_cameras(
            train_cams,
            resume_checkpoint[
                "train_camera_order"
            ],
        )

    train_dataset = HUGSIM_dataset(train_cams, cfg.data_type)
    train_dataloader = DataLoader(train_dataset, batch_size=1, shuffle=True, pin_memory=True, collate_fn=hugsim_collate)

    # Restore RNG only after scene and loader construction.
    # The next sampled camera then continues from the
    # checkpoint's exact RNG state.
    if resume_checkpoint is not None:
        restore_rng_state(
            resume_checkpoint["rng"]
        )


    for iteration in range(first_iter, cfg.train.iterations + 1):

        iter_start.record()

        scene.gaussians.update_learning_rate(iteration)
        for iid, dynamic_gaussian in scene.dynamic_gaussians.items():
            dynamic_gaussian.update_learning_rate(iteration)

        # Every 1000 its we increase the levels of SH up to a maximum degree
        if iteration % 1000 == 0:
            gaussians.oneupSHdegree()
            for iid, dynamic_gaussian in scene.dynamic_gaussians.items():
                dynamic_gaussian.oneupSHdegree()

        view_iid, prev_iid, gt_image, gt_semantic, gt_flow, gt_depth, mask = next(iter(train_dataloader))
        gt_image, gt_flow, gt_depth, mask = gt_image.cuda(), tocuda(gt_flow), tocuda(gt_depth), tocuda(mask)
        viewpoint_cam = train_cams[view_iid]

        ego_train_mask = load_ego_train_mask(
            cfg,
            viewpoint_cam.image_name,
            gt_image.shape[-2:],
            gt_image.device,
        )

        if ego_train_mask is not None:
            ego_valid_fraction = (
                (~ego_train_mask)
                .float()
                .mean()
                .clamp_min(1e-6)
            )
        else:
            ego_valid_fraction = None

        # Render + RGB/semantic losses (legacy joint render, or two-render gradient routing)
        loss, loss_parts, static_pkg, composite_pkg = compute_losses(
            cfg, viewpoint_cam, gaussians, scene.dynamic_gaussians, unicycles, background,
            gt_image, None if gt_semantic is None else gt_semantic.cuda(), ego_train_mask,
            semantic_ce if cfg.semantic else None,
        )
        # densification statistics come from the render that contains the static Gaussians alone (routing) or the
        # joint render (legacy); actor radii come from the composite render when there is one
        image, viewspace_point_tensor, info = static_pkg["render"], static_pkg["viewspace_points"], static_pkg["info"]
        radii = info["radii"][0]
        visibility_filter = radii > 0
        viewspace_point_tensor.retain_grad()
        if composite_pkg is not None and composite_pkg is not static_pkg:
            composite_pkg["viewspace_points"].retain_grad()
        rgb_loss = loss_parts.get("rgb", loss_parts.get("static_rgb", 0) + loss_parts.get("actor_rgb", 0))
        semantic_loss = loss_parts.get("semantic", loss_parts.get("static_semantic", 0) + loss_parts.get("actor_semantic", 0))

        if iteration % int(cfg.train.get("preview_interval", 500)) == 0:
            preview = composite_pkg["render"] if composite_pkg is not None else image
            torchvision.utils.save_image(preview, os.path.join(scene.model_path, "save_train", f"{iteration}_{viewpoint_cam.image_name}.png"))

        # EMD rigid-object motion refinement is applied in the renderer.
        # The released OmniRe rigid-node implementation initializes the
        # Gaussian embeddings and their track-head weights at zero, leaving
        # this embedding branch inactive for track refinement.
        emd_reg_loss = None

        distort_3d_loss = 0
        N_sample=10
        grid_length = 0.2
        if iteration > 2000:
            ground_mask = torch.argmax(gaussians.get_3D_features, dim=1) <= 1
            w2c = torch.linalg.inv(viewpoint_cam.c2w)
            points = gaussians.get_xyz[ground_mask]
            c_points = (w2c[:3, :3] @ points.T).T + w2c[:3, 3]
            points_gd = gaussians.ground_model.get_xyz
            c_points_gd = (w2c[:3, :3] @ points_gd.T).T + w2c[:3, 3]
            biases = -2 + 4 * torch.rand(N_sample, device='cuda')
            for bias in biases:
                mask = (bias < c_points[:, 2]) & (c_points[:, 2] < (bias + grid_length))
                if torch.sum(mask) == 0:
                    continue
                ys = c_points[mask, 1]
                mask_gd = (bias < c_points_gd[:, 2]) & (c_points_gd[:, 2] < (bias + grid_length))
                ys_gd = c_points_gd[mask_gd, 1]
                distort_3d_loss += torch.mean((ys - torch.mean(ys_gd))**2)
            distort_3d_loss /= N_sample
            loss += distort_3d_loss

        reg_loss = 0
        if cfg.uc_opt_pos and (len(unicycles) > 0) and (1000 < iteration) and (iteration < 15000):
            for track_id, unicycle_pkg in unicycles.items():
                model = unicycle_pkg['model']
                reg_loss += 1e-3 * model.reg_loss() + 1e-4 * model.pos_loss()
            reg_loss = reg_loss / len(unicycles)
            loss += reg_loss

        diagnostics = smoke_diagnostics_enabled(cfg)
        branch_check = None
        if diagnostics:
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite loss at iteration {iteration}: {loss_parts}")
            check_iterations = set(int(v) for v in cfg.smoke_diagnostics.get("grad_check_iterations", []))
            if iteration in check_iterations and routing_enabled(cfg):
                branch_check = branch_gradient_check(loss_parts, gaussians, scene.dynamic_gaussians)
        loss.backward()

        iter_end.record()
        if diagnostics:
            torch.cuda.synchronize()
            record = {
                "iteration": int(iteration), "view": viewpoint_cam.image_name, "ms": float(iter_start.elapsed_time(iter_end)),
                "loss": _as_float(loss), "parts": {k: _as_float(v) for k, v in loss_parts.items() if k != "pixels"},
                "pixels": loss_parts.get("pixels"), "static_grad_norm": _grad_norm([gaussians]),
                "actor_grad_norm": _grad_norm(list(scene.dynamic_gaussians.values())), "branch_check": branch_check,
                "peak_mem_GiB": torch.cuda.max_memory_allocated() / 2**30, "static_gaussians": int(gaussians.get_xyz.shape[0]),
            }
            if not all(np.isfinite(v) for v in record["parts"].values()):
                raise RuntimeError(f"non-finite loss term at iteration {iteration}: {record['parts']}")
            with open(os.path.join(scene.model_path, str(cfg.smoke_diagnostics.get("log", "diagnostics.jsonl"))), "a") as handle:
                handle.write(json.dumps(record) + "\n")

        with torch.no_grad():
            # Progress bar
            if iteration % 10 == 0:
                postfix = {"RGB": f"{rgb_loss:.{4}f}"}
                if cfg.semantic:
                    postfix["Semantic"] = f"{semantic_loss:.{4}f}"
                if reg_loss != 0:
                    postfix["UniReg"] = f"{reg_loss:.{4}f}"
                if distort_3d_loss != 0:
                    postfix['dist3d'] = f"{distort_3d_loss:.{4}f}"
                progress_bar.set_postfix(postfix)
                progress_bar.update(10)
            if iteration == cfg.train.iterations:
                progress_bar.close()

            # Finish GPU work before updating parameters.
            torch.cuda.synchronize()

            # Optimizer step
            gaussians.optimizer.step()
            gaussians.optimizer.zero_grad(set_to_none = True)
            if gaussians.ground_optimizer is not None:
                gaussians.ground_optimizer.step()
                gaussians.ground_optimizer.zero_grad(set_to_none = True)

            for iid, dynamic_gaussian in scene.dynamic_gaussians.items():
                dynamic_gaussian.optimizer.step()
                dynamic_gaussian.optimizer.zero_grad(set_to_none = True)

            if cfg.unicycle and cfg.uc_opt_pos and iteration > 1000:
                for track_id, unicycle_pkg in unicycles.items():
                    unicycle_optimizer = unicycle_pkg['optimizer']
                    unicycle_optimizer.step()
                    unicycle_optimizer.zero_grad(set_to_none = True)
                    # if iteration % 5000 == 0:
                    #     for g in unicycle_optimizer.param_groups:
                    #         g['lr'] /= 2

            # Densification
            if iteration < cfg.opt.densify_until_iter:

                # gsplat
                grad = viewspace_point_tensor.grad[0].clone()
                grad[..., 0] *= info['width'] / 2.0
                grad[..., 1] *= info['height'] / 2.0
                # Keep track of max radii in image-space for pruning
                current_index = gaussians.get_xyz.shape[0]
                gaussians.max_radii2D[visibility_filter[:current_index]] = torch.max(gaussians.max_radii2D[visibility_filter[:current_index]], radii[:current_index][visibility_filter[:current_index]])
                gaussians.add_densification_stats_grad(grad[:current_index], visibility_filter[:current_index])
                last_index = current_index

                if composite_pkg is not None and composite_pkg is not static_pkg and composite_pkg["viewspace_points"].grad is not None:
                    comp_grad = composite_pkg["viewspace_points"].grad[0].clone()
                    comp_grad[..., 0] *= composite_pkg["info"]['width'] / 2.0
                    comp_grad[..., 1] *= composite_pkg["info"]['height'] / 2.0
                    comp_radii = composite_pkg["info"]["radii"][0]
                    comp_visible = comp_radii > 0
                else:  # legacy joint render: the same tensors hold static and actor Gaussians
                    comp_grad, comp_radii, comp_visible = grad, radii, visibility_filter
                for iid in viewpoint_cam.dynamics.keys():
                    dynamic_gaussian = scene.dynamic_gaussians[iid]
                    current_index = last_index + dynamic_gaussian.get_xyz.shape[0]
                    if current_index <= comp_radii.shape[0]:
                        visible_mask = comp_visible[last_index:current_index]
                        dynamic_gaussian.max_radii2D[visible_mask] = torch.max(dynamic_gaussian.max_radii2D[visible_mask], comp_radii[last_index:current_index][visible_mask])
                        dynamic_gaussian.add_densification_stats_grad(comp_grad[last_index:current_index], visible_mask)
                    last_index = current_index

                if iteration > cfg.opt.densify_from_iter and iteration % cfg.opt.densification_interval == 0:
                    size_threshold = 20 if iteration > cfg.opt.opacity_reset_interval else None
                    gaussians.densify_and_prune(cfg.opt.densify_grad_threshold, 0.005, scene.cameras_extent, size_threshold, cam_pos=cam_positions)
                    # for iid, dynamic_gaussian in scene.dynamic_gaussians.items():
                    #     dynamic_gaussian.densify_and_prune(cfg.opt.densify_grad_threshold, 0.005, scene.cameras_extent, size_threshold)


                if iteration % cfg.opt.opacity_reset_interval == 0 or (cfg.model.white_background and iteration == cfg.opt.densify_from_iter):
                    gaussians.reset_opacity()
                    # for iid, dynamic_gaussian in scene.dynamic_gaussians.items():
                    #     dynamic_gaussian.reset_opacity()

            # ------------------------------------------------------
            # FULL POST-UPDATE CHECKPOINT
            #
            # checkpoint_N means iteration N is completely
            # finished and resume starts at N+1.
            # ------------------------------------------------------

            should_checkpoint = (
                iteration
                in cfg.train.checkpoint_iterations
                or iteration == cfg.train.iterations
            )

            if should_checkpoint:
                print(
                    f"\n[ITER {iteration}] "
                    "Validating post-update state"
                )

                validation(
                    iteration,
                    scene,
                    render,
                    [
                        scene.dynamic_gaussians,
                        unicycles,
                        background,
                    ],
                )

                print(
                    f"\n[ITER {iteration}] "
                    "Saving visualization Gaussians"
                )

                scene.save(iteration)

                checkpoint_path = os.path.join(
                    scene.model_path,
                    "ckpts",
                    f"checkpoint_{iteration}.pth",
                )

                print(
                    f"\n[ITER {iteration}] "
                    "Saving full training state -> "
                    f"{checkpoint_path}"
                )

                save_training_checkpoint(
                    path=checkpoint_path,
                    iteration=iteration,
                    cfg=cfg,
                    scene=scene,
                    unicycles=unicycles,
                    train_cams=train_cams,
                )


def prepare_output(args):
    if not args.model_path:
        if os.getenv('OAR_JOB_ID'):
            unique_str=os.getenv('OAR_JOB_ID')
        else:
            unique_str = str(uuid.uuid4())
        args.model_path = os.path.join("./output/", unique_str[0:10])

    # Set up output folder
    print("Output folder: {}".format(args.model_path))
    os.makedirs(args.model_path, exist_ok=True)
    os.makedirs(os.path.join(args.model_path, "unicycle"), exist_ok=True)
    OmegaConf.save(args, os.path.join(args.model_path, "cfg.yaml"))

def validation(iteration, scene, renderFunc, renderArgs):
    os.makedirs(os.path.join(scene.model_path, "save_test"), exist_ok=True)

    # Report test and samples of training set
    torch.cuda.empty_cache()
    validation_configs = ({'name': 'test', 'cameras': scene.getTestCameras()},
                            {'name': 'train', 'cameras': scene.getTrainCameras()})

    for config in validation_configs:
        l1_test = 0
        psnr_test = 0
        ssim_test = 0
        lpips_test = 0
        for viewpoint in config['cameras']:
            gt_image = viewpoint.original_image.cuda()
            image = torch.clamp(renderFunc(viewpoint, None, scene.gaussians, *renderArgs)["render"], 0.0, 1.0)
            l1_test += l1_loss(image, gt_image).mean()
            image = image[None, ...]
            gt_image = gt_image[None, ...]
            psnr_test += m_psnr(image, gt_image)
            ssim_test += m_ssim(image, gt_image)
            lpips_test += m_lpips(image, gt_image)

            if config['name'] == 'test':
                torchvision.utils.save_image(image, os.path.join(scene.model_path, "save_test", f"{viewpoint.image_name}.png"))

        psnr_test /= len(config['cameras'])
        ssim_test /= len(config['cameras'])
        lpips_test /= len(config['cameras'])
        l1_test /= len(config['cameras'])
        print(f"\n[ITER {iteration}] Evaluating {config['name']}: L1 {format(l1_test, '.4f')} "
                f"PSNR {format(psnr_test, '.4f')} SSIM {format(ssim_test, '.4f')} Lpips {format(lpips_test, '.4f')}")

        results[config['name']][iteration] = {
            'psnr': psnr_test.item(),
            'ssim': ssim_test.item(),
            'lpips': lpips_test.item(),
            'l1': l1_test.item()
        }

    torch.cuda.empty_cache()

    with open(os.path.join(scene.model_path, 'results.json'), 'w') as wf:
        json.dump(results, wf, indent=4)

def main():
    parser = ArgumentParser(description="Training script parameters")
    parser.add_argument("--base_cfg", type=str, default="./configs/gs_base.yaml")
    parser.add_argument("--data_cfg", type=str, default="./configs/nusc.yaml")
    parser.add_argument("--source_path", type=str, default="")
    parser.add_argument("--model_path", type=str, default="")
    parser.add_argument(
        "--iterations",
        type=int,
        default=0,
        help=(
            "Override cfg.train.iterations. "
            "Example: 50000 for refinement."
        ),
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed used only for fresh training runs.",
    )
    parser.add_argument(
        "--resume_checkpoint",
        type=str,
        default="",
        help=(
            "Full checkpoint_N.pth. "
            "Resume begins at N+1."
        ),
    )
    args = parser.parse_args()
    cfg = OmegaConf.merge(OmegaConf.load(args.base_cfg), OmegaConf.load(args.data_cfg))
    if len(args.source_path) > 0:
        cfg.source_path = args.source_path
    if len(args.model_path) > 0:
        cfg.model_path = args.model_path

    if args.iterations > 0:
        cfg.train.iterations = int(
            args.iterations
        )

    print("Optimizing " + args.model_path)
    training(
        cfg,
        resume_checkpoint_path=(
            args.resume_checkpoint
        ),
        seed=args.seed,
    )
    print("\nTraining complete.")

if __name__ == "__main__":
    main()