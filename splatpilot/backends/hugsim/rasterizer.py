from __future__ import annotations

from typing import Mapping


def render_gaussians(
    camera,
    world,
    actors: Mapping[str, object],
    actor_poses: Mapping[str, object],
    background,
):
    """Inference-only port of the validated HUGSIM+EMD render path."""
    import roma
    import torch
    from gsplat.rendering import rasterization

    foreground = []
    for actor_id, world_from_actor in actor_poses.items():
        actor = actors[actor_id]
        object_rotation = world_from_actor[:3, :3]
        object_translation = world_from_actor[:3, 3]
        emd_rotation, emd_translation = actor.emd_offsets(camera.timestamp)
        world_xyz = (object_rotation @ actor.xyz.T).T + object_translation + emd_translation
        local_rotation = roma.unitquat_to_rotmat(roma.quat_wxyz_to_xyzw(actor.rotation))
        world_rotation = roma.quat_xyzw_to_wxyz(roma.rotmat_to_unitquat(object_rotation @ emd_rotation @ local_rotation))
        foreground.append((world_xyz, actor.opacity, actor.scaling, world_rotation, actor.features, actor.semantics))

    arrays = world.render_arrays()
    if foreground:
        arrays = tuple(torch.cat((base, *(values[index] for values in foreground)), dim=0) for index, base in enumerate(arrays))
    xyz, opacities, scales, rotations, spherical_harmonics, semantics = arrays

    renders, alphas, info = rasterization(
        means=xyz,
        quats=rotations,
        scales=scales,
        opacities=opacities[:, 0],
        colors=spherical_harmonics,
        viewmats=torch.linalg.inv(camera.world_from_camera)[None, ...],
        Ks=camera.intrinsics[None, :3, :3],
        width=camera.width,
        height=camera.height,
        smts=semantics[None, ...],
        flows=torch.zeros_like(xyz)[None, ...],
        render_mode="RGB+ED+S",
        sh_degree=world.active_sh_degree,
        near_plane=0.01,
        far_plane=500,
        packed=False,
        backgrounds=background[None, :],
    )
    renders = renders[0]
    rgb = renders[..., :3].permute(2, 0, 1)
    depth = renders[..., 3][None, ...]
    semantic = renders[..., 4 : 4 + semantics.shape[-1]].permute(2, 0, 1)

    if world.affine:
        camera_position = camera.world_from_camera[:3, 3]
        camera_direction = camera.world_from_camera[:3, 2]
        origin = world.pos_enc(camera_position[None, :] / 60)
        direction = world.dir_enc(camera_direction[None, :])
        appearance = world.appearance_model(torch.cat((origin, direction), dim=1)) * 1e-1
        weight = appearance[:, :9].view(3, 3) + torch.eye(3, device=appearance.device)
        bias = appearance[:, -3:]
        rgb = (rgb.view(3, -1).permute(1, 0) @ weight + bias).clip(0, 1).permute(1, 0).view_as(rgb)

    return {"rgb": rgb, "depth": depth, "semantic": semantic, "alphas": alphas, "info": info}
