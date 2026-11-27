# This file is derived from HUGSIM (https://github.com/hyzhou404/HUGSIM, MIT License, Copyright (c) 2024
# X-Dimensional Representations Lab of Zhejiang University) and implements the rigid-object motion refinement of
# EMD: Explicit Motion Modeling for High-Quality Street Gaussian Splatting (https://github.com/qingpowuwu/emd,
# Apache License 2.0, see third_party/licenses/EMD_LICENSE.txt).
# Modifications by the SplatPilot contributors: the EMD temporal embeddings and motion heads are attached to HUGSIM's
# per-actor ObjModel (one model per tracked vehicle) and integrated with HUGSIM's training schedule and checkpoints.
import numpy as np
import torch
import torch.nn.functional as F
import open3d as o3d

from torch import nn

from splatpilot.backends.hugsim.native.scene.obj_model import ObjModel
from splatpilot.backends.hugsim.native.utils.general_utils import get_expon_lr_func


class ObjModelEMD(ObjModel):
    """
    HUGSIM dynamic ObjModel + EMD rigid-object motion refinement.

    HUGSIM already stores one ObjModel per tracked vehicle, so unlike OmniRe
    we do not need point_ids / multi-instance bookkeeping inside this class.
    """

    def __init__(self, sh_degree, feat_mutable=True, affine=False, emd_cfg=None):
        super().__init__(sh_degree, feat_mutable=feat_mutable, affine=affine)

        cfg = emd_cfg or {}

        self.gaussian_embedding_dim = int(cfg.get("gaussian_embedding_dim", 4))
        self.temporal_embedding_dim = int(cfg.get("temporal_embedding_dim", 32))

        self.min_embeddings = int(cfg.get("min_embeddings", 30))
        self.max_embeddings = int(cfg.get("max_embeddings", 150))
        self.c2f_temporal_iter = int(cfg.get("c2f_temporal_iter", 20000))

        self.embedding_lr = float(cfg.get("embedding_lr", 0.0025))
        self.motion_lr_init = float(cfg.get("motion_lr_init", 1.6e-4))
        self.motion_lr_final = float(cfg.get("motion_lr_final", 1.6e-6))

        self.embedding_reg_weight = float(
            cfg.get("embedding_reg_weight", 1.0)
        )

        self.step = 0
        self.time_min = 0.0
        self.time_max = 1.0

        # Allocated after Gaussian initialization.
        self._emd_embeddings = torch.empty(0, device="cuda")

        # One temporal embedding table per HUGSIM object.
        std = 0.01 / np.sqrt(self.temporal_embedding_dim)
        self._emd_weight = nn.Parameter(
            torch.normal(
                mean=0.0,
                std=std,
                size=(self.max_embeddings, self.temporal_embedding_dim),
                device="cuda",
            )
        )

        in_dim = self.gaussian_embedding_dim + self.temporal_embedding_dim

        self.track_rot_c = nn.Linear(in_dim, 1).cuda()
        self.track_rot_f = nn.Linear(in_dim, 1).cuda()

        self.track_trans_c = nn.Linear(in_dim, 3).cuda()
        self.track_trans_f = nn.Linear(in_dim, 3).cuda()

        # EMD initializes all motion heads to zero so training starts
        # exactly from the original tracked trajectory.
        for layer in [
            self.track_rot_c,
            self.track_rot_f,
            self.track_trans_c,
            self.track_trans_f,
        ]:
            layer.weight.data.zero_()
            layer.bias.data.zero_()

        self._emd_knn_indices = None
        self._emd_knn_weights = None


    def set_time_range(self, t_min, t_max):
        self.time_min = float(t_min)
        self.time_max = float(t_max)


    def create_from_pcd(self, pcd, spatial_lr_scale):
        super().create_from_pcd(pcd, spatial_lr_scale)

        self._emd_embeddings = nn.Parameter(
            torch.zeros(
                self.get_xyz.shape[0],
                self.gaussian_embedding_dim,
                device="cuda",
            )
        )


    # ------------------------------------------------------------------
    # EMD temporal encoding
    # ------------------------------------------------------------------

    def int_lininterp(self, t, init_val, final_val, until):
        return int(
            init_val
            + (final_val - init_val)
            * min(max(t, 0), until)
            / until
        )


    def get_temporal_embed(self, t, current_num_embeddings):
        weight = self._emd_weight

        emb_resized = F.interpolate(
            weight[None, None, ...],
            size=(current_num_embeddings, self.temporal_embedding_dim),
            mode="bilinear",
            align_corners=True,
        )

        n = t.shape[0]
        t_scalar = t[0, 0]

        fdim = self.temporal_embedding_dim

        grid = torch.cat(
            [
                torch.arange(
                    fdim,
                    device=t.device,
                    dtype=torch.float32,
                ).unsqueeze(-1) / (fdim - 1),

                torch.ones(
                    fdim,
                    1,
                    device=t.device,
                ) * t_scalar,
            ],
            dim=-1,
        )[None, None, ...]

        grid = (grid - 0.5) * 2.0

        emb = F.grid_sample(
            emb_resized,
            grid,
            align_corners=True,
            mode="bilinear",
            padding_mode="reflection",
        )

        emb = emb.repeat(1, 1, n, 1).squeeze()

        if emb.ndim == 1:
            emb = emb.unsqueeze(0)

        return emb


    def query_time(self, time_emb, head, coarse=False):
        t = time_emb[:, :1]

        if coarse:
            temporal = self.get_temporal_embed(
                t,
                self.min_embeddings,
            )
        else:
            current_num = self.int_lininterp(
                self.step,
                self.min_embeddings,
                self.max_embeddings,
                self.c2f_temporal_iter,
            )

            temporal = self.get_temporal_embed(
                t,
                current_num,
            )

        # HUGSIM ObjModel represents exactly one actor.
        gaussian_emb = self._emd_embeddings.mean(
            dim=0,
            keepdim=True,
        )

        h = torch.cat(
            [temporal, gaussian_emb],
            dim=-1,
        )

        return head(h)


    def get_emd_offsets(self, timestamp):
        """
        Returns:
            rotation correction matrix: (3,3)
            translation correction:     (3,)
        """

        denom = max(self.time_max - self.time_min, 1e-8)

        t = (
            torch.as_tensor(
                timestamp,
                dtype=torch.float32,
                device="cuda",
            )
            - self.time_min
        ) / denom

        t = torch.clamp(t, 0.0, 1.0).reshape(1, 1)

        rot_c = self.query_time(
            t,
            self.track_rot_c,
            coarse=True,
        )

        rot_f = self.query_time(
            t,
            self.track_rot_f,
            coarse=False,
        )

        trans_c = self.query_time(
            t,
            self.track_trans_c,
            coarse=True,
        )

        trans_f = self.query_time(
            t,
            self.track_trans_f,
            coarse=False,
        )

        trans_offset = (trans_c + trans_f).squeeze(0)

        # Official EMD creates q=[cos(theta), ..., sin(theta)].
        # HUGSIM uses Y as the vertical axis, therefore the equivalent
        # rigid-vehicle yaw correction is about Y rather than Z.
        theta = (rot_c + rot_f).squeeze()

        # quaternion formulation corresponds to rotation angle 2*theta.
        angle = 2.0 * theta

        c = torch.cos(angle)
        s = torch.sin(angle)

        z = torch.zeros_like(c)
        o = torch.ones_like(c)

        R_offset = torch.stack(
            [
                c,  z,  s,
                z,  o,  z,
               -s,  z,  c,
            ]
        ).reshape(3, 3)

        return R_offset, trans_offset


    # ------------------------------------------------------------------
    # EMD embedding regularization
    # ------------------------------------------------------------------

    def _build_embedding_knn(self):
        xyz = np.ascontiguousarray(
            self.get_xyz.detach().cpu().numpy(),
            dtype=np.float64,
        )

        num_points = xyz.shape[0]

        if num_points <= 1:
            self._emd_knn_indices = None
            self._emd_knn_weights = None
            return

        k = min(20, num_points - 1)

        # Match the released EMD implementation:
        # construct a PointCloud first, then KDTreeFlann.
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(xyz)

        tree = o3d.geometry.KDTreeFlann(pcd)

        all_idx = []
        all_dist = []

        for point in pcd.points:
            count, idx, dist = tree.search_knn_vector_3d(
                point,
                k + 1,
            )

            if count < 2:
                continue

            # First neighbor is the query point itself.
            idx = idx[1:]
            dist = dist[1:]

            # Normally count == k+1. Keep dimensions fixed defensively.
            if len(idx) != k:
                continue

            all_idx.append(idx)
            all_dist.append(dist)

        if len(all_idx) != num_points:
            raise RuntimeError(
                f"EMD KNN construction incomplete: "
                f"{len(all_idx)}/{num_points} points"
            )

        sq_dist = np.asarray(all_dist, dtype=np.float32)
        indices = np.asarray(all_idx, dtype=np.int64)

        weights = np.exp(-2000.0 * sq_dist)

        self._emd_knn_indices = torch.tensor(
            indices,
            device="cuda",
            dtype=torch.long,
        )

        self._emd_knn_weights = torch.tensor(
            weights,
            device="cuda",
            dtype=torch.float32,
        )


    def embedding_regularization(self):
        if self._emd_embeddings.numel() == 0:
            return torch.zeros((), device="cuda")

        if self._emd_knn_indices is None:
            self._build_embedding_knn()

        emb = self._emd_embeddings[:, None, :].expand(
            -1,
            self._emd_knn_indices.shape[1],
            -1,
        )

        emb_knn = self._emd_embeddings[
            self._emd_knn_indices
        ]

        diff = ((emb - emb_knn) ** 2).sum(dim=-1)

        return torch.sqrt(
            diff * self._emd_knn_weights + 1e-20
        ).mean()


    # ------------------------------------------------------------------
    # Optimizer
    # ------------------------------------------------------------------

    def training_setup(self, training_args):
        super().training_setup(training_args)

        scene_scale = float(self.spatial_lr_scale)

        motion_lr_init = self.motion_lr_init * scene_scale
        motion_lr_final = self.motion_lr_final * scene_scale

        self.optimizer.add_param_group({
            "params": [self._emd_embeddings],
            "lr": self.embedding_lr,
            "name": "emd_embeddings",
        })

        self.optimizer.add_param_group({
            "params": [self._emd_weight],
            "lr": motion_lr_init,
            "name": "emd_weight",
        })

        for name, layer in [
            ("emd_track_rot_c", self.track_rot_c),
            ("emd_track_rot_f", self.track_rot_f),
            ("emd_track_trans_c", self.track_trans_c),
            ("emd_track_trans_f", self.track_trans_f),
        ]:
            self.optimizer.add_param_group({
                "params": list(layer.parameters()),
                "lr": motion_lr_init,
                "name": name,
            })

        self.emd_motion_scheduler = get_expon_lr_func(
            lr_init=motion_lr_init,
            lr_final=motion_lr_final,
            lr_delay_mult=1.0,
            max_steps=training_args.position_lr_max_steps,
        )


    def update_learning_rate(self, iteration):
        self.step = int(iteration)

        base_lr = super().update_learning_rate(iteration)

        lr = self.emd_motion_scheduler(iteration)

        for group in self.optimizer.param_groups:
            if group["name"] in {
                "emd_weight",
                "emd_track_rot_c",
                "emd_track_rot_f",
                "emd_track_trans_c",
                "emd_track_trans_f",
            }:
                group["lr"] = lr

        return base_lr


    # ------------------------------------------------------------------
    # Checkpointing
    # ------------------------------------------------------------------

    def capture(self):
        base = super().capture()

        state = {
            "enabled": True,
            "embeddings": self._emd_embeddings,
            "weight": self._emd_weight,
            "track_rot_c": self.track_rot_c.state_dict(),
            "track_rot_f": self.track_rot_f.state_dict(),
            "track_trans_c": self.track_trans_c.state_dict(),
            "track_trans_f": self.track_trans_f.state_dict(),
            "step": self.step,
            "time_min": self.time_min,
            "time_max": self.time_max,
        }

        return base + (state,)


    def restore(self, model_args, training_args):
        if len(model_args) < 10:
            raise RuntimeError(
                "EMD ObjModel checkpoint does not contain EMD state"
            )

        base = model_args[:9]
        state = model_args[9]

        super().restore(base, None)

        self._emd_embeddings = nn.Parameter(
            state["embeddings"].detach().clone().cuda()
        )

        self._emd_weight = nn.Parameter(
            state["weight"].detach().clone().cuda()
        )

        self.track_rot_c.load_state_dict(
            state["track_rot_c"]
        )
        self.track_rot_f.load_state_dict(
            state["track_rot_f"]
        )
        self.track_trans_c.load_state_dict(
            state["track_trans_c"]
        )
        self.track_trans_f.load_state_dict(
            state["track_trans_f"]
        )

        self.step = int(state.get("step", self.c2f_temporal_iter))
        self.time_min = float(state.get("time_min", 0.0))
        self.time_max = float(state.get("time_max", 1.0))

        if training_args is not None:
            self.training_setup(training_args)
