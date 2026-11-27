# Inference-only port of the HUGSIM runtime models (https://github.com/hyzhou404/HUGSIM, MIT License, Copyright (c)
# 2024 X-Dimensional Representations Lab of Zhejiang University).  RuntimeActorModel evaluates the EMD rigid-object
# motion refinement (https://github.com/qingpowuwu/emd, Apache License 2.0, see third_party/licenses/EMD_LICENSE.txt).
# Modifications by the SplatPilot contributors: training state removed; models load from portable renderer assets.
from __future__ import annotations

import math
from typing import Any, Mapping


class RuntimeGroundModel:
    def __init__(self, state: tuple[Any, ...], device: str) -> None:
        import torch
        (
            self.active_sh_degree, self._xyz, self._features_dc, self._features_rest,
            self._feats3d, self._scaling, self._rotation, self._opacity,
        ) = state
        for name in ("_xyz", "_features_dc", "_features_rest", "_feats3d", "_scaling", "_rotation", "_opacity"):
            setattr(self, name, getattr(self, name).detach().to(device))
        self._torch = torch

    @property
    def xyz(self): return self._xyz
    @property
    def scaling(self):
        y = self._torch.full_like(self._xyz[:, 0], math.log(0.001))
        return self._torch.exp(self._torch.stack((self._scaling[:, 0], y, self._scaling[:, 1]), dim=1))
    @property
    def rotation(self): return self._torch.nn.functional.normalize(self._rotation)
    @property
    def features(self): return self._torch.cat((self._features_dc, self._features_rest), dim=1)
    @property
    def semantics(self): return self._torch.softmax(self._feats3d, dim=-1)
    @property
    def opacity(self): return self._torch.sigmoid(self._opacity)


class RuntimeWorldModel:
    def __init__(self, state: tuple[Any, ...], *, sh_degree: int, affine: bool, device: str) -> None:
        import torch
        (
            self.active_sh_degree, self._xyz, self._features_dc, self._features_rest,
            self._feats3d, self._scaling, self._rotation, self._opacity,
            self.spatial_lr_scale, appearance_state, ground_state,
        ) = state
        for name in ("_xyz", "_features_dc", "_features_rest", "_feats3d", "_scaling", "_rotation", "_opacity"):
            setattr(self, name, getattr(self, name).detach().to(device))
        self._torch = torch
        self.affine = bool(affine)
        self.ground = RuntimeGroundModel(ground_state, device) if ground_state is not None else None
        self.pos_enc = self.dir_enc = self.appearance_model = None
        if self.affine:
            import tinycudann as tcnn
            self.pos_enc = tcnn.Encoding(3, {"otype": "Frequency", "n_frequencies": 2})
            self.dir_enc = tcnn.Encoding(3, {"otype": "SphericalHarmonics", "degree": 3})
            self.appearance_model = tcnn.Network(
                self.pos_enc.n_output_dims + self.dir_enc.n_output_dims, 12,
                {"otype": "FullyFusedMLP", "activation": "ReLU", "output_activation": "None", "n_neurons": 32, "n_hidden_layers": 2},
            )
            self.appearance_model.load_state_dict(appearance_state, strict=False)

    def render_arrays(self):
        torch = self._torch
        static = (
            self._xyz, torch.sigmoid(self._opacity), torch.exp(self._scaling),
            torch.nn.functional.normalize(self._rotation),
            torch.cat((self._features_dc, self._features_rest), dim=1),
            torch.softmax(self._feats3d, dim=-1),
        )
        if self.ground is None:
            return static
        ground = (self.ground.xyz, self.ground.opacity, self.ground.scaling, self.ground.rotation, self.ground.features, self.ground.semantics)
        return tuple(torch.cat((a, b), dim=0) for a, b in zip(static, ground))


class RuntimeActorModel:
    def __init__(self, state: tuple[Any, ...], emd_cfg: Mapping[str, Any], device: str) -> None:
        import torch
        from torch import nn
        base, emd_state = state[:9], state[9]
        (
            self.active_sh_degree, self._xyz, self._features_dc, self._features_rest,
            self._feats3d, self._scaling, self._rotation, self._opacity, self.spatial_lr_scale,
        ) = base
        for name in ("_xyz", "_features_dc", "_features_rest", "_feats3d", "_scaling", "_rotation", "_opacity"):
            setattr(self, name, getattr(self, name).detach().to(device))
        self._torch = torch
        self.device = device
        self.gaussian_embedding_dim = int(emd_cfg.get("gaussian_embedding_dim", 4))
        self.temporal_embedding_dim = int(emd_cfg.get("temporal_embedding_dim", 32))
        self.min_embeddings = int(emd_cfg.get("min_embeddings", 30))
        self.max_embeddings = int(emd_cfg.get("max_embeddings", 150))
        self.c2f_temporal_iter = int(emd_cfg.get("c2f_temporal_iter", 20_000))
        in_dim = self.gaussian_embedding_dim + self.temporal_embedding_dim
        self.embeddings = emd_state["embeddings"].detach().to(device)
        self.weight = emd_state["weight"].detach().to(device)
        self.track_rot_c, self.track_rot_f = nn.Linear(in_dim, 1).to(device), nn.Linear(in_dim, 1).to(device)
        self.track_trans_c, self.track_trans_f = nn.Linear(in_dim, 3).to(device), nn.Linear(in_dim, 3).to(device)
        self.track_rot_c.load_state_dict(emd_state["track_rot_c"])
        self.track_rot_f.load_state_dict(emd_state["track_rot_f"])
        self.track_trans_c.load_state_dict(emd_state["track_trans_c"])
        self.track_trans_f.load_state_dict(emd_state["track_trans_f"])
        self.step = int(emd_state.get("step", self.c2f_temporal_iter))
        self.time_min = float(emd_state.get("time_min", 0.0))
        self.time_max = float(emd_state.get("time_max", 1.0))

    @property
    def xyz(self): return self._xyz
    @property
    def opacity(self): return self._torch.sigmoid(self._opacity)
    @property
    def scaling(self): return self._torch.exp(self._scaling)
    @property
    def rotation(self): return self._torch.nn.functional.normalize(self._rotation)
    @property
    def features(self): return self._torch.cat((self._features_dc, self._features_rest), dim=1)
    @property
    def semantics(self): return self._torch.softmax(self._feats3d, dim=-1)

    def _temporal_embed(self, t, count):
        torch = self._torch
        functional = torch.nn.functional
        resized = functional.interpolate(
            self.weight[None, None, ...], size=(count, self.temporal_embedding_dim),
            mode="bilinear", align_corners=True,
        )
        feature_axis = torch.arange(self.temporal_embedding_dim, device=self.device, dtype=torch.float32).unsqueeze(-1) / (self.temporal_embedding_dim - 1)
        grid = torch.cat((feature_axis, torch.ones(self.temporal_embedding_dim, 1, device=self.device) * t[0, 0]), dim=-1)[None, None, ...]
        embedding = functional.grid_sample(resized, (grid - 0.5) * 2.0, align_corners=True, mode="bilinear", padding_mode="reflection")
        embedding = embedding.repeat(1, 1, t.shape[0], 1).squeeze()
        return embedding.unsqueeze(0) if embedding.ndim == 1 else embedding

    def _query(self, t, head, coarse=False):
        count = self.min_embeddings if coarse else int(
            self.min_embeddings + (self.max_embeddings - self.min_embeddings) * min(max(self.step, 0), self.c2f_temporal_iter) / self.c2f_temporal_iter
        )
        temporal = self._temporal_embed(t[:, :1], count)
        gaussian = self.embeddings.mean(dim=0, keepdim=True)
        return head(self._torch.cat((temporal, gaussian), dim=-1))

    def emd_offsets(self, timestamp: float):
        torch = self._torch
        denominator = max(self.time_max - self.time_min, 1e-8)
        t = torch.clamp((torch.as_tensor(timestamp, dtype=torch.float32, device=self.device) - self.time_min) / denominator, 0.0, 1.0).reshape(1, 1)
        theta = (self._query(t, self.track_rot_c, True) + self._query(t, self.track_rot_f)).squeeze()
        translation = (self._query(t, self.track_trans_c, True) + self._query(t, self.track_trans_f)).squeeze(0)
        angle, zero, one = 2.0 * theta, torch.zeros_like(theta), torch.ones_like(theta)
        cosine, sine = torch.cos(angle), torch.sin(angle)
        rotation = torch.stack((cosine, zero, sine, zero, one, zero, -sine, zero, cosine)).reshape(3, 3)
        return rotation, translation
