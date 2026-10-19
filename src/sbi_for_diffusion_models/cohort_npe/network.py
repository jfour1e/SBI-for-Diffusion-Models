"""Cohort -> p(phi | cohort): trial set -> unit embedding -> group summaries -> flow.

Unit embeddings see log(n_trials) and group summaries see log(n_units), plus the spread
of unit embeddings, so posterior width can depend on how much data there is. Cohorts in a
batch may differ in size: units with group index PAD_GROUP are padding. The auxiliary
head predicts each unit's standardized z and is trained jointly; nothing consumes its output.
With `unit_head`, a second flow gives p(z_i | cohort) per unit from the unit embedding and
the cohort context; it is an output, trained in the same loss.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import zuko

from .design import PAD_GROUP


def _mlp(d_in: int, d_hidden: int, d_out: int, n_layers: int) -> nn.Sequential:
    layers: list[nn.Module] = []
    d = d_in
    for _ in range(n_layers):
        layers += [nn.Linear(d, d_hidden), nn.GELU()]
        d = d_hidden
    layers.append(nn.Linear(d, d_out))
    return nn.Sequential(*layers)


class CohortEmbedding(nn.Module):
    def __init__(
        self,
        *,
        trial_dim: int,
        n_groups: int,
        d_unit: int,
        t_ref: int,
        n_ref: int,
        trial_hidden: int = 128,
        trial_out: int = 64,
        unit_hidden: int = 128,
        unit_out: int = 64,
        out_dim: int = 128,
    ):
        super().__init__()
        self.n_groups = n_groups
        self.d_unit = d_unit
        self.unit_out = unit_out
        self.out_dim = out_dim
        self.log_t_ref = math.log(t_ref)
        self.log_n_ref = math.log(n_ref)
        self.trial_net = _mlp(trial_dim, trial_hidden, trial_out, 3)
        self.unit_net = _mlp(trial_out + 1, unit_hidden, unit_out, 2)
        self.aux_head = nn.Linear(unit_out, 2 * d_unit)
        self.cohort_net = _mlp(n_groups * (2 * unit_out + 1), 256, out_dim, 2)

    def forward(self, x, n_trials, group_idx):
        """x (B, N, T, F); n_trials (B, N) long; group_idx (B, N) long, PAD_GROUP on padding.

        Returns (embedding (B, out_dim), aux_mean (B, N, D), aux_log_sd (B, N, D),
        unit_mask (B, N), unit_embedding (B, N, unit_out)).
        """
        B, N, T, _ = x.shape
        group_idx = group_idx.long()
        unit_mask = group_idx != PAD_GROUP
        nt = n_trials.to(x.dtype).clamp(min=1.0)
        tmask = (torch.arange(T, device=x.device)[None, None, :] < n_trials[..., None]).to(x.dtype)
        e = self.trial_net(x)
        e = (e * tmask[..., None]).sum(2) / nt[..., None]
        log_n = (torch.log(nt) - self.log_t_ref)[..., None]
        u = self.unit_net(torch.cat([e, log_n], -1))
        aux_mean, aux_log_sd = self.aux_head(u).chunk(2, -1)

        parts = []
        for g in range(self.n_groups):
            m = (group_idx == g).to(x.dtype)[..., None]            # (B, N, 1)
            n_g = m.sum(1).clamp(min=1.0)                          # (B, 1)
            mean = (u * m).sum(1) / n_g
            var = (((u - mean[:, None]) ** 2) * m).sum(1) / n_g
            parts += [mean, (var + 1e-12).sqrt(), torch.log(n_g) - self.log_n_ref]
        return self.cohort_net(torch.cat(parts, -1)), aux_mean, aux_log_sd, unit_mask, u


class CohortNPE(nn.Module):
    """Conditional flow over standardized phi, plus the embedding, auxiliary loss and optional unit flow."""

    def __init__(self, embedding: CohortEmbedding, *, d_phi: int, phi_loc, phi_scale,
                 context_dim: int = 128, transforms: int = 5, flow_hidden: int = 256,
                 unit_head: bool = False, z_loc=None, z_scale=None,
                 unit_transforms: int = 3, unit_flow_hidden: int = 128):
        super().__init__()
        self.embedding = embedding
        self.register_buffer("phi_loc", torch.as_tensor(phi_loc, dtype=torch.float32))
        self.register_buffer("phi_scale", torch.as_tensor(phi_scale, dtype=torch.float32))
        self.flow = zuko.flows.NSF(d_phi, context_dim, transforms=transforms,
                                   hidden_features=(flow_hidden, flow_hidden))
        self.unit_head = bool(unit_head)
        if self.unit_head:
            if z_loc is None or z_scale is None:
                raise ValueError("unit_head needs z_loc and z_scale")
            self.register_buffer("z_loc", torch.as_tensor(z_loc, dtype=torch.float32))
            self.register_buffer("z_scale", torch.as_tensor(z_scale, dtype=torch.float32))
            self.unit_flow = zuko.flows.NSF(
                embedding.d_unit, embedding.unit_out + embedding.out_dim,
                transforms=unit_transforms, hidden_features=(unit_flow_hidden, unit_flow_hidden))

    def _unit_context(self, ctx, u):
        """ctx (B, C), u (B, N, U) -> (B, N, U + C)."""
        return torch.cat([u, ctx[:, None].expand(-1, u.shape[1], -1)], -1)

    def losses(self, x, n_trials, group_idx, phi, z_std):
        """Per-cohort (flow_nll, aux_nll, unit_nll); unit_nll is zero without a unit head."""
        ctx, aux_mean, aux_log_sd, unit_mask, u = self.embedding(x, n_trials, group_idx)
        phi_std = (phi - self.phi_loc) / self.phi_scale
        flow_nll = -self.flow(ctx).log_prob(phi_std)
        nll = (0.5 * ((z_std - aux_mean) / aux_log_sd.exp()) ** 2 + aux_log_sd).sum(-1)
        m = unit_mask.to(nll.dtype)
        aux_nll = (nll * m).sum(-1) / m.sum(-1)
        if not self.unit_head:
            return flow_nll, aux_nll, torch.zeros_like(flow_nll)
        B, N = unit_mask.shape
        c = self._unit_context(ctx, u).reshape(B * N, -1)
        unit_nll = -self.unit_flow(c).log_prob(z_std.reshape(B * N, -1)).reshape(B, N)
        unit_nll = (unit_nll * m).sum(-1) / m.sum(-1)
        return flow_nll, aux_nll, unit_nll

    @torch.no_grad()
    def sample(self, x, n_trials, group_idx, n_samples: int) -> torch.Tensor:
        """x (B, N, T, F) -> phi samples (n_samples, B, d_phi) in phi units."""
        ctx, _, _, _, _ = self.embedding(x, n_trials, group_idx)
        s = self.flow(ctx).sample((n_samples,))
        return s * self.phi_scale + self.phi_loc

    @torch.no_grad()
    def sample_units(self, x, n_trials, group_idx, n_samples: int) -> tuple[torch.Tensor, torch.Tensor]:
        """x (B, N, T, F) -> (z samples (n_samples, B, N, D) in unconstrained units, unit_mask (B, N))."""
        if not self.unit_head:
            raise RuntimeError("network has no unit head")
        ctx, _, _, unit_mask, u = self.embedding(x, n_trials, group_idx)
        s = self.unit_flow(self._unit_context(ctx, u)).sample((n_samples,))
        return s * self.z_scale + self.z_loc, unit_mask
