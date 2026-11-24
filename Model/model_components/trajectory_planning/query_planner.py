"""Anchored multimodal query planner.

This is the original AutoE2E query-planner implementation that preceded the
PAD-derived variant. Each mode starts from a representative training control
trajectory, integrates that trajectory to ego-frame XY, and deformably reads
the fused BEV around the resulting waypoints.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from training.losses.control_rollout import integrate_controls_torch

from .base import BasePlanner


def _bev_grid_coordinates(
    xy_m: torch.Tensor,
    pc_range: Sequence[float],
) -> torch.Tensor:
    """Map ego-frame metres to ``grid_sample`` coordinates."""
    x_min, y_min, _, x_max, y_max, _ = pc_range
    x = xy_m[..., 0]
    y = xy_m[..., 1]
    column = (y_max - y) / (y_max - y_min)
    row = (x_max - x) / (x_max - x_min)
    return torch.stack([2.0 * column - 1.0, 2.0 * row - 1.0], dim=-1)


class _ModeQueryLayer(nn.Module):
    """Refine all mode control trajectories with trajectory-anchored queries."""

    def __init__(
        self,
        embed_dim: int,
        num_points: int,
        num_heads: int = 8,
        offset_scale: float = 0.05,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.num_points = num_points
        self.offset_scale = offset_scale
        self.sampling_offsets = nn.Linear(embed_dim, num_points * 2)
        self.attention_weights = nn.Linear(embed_dim, num_points)
        self.bev_output_proj = nn.Linear(embed_dim, embed_dim)
        self.time_attention = nn.MultiheadAttention(
            embed_dim,
            num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.mode_attention = nn.MultiheadAttention(
            embed_dim,
            num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim * 4, embed_dim),
        )
        self.norm_bev = nn.LayerNorm(embed_dim)
        self.norm_time = nn.LayerNorm(embed_dim)
        self.norm_mode = nn.LayerNorm(embed_dim)
        self.norm_ffn = nn.LayerNorm(embed_dim)
        self.control_head = nn.Linear(embed_dim, 2)
        nn.init.zeros_(self.control_head.weight)
        nn.init.zeros_(self.control_head.bias)

    def forward(
        self,
        queries: torch.Tensor,
        controls: torch.Tensor,
        initial_speed: torch.Tensor,
        bev_features: torch.Tensor,
        pc_range: Sequence[float],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size, num_modes, num_steps, channels = queries.shape

        flat_controls = controls.reshape(
            batch_size * num_modes,
            num_steps,
            2,
        )
        positions, _, _ = integrate_controls_torch(
            flat_controls,
            initial_speed.repeat_interleave(num_modes),
        )
        positions = positions.reshape(
            batch_size,
            num_modes,
            num_steps,
            2,
        )
        locations = _bev_grid_coordinates(positions, pc_range)
        offsets = self.sampling_offsets(queries).reshape(
            batch_size,
            num_modes,
            num_steps,
            self.num_points,
            2,
        )
        locations = locations.unsqueeze(-2) + offsets * self.offset_scale
        sampled = F.grid_sample(
            bev_features,
            locations.reshape(
                batch_size,
                num_modes * num_steps,
                self.num_points,
                2,
            ),
            mode="bilinear",
            padding_mode="zeros",
            align_corners=False,
        )
        sampled = sampled.permute(0, 2, 3, 1).reshape(
            batch_size,
            num_modes,
            num_steps,
            self.num_points,
            channels,
        )
        weights = self.attention_weights(queries).softmax(dim=-1)
        attended = (sampled * weights.unsqueeze(-1)).sum(dim=-2)
        queries = self.norm_bev(queries + self.bev_output_proj(attended))

        time_queries = queries.reshape(
            batch_size * num_modes,
            num_steps,
            channels,
        )
        time_output, _ = self.time_attention(
            time_queries,
            time_queries,
            time_queries,
            need_weights=False,
        )
        queries = self.norm_time(queries + time_output.reshape_as(queries))

        mode_queries = queries.permute(0, 2, 1, 3).reshape(
            batch_size * num_steps,
            num_modes,
            channels,
        )
        mode_output, _ = self.mode_attention(
            mode_queries,
            mode_queries,
            mode_queries,
            need_weights=False,
        )
        queries = self.norm_mode(
            queries
            + mode_output.reshape(
                batch_size,
                num_steps,
                num_modes,
                channels,
            ).permute(0, 2, 1, 3)
        )
        queries = self.norm_ffn(queries + self.ffn(queries))
        controls = controls + self.control_head(queries)
        return queries, controls


class QueryPlanner(BasePlanner):
    """Multimodal control planner with trajectory-anchored BEV queries."""

    def __init__(
        self,
        *,
        controls_anchors: torch.Tensor,
        embed_dim: int = 256,
        num_timesteps: int = 64,
        num_signals: int = 2,
        num_points: int = 8,
        egomotion_dim: int = 256,
        visual_history_dim: int = 896,
        num_layers: int = 2,
        num_heads: int = 8,
        pc_range: Sequence[float] = (
            -60.0,
            -60.0,
            -5.0,
            120.0,
            60.0,
            3.0,
        ),
    ) -> None:
        super().__init__()
        if num_signals != 2:
            raise ValueError("query planner expects acceleration/curvature controls")
        expected_anchor_shape = (
            int(controls_anchors.shape[0]),
            num_timesteps,
            num_signals,
        )
        if tuple(controls_anchors.shape) != expected_anchor_shape:
            raise ValueError("query planner anchors have the wrong shape")
        self.num_modes = int(controls_anchors.shape[0])
        self.num_timesteps = num_timesteps
        self.num_signals = num_signals
        self.egomotion_dim = egomotion_dim
        self.visual_history_dim = visual_history_dim
        self.pc_range = tuple(float(value) for value in pc_range)
        self.register_buffer(
            "control_anchors",
            controls_anchors.to(dtype=torch.float32).clone(),
        )
        self.ego_state_proj = nn.Linear(egomotion_dim, embed_dim)
        self.visual_history_proj = nn.Linear(visual_history_dim, embed_dim)
        self.mode_embed = nn.Embedding(self.num_modes, embed_dim)
        self.time_embed = nn.Embedding(num_timesteps, embed_dim)
        self.bev_value_proj = nn.Linear(embed_dim, embed_dim)
        self.layers = nn.ModuleList(
            [
                _ModeQueryLayer(
                    embed_dim,
                    num_points,
                    num_heads=num_heads,
                )
                for _ in range(num_layers)
            ]
        )
        self.score_head = nn.Linear(embed_dim, 1)
        self.last_mode_loss: torch.Tensor | None = None
        self.last_mode_controls: torch.Tensor | None = None
        self.last_mode_xy: torch.Tensor | None = None
        self.last_mode_scores: torch.Tensor | None = None
        self.last_selected_mode: torch.Tensor | None = None

    def forward(
        self,
        bev_features: torch.Tensor,
        visual_history: torch.Tensor,
        egomotion_history: torch.Tensor,
        **kwargs: Any,
    ) -> torch.Tensor:
        initial_speed = kwargs.get("initial_speed_mps")
        if not torch.is_tensor(initial_speed):
            raise ValueError(
                "query planner requires initial_speed_mps for trajectory anchoring"
            )
        target_xy = kwargs.get("trajectory_xy_m")
        target_valid = kwargs.get("trajectory_valid")
        batch_size = bev_features.shape[0]
        context = self.ego_state_proj(egomotion_history) + self.visual_history_proj(
            visual_history
        )
        queries = (
            context[:, None, None, :]
            + self.mode_embed.weight[None, :, None, :]
            + self.time_embed.weight[None, None, :, :]
        ).expand(
            batch_size,
            self.num_modes,
            self.num_timesteps,
            context.shape[-1],
        )
        controls = self.control_anchors[None].expand(
            batch_size,
            -1,
            -1,
            -1,
        )
        values = (
            self.bev_value_proj(bev_features.permute(0, 2, 3, 1))
            .permute(0, 3, 1, 2)
            .contiguous()
        )
        initial_speed = initial_speed.to(
            device=bev_features.device,
            dtype=bev_features.dtype,
        )

        for layer in self.layers:
            queries, controls = layer(
                queries,
                controls,
                initial_speed,
                values,
                self.pc_range,
            )

        mode_xy, _, _ = integrate_controls_torch(
            controls.reshape(
                batch_size * self.num_modes,
                self.num_timesteps,
                self.num_signals,
            ),
            initial_speed.repeat_interleave(self.num_modes),
        )
        mode_xy = mode_xy.reshape(
            batch_size,
            self.num_modes,
            self.num_timesteps,
            2,
        )
        scores = self.score_head(queries.mean(dim=2)).squeeze(-1)

        self.last_mode_loss = None
        if torch.is_tensor(target_xy) and torch.is_tensor(target_valid):
            target_xy = target_xy.to(
                device=mode_xy.device,
                dtype=mode_xy.dtype,
            )
            target_valid = target_valid.to(
                device=mode_xy.device,
                dtype=torch.bool,
            )
            error = torch.linalg.vector_norm(
                mode_xy - target_xy[:, None],
                dim=-1,
            )
            mask = target_valid[:, None, :].to(dtype=error.dtype)
            mean_error = (error * mask).sum(dim=-1) / mask.sum(dim=-1).clamp_min(1.0)
            selected = mean_error.argmin(dim=1)
            self.last_mode_loss = F.cross_entropy(
                scores.float(),
                selected,
            )
        else:
            selected = scores.argmax(dim=1)

        rows = torch.arange(batch_size, device=bev_features.device)
        selected_controls = controls[rows, selected]
        self.last_mode_controls = controls.detach()
        self.last_mode_xy = mode_xy.detach()
        self.last_mode_scores = scores.detach()
        self.last_selected_mode = selected.detach()
        return selected_controls.reshape(
            batch_size,
            self.num_timesteps * self.num_signals,
        )
