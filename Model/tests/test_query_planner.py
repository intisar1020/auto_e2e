"""Contract tests for the anchored multimodal trajectory query planner."""

from __future__ import annotations

import torch

from model_components.trajectory_planning import (
    PLANNER_REGISTRY,
    QueryPlanner,
    build_planner,
)
from training.losses.control_rollout import integrate_controls_torch


def _planner(**kwargs) -> QueryPlanner:
    defaults = {
        "controls_anchors": torch.zeros(4, 8, 2),
        "embed_dim": 32,
        "num_timesteps": 8,
        "num_signals": 2,
        "num_points": 4,
        "num_layers": 2,
        "num_heads": 4,
        "egomotion_dim": 24,
        "visual_history_dim": 40,
        "pc_range": (-32.0, -32.0, -5.0, 32.0, 32.0, 3.0),
    }
    defaults.update(kwargs)
    return QueryPlanner(**defaults)


def _inputs(
    *,
    batch_size: int = 2,
    requires_grad: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        torch.randn(
            batch_size,
            32,
            16,
            12,
            requires_grad=requires_grad,
        ),
        torch.randn(batch_size, 40),
        torch.randn(batch_size, 24),
        torch.full((batch_size,), 8.0),
    )


def _target_xy(
    plan: QueryPlanner,
    *,
    batch_size: int = 2,
) -> tuple[torch.Tensor, torch.Tensor]:
    controls = torch.zeros(batch_size, plan.num_timesteps, 2)
    controls[..., 1] = 0.01
    xy, _, _ = integrate_controls_torch(
        controls,
        torch.full((batch_size,), 8.0),
    )
    valid = torch.ones(batch_size, plan.num_timesteps, dtype=torch.bool)
    return xy, valid


def test_query_planner_is_registered() -> None:
    assert PLANNER_REGISTRY["query"] is QueryPlanner
    planner = build_planner(
        "query",
        controls_anchors=torch.zeros(4, 8, 2),
        embed_dim=32,
        num_timesteps=8,
        num_signals=2,
        num_points=4,
        num_layers=2,
        num_heads=4,
        egomotion_dim=24,
        visual_history_dim=40,
    )
    assert isinstance(planner, QueryPlanner)


def test_inference_selects_one_finite_mode() -> None:
    torch.manual_seed(3)
    planner = _planner().eval()
    bev, visual, ego, speed = _inputs()
    with torch.no_grad():
        output = planner(
            bev,
            visual,
            ego,
            initial_speed_mps=speed,
        )
    assert output.shape == (2, 16)
    assert torch.isfinite(output).all()
    assert planner.last_mode_controls is not None
    assert planner.last_mode_controls.shape == (2, 4, 8, 2)
    assert planner.last_mode_scores is not None
    assert planner.last_selected_mode is not None
    assert torch.equal(
        planner.last_selected_mode,
        planner.last_mode_scores.argmax(dim=1),
    )
    assert planner.last_mode_loss is None


def test_training_losses_and_gradients_reach_bev() -> None:
    torch.manual_seed(7)
    planner = _planner().train()
    bev, visual, ego, speed = _inputs(requires_grad=True)
    target_xy, target_valid = _target_xy(planner)
    output = planner(
        bev,
        visual,
        ego,
        initial_speed_mps=speed,
        trajectory_xy_m=target_xy,
        trajectory_valid=target_valid,
    )
    assert planner.last_mode_loss is not None
    assert torch.isfinite(planner.last_mode_loss)
    assert planner.last_mode_loss >= 0
    loss = output.square().mean() + planner.last_mode_loss
    loss.backward()
    assert bev.grad is not None and bev.grad.abs().sum() > 0
    planner_grads = [
        parameter.grad
        for parameter in planner.parameters()
        if parameter.grad is not None
    ]
    assert planner_grads
    assert any(gradient.abs().sum() > 0 for gradient in planner_grads)


def test_mode_waypoints_and_controls_are_stored() -> None:
    torch.manual_seed(11)
    planner = _planner(num_layers=3).eval()
    bev, visual, ego, speed = _inputs()
    with torch.no_grad():
        output = planner(
            bev,
            visual,
            ego,
            initial_speed_mps=speed,
        )
    assert output.shape == (2, 16)
    assert planner.last_mode_xy is not None
    assert planner.last_mode_xy.shape == (2, 4, 8, 2)
    assert torch.isfinite(planner.last_mode_xy).all()


def test_control_anchors_are_registered_and_preserved() -> None:
    torch.manual_seed(13)
    anchors = torch.randn(4, 8, 2) * 1e-3
    planner = _planner(controls_anchors=anchors).eval()
    bev, visual, ego, speed = _inputs()
    with torch.no_grad():
        output = planner(
            bev,
            visual,
            ego,
            initial_speed_mps=speed,
        )
    assert output.shape == (2, 16)
    assert torch.isfinite(output).all()
    assert torch.equal(planner.control_anchors, anchors)
    assert planner.last_mode_controls is not None
    assert planner.last_mode_controls.shape == (2, 4, 8, 2)
