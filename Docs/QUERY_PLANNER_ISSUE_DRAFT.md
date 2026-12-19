# Anchored Multimodal Query Planner for AutoE2E

## Summary

The active `"query"` planner is now the anchored multimodal planner originally
developed on `feat/query-planner`, rather than the later PAD-derived variant.
It generates eight candidate control trajectories, samples the fused BEV around
each candidate's own future waypoints, and selects a candidate with a learned
score head.

On the local KITScenes comparison, the anchored query planner is slightly worse
than GRU at 1 s, comparable at 2 s, and better from 3 s onward. At 6.4 s it
reduces ADE by 20.7% and FDE by 26.9%.

The implementation is in
[`query_planner.py`](../Model/model_components/trajectory_planning/query_planner.py).
The local experiment driver is
[`train_query_planner.py`](../local_training/train_query_planner.py).

## Why a query planner?

The GRU planner follows one recurrent reference path and produces one
acceleration/curvature trajectory. In an ambiguous scene, a single regressor
can average different behaviours into a trajectory that follows neither one.

The query planner instead:

- represents several possible driving modes explicitly;
- reads BEV evidence along every candidate path;
- refines the candidates with temporal and cross-mode attention;
- scores the modes and returns one control trajectory.

The output remains `[B, 64, 2]` acceleration/curvature controls, flattened to
`[B, 128]` at the planner interface. The existing rollout, evaluation, and
driver interfaces therefore do not change.

## Related implementations

We reviewed three query/proposal-based planners:

- **iPad/PAD** provides proposal queries, repeated refinement, and trajectory
  scoring with a relatively small planner-specific surface.
- **Drive-JEPA** uses a similar proposal-refinement structure but adds JEPA,
  simulation-derived score targets, pseudo-anchor targets, and score
  calibration.
- **Hydra-MDP** also generates and scores multiple trajectories, but relies
  heavily on simulation-derived reward targets.

An iPad/PAD-derived planner was implemented and evaluated first. It remained
behind GRU at every reported horizon and its scorer selected one proposal for
all 218 validation samples. The better-performing anchored query planner was
therefore restored from `feat/query-planner` and registered as the active
`"query"` planner. The PAD implementation remains available as an experimental
class.

## Architecture

### Inputs and trajectory anchors

The planner consumes:

- fused camera BEV features `[B, 256, H, W]`;
- ego-history features `[B, 256]`;
- visual-history features `[B, 896]`;
- initial speed `v0 [B]`;
- mode anchors `[M, 64, 2]`.

The anchors are representative expert acceleration/curvature trajectories
selected with k-medoids over integrated training trajectories. They are stored
as a non-trainable buffer and provide the initial controls for each mode.
Anchors are built only from the training split.

### Mode and time queries

Each mode and future timestep receives one query:

```text
context = ego_projection(ego_history)
        + visual_projection(visual_history)

query[m, t] = context + mode_embedding[m] + time_embedding[t]
controls[m, t] = anchor[m, t]
```

For the reported configuration this gives eight modes, 64 timesteps, and 256
channels per query.

### One query-refinement layer

Each of the two refinement layers performs:

1. Integrate the current mode controls into ego-frame XY.
2. Convert each waypoint to normalized BEV coordinates.
3. Sample eight learned offsets around every waypoint from the fused BEV.
4. Add the sampled BEV evidence to the query.
5. Apply temporal self-attention within each mode.
6. Apply cross-mode attention at each future timestep.
7. Apply an FFN.
8. Predict a residual acceleration/curvature update.

Simplified forward pass:

```text
q = context + mode_embedding + time_embedding
c = trajectory_anchors

repeat 2 times:
    xy = integrate_controls(c, initial_speed)
    bev = sample_eight_points(BEV, xy)

    q = q + project(bev)
    q = temporal_attention(q)
    q = cross_mode_attention(q)
    q = q + FFN(q)

    c = c + control_head(q)

mode_scores = score_head(mean_over_time(q))
selected_controls = c[argmax(mode_scores)]
```

The temporal attention lets a mode maintain a consistent maneuver over time.
The cross-mode attention lets candidates exchange evidence before scoring.

## Controls to ego-frame XY

The planner still predicts `(a, kappa)`, acceleration and curvature. The shared
rollout converts them to XY with the semi-implicit unicycle model:

```text
v_t     = max(0, v_{t-1} + a_t dt)
theta_t = sum_{i <= t}(v_i kappa_i dt)
x_t     = sum_{i <= t}(v_i cos(theta_i) dt)
y_t     = sum_{i <= t}(v_i sin(theta_i) dt)
```

with `dt = 0.1 s`. These XY points are both the BEV sampling references inside
the planner and the points used by the trajectory loss.

## Training objective

Training uses winner-takes-all mode supervision. For each sample, the mode with
the lowest mean valid XY error is selected as the training winner:

```text
winner = argmin_m mean_t(||xy[m, t] - xy_gt[t]||)
mode_loss = cross_entropy(mode_scores, winner)
loss = trajectory_xy_loss + route_loss + 0.1 * mode_loss
```

At inference, the mode with the highest learned score is returned.

## Parameters

Reported configuration: 8 modes, 64 timesteps, 256-D embeddings, two layers,
eight attention heads, and eight sampled BEV points per waypoint.

| Component | Parameters |
|---|---:|
| Two trajectory-query refinement layers | 2,252,852 |
| Ego and visual history projections | 295,424 |
| BEV value projection | 65,792 |
| Mode and time embeddings | 18,432 |
| Mode score head | 257 |
| **Trainable query planner** | **2,632,757** |

The trajectory anchors contain `8 x 64 x 2 = 1,024` float32 values, or about
4 KiB, and are non-trainable.

For comparison:

| Planner | Planner parameters | Whole network |
|---|---:|---:|
| GRU | 835,380 | 79,906,522 |
| Anchored query | **2,632,757** | **81,703,899** |

The query planner is 2.633 M parameters, approximately 3.15x larger than the
0.835 M-parameter GRU at the planner level.

## Local training protocol

Both runs use the same released camera-BEV checkpoint
(`bevformer_v2_t8_split_navigation_v5`) with the camera path frozen. Only the
planner is trained.

| Setting | Value |
|---|---:|
| Training scenes / samples | 61 / 1,697 |
| Validation scenes / samples | 9 / 218 |
| Batch size | 1 |
| Gradient accumulation | 16 |
| Effective batch size | 16 |
| Optimizer | AdamW |
| Learning rate | `3e-5` |
| Weight decay | `1e-2` |
| Gradient clipping | `1.0` |
| Precision | BF16 |
| Seed | 149 |
| Mode-loss weight | 0.1 |
| Requested / recorded epochs | 10 / 2 |

The comparison is planner-only: fusion, navigation, camera BEV, and route
encoder weights start from the same checkpoint and remain frozen.

## ADE comparison

The query result is from `query-planner-only-20261115-002022`, best recorded
epoch 2. The GRU result is from `gru-planner-only-20261115-203356`, best
recorded epoch 1.

| Planner | ADE @ 1 s | ADE @ 2 s | ADE @ 3 s | ADE @ 5 s | ADE @ 6.4 s |
|---|---:|---:|---:|---:|---:|
| GRU | **0.226** | **0.710** | 1.482 | 3.875 | 6.129 |
| Anchored query | 0.247 | 0.741 | **1.435** | **3.272** | **4.860** |

## FDE comparison

| Planner | FDE @ 1 s | FDE @ 2 s | FDE @ 3 s | FDE @ 5 s | FDE @ 6.4 s |
|---|---:|---:|---:|---:|---:|
| GRU | **0.521** | 1.877 | 4.098 | 10.962 | 17.088 |
| Anchored query | 0.571 | **1.868** | **3.666** | **8.395** | **12.467** |

The query planner also reaches **2.125 m minADE at 6.4 s**.

Relative to GRU, anchored query:

- is 0.021 m worse in ADE and 0.050 m worse in FDE at 1 s;
- is 0.031 m worse in ADE but 0.009 m better in FDE at 2 s;
- improves ADE by 0.048 m at 3 s, 0.603 m at 5 s, and 1.268 m at 6.4 s;
- improves FDE by 0.433 m at 3 s, 2.567 m at 5 s, and 4.603 m at 6.4 s.

## Current limitation

The query scorer is still concentrated: on the 218 validation samples it chose
mode 4 for 173 samples, mode 2 for 22, mode 1 for 17, and mode 3 for 6. It did
not choose modes 5-7.

The gap between the best candidate and the selected candidate also remains:
6.4 s minADE is 2.125 m while selected-trajectory ADE is 4.860 m. Improving
mode scoring is therefore the main open question for this architecture; the
current result already shows that anchored mode candidates provide useful
long-horizon proposals.

This is a local 218-sample comparison, not a full KITScenes or closed-loop
benchmark result.
