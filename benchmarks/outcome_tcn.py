"""Compare synthetic-only temporal and geometric outcome classifiers.

The toy generator represents metrical and image measurements, including
occlusion and scene-level calibration error. The temporal model stays outside the production
pipeline. Both methods receive the same noisy position measurements.
"""

import json
from itertools import product

import numpy as np
import torch
from torch import nn

from strikevision.metrics import _crossing
from strikevision.schemas import ShotMetrics

GROUPS = ("direct", "rebound", "near_frame", "side_net", "occluded")
WIDTH, HEIGHT, RADIUS = 7.32, 2.44, 0.11
UNKNOWN = -1


def project(points, camera, focal):
    x, y, z = (points - camera).T
    yaw = np.arctan2(camera[0], -camera[2])
    depth = z * np.cos(yaw) - x * np.sin(yaw)
    u = z * np.sin(yaw) + x * np.cos(yaw)
    return np.column_stack((u, -y)) * focal / depth[:, None], depth


def geometry(times, xyz, visible, sigma):
    """Use the production decision rule with simulated position uncertainties."""
    shot = ShotMetrics(shot_id=1)
    measured = xyz[visible]
    if len(measured) >= 2:
        errors = np.broadcast_to(2 * sigma, measured.shape)
        _crossing(times[visible], measured, errors, shot, WIDTH, HEIGHT, RADIUS)
    return {"goal": 1, "miss": 0, "unknown": UNKNOWN}[shot.outcome]


def example(rng, group, goal, camera, focal, bias, sigma):
    t = np.linspace(-1, 1, 65) + rng.uniform(-0.004, 0.004, 65)
    relative = t - rng.uniform(-0.14, 0.14)
    speed = rng.uniform(9, 18)
    z = relative * speed
    x = rng.uniform(-2.5, 2.5)
    if group == "near_frame":
        sign = rng.choice((-1, 1))
        clearance = RADIUS + (1 if goal else -1) * rng.uniform(0.015, 0.18)
        x = sign * (WIDTH / 2 - clearance)
    elif group == "side_net" or (not goal and group != "rebound"):
        sign = rng.choice((-1, 1))
        x = sign * (WIDTH / 2 + (-0.45 if goal else 0.4) + rng.uniform(-0.15, 0.15))
    if group == "rebound":
        turn = rng.uniform(0.22, 0.9) if goal else rng.uniform(-0.4, 0.075)
        z = np.where(z <= turn, z, turn - (z - turn) * rng.uniform(0.25, 0.65))
    lateral = rng.normal(0, 0.55)
    if group == "side_net":
        lateral = -np.sign(x) * rng.uniform(0.8, 2.2)
    y = rng.uniform(0.65, 1.8) + rng.uniform(-1.5, 0.5) * relative - 3 * relative**2
    ideal = np.column_stack((x + lateral * relative, np.maximum(RADIUS, y), z))
    projected, depth = project(ideal, camera, focal)
    corners, _ = project(
        np.array([[side * WIDTH / 2, h, 0] for h in (0, HEIGHT) for side in (-1, 1)]),
        camera,
        focal,
    )
    visible = (rng.random(len(t)) > 0.06) & (depth > 3)
    visible &= np.abs(projected[:, 0]) < 550
    if group == "occluded":
        visible &= np.abs(relative - rng.uniform(-0.09, 0.09)) > rng.uniform(0.07, 0.31)
    observed = ideal + bias + rng.normal(0, sigma, ideal.shape)
    velocity = np.gradient(observed, t, axis=0)
    acceleration = np.gradient(velocity, t, axis=0)
    supported = np.convolve(visible, np.ones(5), mode="same") == 5
    positions = (observed / [4, 2.5, 10]) * visible[:, None]
    center_px = projected + rng.normal(0, 1.2, projected.shape)
    diameter_px = 2 * RADIUS * focal / depth + rng.normal(0, 0.4, len(t))
    image_features = np.column_stack((center_px, diameter_px)) / [250, 250, 20]
    kinematics = np.column_stack((velocity / 20, acceleration / 200)).clip(-4, 4)
    context = np.tile(np.r_[corners.ravel() / 250, sigma * 5], (len(t), 1))
    timing = np.column_stack((t, visible, supported))
    features = np.column_stack(
        (
            timing,
            positions,
            image_features * visible[:, None],
            kinematics * supported[:, None],
            context,
        )
    )
    return features.T, geometry(t, observed, visible, sigma)


def split(seed, scenes, trials):
    rng = np.random.default_rng(seed)
    features, truth, types, geometric = [], [], [], []
    for _ in range(scenes):
        camera = rng.uniform([-8, 1.4, -30], [8, 3.5, -24])
        focal = rng.uniform(650, 1100)
        sigma = rng.uniform(0.045, 0.12) * np.array([1, 1, 1.8])
        bias = rng.normal(0, sigma * 0.6)
        for group, label in product(GROUPS, (0, 1)):
            for _ in range(trials):
                inputs, decision = example(
                    rng, group, label, camera, focal, bias, sigma
                )
                features.append(inputs)
                truth.append(label)
                types.append(group)
                geometric.append(decision)
    feature_tensor = torch.tensor(np.stack(features), dtype=torch.float32)
    labels, categories, baseline = map(np.asarray, (truth, types, geometric))
    return feature_tensor, labels, categories, baseline


class TemporalModel(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv1d(channels, 24, 5, padding=2),
            nn.ReLU(),
            nn.Conv1d(24, 24, 5, dilation=2, padding=4),
            nn.ReLU(),
            nn.Conv1d(24, 24, 5, dilation=4, padding=8),
            nn.ReLU(),
        )
        self.classifier = nn.Linear(48, 2)

    def forward(self, features):
        encoded = self.encoder(features)
        return self.classifier(
            torch.cat((encoded.amax(dim=-1), encoded.mean(dim=-1)), dim=1)
        )


def train(features, truth):
    model = TemporalModel(features.shape[1])
    optimizer = torch.optim.Adam(model.parameters(), lr=0.002)
    labels = torch.tensor(truth, dtype=torch.long)
    for _ in range(12):
        for segment in torch.randperm(len(labels)).split(64):
            optimizer.zero_grad(set_to_none=True)
            logits = model(features[segment])
            nn.functional.cross_entropy(logits, labels[segment]).backward()
            optimizer.step()
    return model.eval()


def score(predicted, truth, groups):
    metrics = {}
    for name in ("all", *GROUPS):
        rows = np.ones(len(truth), dtype=bool) if name == "all" else groups == name
        resolved = rows & (predicted != UNKNOWN)
        count, total = int(resolved.sum()), int(rows.sum())
        errors = int(np.sum(predicted[resolved] != truth[resolved]))
        metrics[name] = {
            "resolved": count,
            "eligible": total,
            "errors": errors,
            "coverage": count / total,
            "conditional_error": errors / count if count else None,
        }
    return metrics


def experiment():
    torch.manual_seed(480)
    torch.set_num_threads(2)
    train_x, train_y, _, _ = split(seed=170, scenes=12, trials=14)
    test_x, test_y, groups, geometric = split(seed=671, scenes=6, trials=10)
    model = train(train_x, train_y)
    with torch.inference_mode():
        confidence, labels = model(test_x).softmax(dim=1).max(dim=1)
    threshold = 0.85
    temporal = np.where(confidence.numpy() >= threshold, labels.numpy(), UNKNOWN)
    return {
        "scope": "Synthetic trajectories only, with independent train and evaluation scenes from one generator.",
        "geometry": "Production crossing rule on synthetic positions with simulated two-sigma bounds.",
        "training_shots": len(train_y),
        "held_out_shots": len(test_y),
        "temporal_confidence_threshold": threshold,
        "geometric_model": score(geometric, test_y, groups),
        "temporal_model": score(temporal, test_y, groups),
    }


if __name__ == "__main__":
    print(json.dumps(experiment(), indent=2, allow_nan=False))
