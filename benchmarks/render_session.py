"""Render the four stationary placements with subpixel ray/sphere coverage."""

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

SCENE = json.loads(Path(__file__).with_name("synthetic_bias.json").read_text())
WIDTH, HEIGHT = SCENE["image_size"]
FOCAL = SCENE["focal_px"]
PRINCIPAL = np.array([WIDTH, HEIGHT]) / 2
RADIUS = SCENE["ball_diameter_m"] / 2


def unit(v):
    return v / np.linalg.norm(v)


def look_at(direction):
    forward = unit(direction)
    right = unit(np.cross([0, 1, 0], forward))
    return np.array([right, np.cross(right, forward), forward])


@dataclass(frozen=True)
class Camera:
    position: tuple[float, float, float] = tuple(SCENE["camera_m"])
    focal: float = FOCAL

    @property
    def axes(self):
        return look_at(np.subtract(SCENE["target_m"], self.position))

    @classmethod
    def orbit(cls, range_m, height_m, angle_deg, focal_px):
        angle = math.radians(angle_deg)
        return cls(
            (range_m * math.sin(angle), height_m, -range_m * math.cos(angle)), focal_px
        )


DEFAULT = Camera()


def project(points, camera=DEFAULT):
    q = (np.asarray(points) - camera.position) @ camera.axes.T
    return PRINCIPAL + camera.focal * q[..., :2] / q[..., 2:]


def samples(lo, hi, count):
    # Pixel centers use integer coordinates.
    return lo - 0.5 + (np.arange((hi - lo) * count) + 0.5) / count


def background(camera=DEFAULT, *, legacy_stripes=False):
    image = Image.new("RGB", (WIDTH, HEIGHT), "#729aa5")
    draw = ImageDraw.Draw(image)
    draw.rectangle([0, 355, WIDTH, HEIGHT], fill="#489443")
    axes = camera.axes
    for z in range(0, -18, -2):
        # Clip distant stripe ends before projection for oblique views.
        points = np.array(
            [[-80, 0, z], [80, 0, z], [80, 0, z - 1], [-80, 0, z - 1]], dtype=float
        )
        depth = (points - camera.position) @ axes[2]
        if not legacy_stripes and np.any(depth < 1):
            points[:, 0] += np.maximum(1 - depth, 0) / axes[2, 0]
        strip = project(points, camera)
        draw.polygon(list(map(tuple, strip)), fill="#509a47")
    # Intersect subpixel rays with the front plane instead of rounding
    # polygon vertices and filling both endpoints (which narrows the opening).
    rgb = np.array(image)
    width, height = SCENE["goal_m"]
    half = width / 2
    bounds = project(
        [[x, y, 0] for x in (-half - 0.12, half + 0.12) for y in (0, height + 0.12)],
        camera,
    )
    left, top = np.floor(bounds.min(axis=0)).astype(int)
    right, bottom = np.ceil(bounds.max(axis=0)).astype(int) + 1
    if left < 0 or right > WIDTH or top < 0 or bottom > HEIGHT:
        raise ValueError("Goal outside image")
    n = 8
    u = (samples(left, right, n) - PRINCIPAL[0]) / camera.focal
    v = (samples(top, bottom, n)[:, None] - PRINCIPAL[1]) / camera.focal

    def ray(i):
        return axes[0, i] * u + axes[1, i] * v + axes[2, i]

    t = -camera.position[2] / ray(2)
    x = abs(camera.position[0] + t * ray(0))
    y = camera.position[1] + t * ray(1)
    frame = (
        (x <= half + 0.12)
        & (y >= 0)
        & (y <= height + 0.12)
        & ((x >= half) | (y >= height))
    )
    alpha = frame.reshape(bottom - top, n, right - left, n).mean(axis=(1, 3))[
        :, :, None
    ]
    patch = rgb[top:bottom, left:right]
    patch[:] = np.rint(patch * (1 - alpha) + 255 * alpha)
    return rgb


def sphere_rays(center, rays, radius):
    """Project a front-view ball photograph along the sphere's tangent cone."""
    direction = unit(center)
    right = unit(np.cross([0, 1, 0], direction))
    down = np.cross(direction, right)
    # A ray hits iff its closest point lies in front and within one radius.
    along = rays @ center
    hit = (along > 0) & (
        along**2 >= (rays**2).sum(axis=-1) * (center @ center - radius**2)
    )
    tangent = radius / math.sqrt(center @ center - radius**2)
    scale = (rays @ direction) * tangent
    return hit, (rays @ right) / scale, (rays @ down) / scale


def render(field, texture, x, z, *, n=12, seed=42, rotation=0, camera=DEFAULT):
    center = (np.array([x, RADIUS, z]) - camera.position) @ camera.axes.T
    u, v = PRINCIPAL + camera.focal * center[:2] / center[2]
    r = camera.focal * RADIUS / center[2]
    if center[2] <= RADIUS or not (0 <= u < WIDTH and 0 <= v < HEIGHT):
        raise ValueError("Ball outside image")
    left, right = max(0, int(u - 2 * r)), min(WIDTH, math.ceil(u + 2 * r))
    top, bottom = max(0, int(v - 2 * r)), min(HEIGHT, math.ceil(v + 2 * r))
    xx, yy = np.meshgrid(samples(left, right, n), samples(top, bottom, n))
    rays = np.stack(
        (
            (xx - PRINCIPAL[0]) / camera.focal,
            (yy - PRINCIPAL[1]) / camera.focal,
            np.ones_like(xx),
        ),
        axis=2,
    )
    hit, a, b = sphere_rays(center, rays, RADIUS)
    if not hit.any() or hit[[0, -1]].any() or hit[:, [0, -1]].any():
        raise ValueError("Incomplete ball silhouette")
    # Record the actual supersampled mask. These labels never enter detection.
    truth = {
        "distance_m": math.hypot(x, z),
        "center_px": [float(xx[hit].mean()), float(yy[hit].mean())],
        "diameter_px": 2 * math.sqrt(hit.sum() / math.pi) / n,
    }
    patch = field[top:bottom, left:right].repeat(n, axis=0).repeat(n, axis=1)
    shadow = ((xx - u - 0.175 * r) / (1.175 * r)) ** 2 + (
        (yy - v - 0.985 * r) / (0.185 * r)
    ) ** 2 <= 1
    patch[shadow] = [34, 69, 36]
    # Fit the visible disk inside the photographed ball, excluding the grass.
    angle = math.radians(rotation)
    c, s = math.cos(angle), math.sin(angle)
    a, b = c * a + s * b, -s * a + c * b
    h, w = texture.shape[:2]
    tx = np.rint(w * (0.495 + 0.41 * a[hit])).astype(int)
    ty = np.rint(h * (0.505 + 0.415 * b[hit])).astype(int)
    patch[hit] = texture[ty, tx]
    rgb = field.copy()
    rgb[top:bottom, left:right] = np.rint(
        patch.reshape(bottom - top, n, right - left, n, 3).mean(axis=(1, 3))
    )
    noisy = np.clip(
        rgb + np.random.default_rng(seed).normal(0, 4, rgb.shape), 0, 255
    ).astype(np.uint8)
    return noisy, truth


def write_session(
    path, texture_path, seed=42, rotation=0, *, camera=DEFAULT, legacy_stripes=False
):
    import av

    labels = path.with_suffix(".json")
    if path.suffix.lower() != ".mov" or path.exists() or labels.exists():
        raise ValueError("Choose an unused .mov path with space for its .json labels")
    references = []
    field = background(camera, legacy_stripes=legacy_stripes)
    with Image.open(texture_path) as image:
        if min(image.size) < 16:
            raise ValueError(
                "Expected a front-view ball texture at least 16 px wide and tall"
            )
        texture = np.asarray(image.convert("RGB"))
    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), "w", options={"movflags": "use_metadata_tags"}) as out:
        out.metadata["com.apple.quicktime.camera.focal_length.35mm_equivalent"] = str(
            camera.focal * math.hypot(36, 24) / math.hypot(WIDTH, HEIGHT)
        )
        stream = out.add_stream("libx264", rate=30)
        stream.codec_context.width, stream.codec_context.height = WIDTH, HEIGHT
        stream.codec_context.pix_fmt = "yuv420p"
        stream.codec_context.gop_size = 10
        for i, (x, z) in enumerate(SCENE["placements_xz_m"]):
            rgb, truth = render(
                field, texture, x, z, seed=seed, rotation=rotation, camera=camera
            )
            references.append(dict(first_frame=10 * i, last_frame=10 * i + 9, **truth))
            for _ in range(10):
                out.mux(stream.encode(av.VideoFrame.from_ndarray(rgb, format="rgb24")))
        out.mux(stream.encode())
    labels.write_text(json.dumps(references, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--texture", type=Path, default=Path("debug/football.jpg"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--rotation", type=float, default=0, help="Rotate the ball texture in degrees"
    )
    parser.add_argument(
        "--legacy-stripes",
        action="store_true",
        help="Reproduce the original single-camera pitch background",
    )
    args = parser.parse_args()
    write_session(
        args.output,
        args.texture,
        args.seed,
        args.rotation,
        legacy_stripes=args.legacy_stripes,
    )
