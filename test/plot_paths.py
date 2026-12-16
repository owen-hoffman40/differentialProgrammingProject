"""Plot one stride-four clip with the five goal-free models."""
import argparse
from pathlib import Path

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

from evaluate_scenario import VARIANTS, checkpoint_path, model_options, predict

SOURCE = Path('/media/owen-hoff/data/datasets/ACME/sampled_data')
COLORS = ['#1565db', '#e17900', '#009678', '#8743c6', '#d72a54', 'black']


def find_source_frame(sample_path, clip_index, sample, source_root, site, camera, stride=4):
    # Each clip starts four frames later and uses 16 observed frames.
    folder = source_root / (site or sample_path.parent.name) / sample_path.stem
    return folder / (camera or 'imgs') / f'{clip_index * stride + 15}.jpg'


def project_path(path, calibration):
    transform = np.asarray(calibration['T_camera_from_ground'])
    intrinsic = np.asarray(calibration['K'])
    ground = np.column_stack([path, np.zeros(len(path)), np.ones(len(path))])
    camera = (transform @ ground.T).T[:, :3]
    valid = np.isfinite(camera).all(axis=1) & (camera[:, 2] > 1e-3)
    pixels = np.full((len(path), 2), np.nan)
    if valid.any():
        distortion = np.asarray(calibration.get('distortion', []), dtype=float)
        projected, _ = cv2.projectPoints(camera[valid], np.zeros(3), np.zeros(3),
                                         intrinsic, distortion if distortion.size else None)
        pixels[valid] = projected.reshape(-1, 2)
    return pixels


def load_acme_calibration(source_root, site, image_size):
    """Use the published GMU ground-to-optical transform and image intrinsics."""
    from acme_dataset.calibration import (
        read_camera_info_txt, read_tf_static_txt, transform_matrix,
    )
    folder = source_root / "extrinsics_intrinsics" / site
    info = read_camera_info_txt(folder / "_zed2_zed_node_rgb_camera_info.txt")
    graph = {}
    for _, row in read_tf_static_txt(folder / "_tf_static.txt").iterrows():
        transform = transform_matrix(row)
        parent, child = row["parent"], row["child"]
        graph.setdefault(child, []).append((parent, transform))
        graph.setdefault(parent, []).append((child, np.linalg.inv(transform)))
    pending = [("base_footprint", np.eye(4))]
    visited = set()
    while pending:
        frame, transform = pending.pop()
        if frame in visited:
            continue
        visited.add(frame)
        if frame == info["frame_id"]:
            return dict(K=info["K"].tolist(),
                        T_camera_from_ground=transform.tolist(),
                        image_size=list(image_size),
                        distortion=info.get("D", np.zeros(5)).tolist())
        for neighbor, edge in graph.get(frame, []):
            pending.append((neighbor, edge @ transform))
    raise ValueError("No base_footprint-to-optical transform in published calibration")


def plot_clips(args, data, ids, outputs):
    paths = {}
    for variant in VARIANTS:
        ck = torch.load(checkpoint_path(args, variant), map_location='cpu', weights_only=True)
        paths[variant], _ = predict(ck, variant, data, args.batch_size, args.device)
    paths['operator'] = data['path_xy']

    for i, ((file, index), output) in enumerate(zip(ids, outputs)):
        site = file.parent.name
        frame = find_source_frame(file, index, None, args.source_root, site, 'imgs')
        image = plt.imread(frame)
        if getattr(args, 'show_poses', False):
            from ultralytics import YOLO
            model = YOLO(Path(__file__).resolve().parents[1] / 'src/yolo26l-pose.pt')
            result = model(image[:, :, ::-1].copy(), device=args.device, verbose=False)[0]
            image = result.plot(boxes=False, kpt_radius=2)[:, :, ::-1]
        h, w = image.shape[:2]
        fig, (view, bird) = plt.subplots(1, 2, figsize=(14, 7))
        fig.suptitle(f'{file.stem}  /  Clip {index}  /  Seed {args.seed}')
        view.imshow(image)
        view.axis('off')
        view.set_title('Last observed frame')
        if site == 'gmu':
            calibration = load_acme_calibration(args.source_root, site, (w, h))
            view.set_title('Last observed frame with flat-ground projection')
        for (name, tracks), color in zip(paths.items(), COLORS):
            xy = tracks[i].numpy()
            style = '.--' if name == 'operator' else '.-'
            bird.plot(-xy[:, 1], xy[:, 0], style, color=color, label=name)
            if site == 'gmu':
                view.plot(*project_path(xy, calibration).T, style, color=color)
        view.set(xlim=(0, w), ylim=(h, 0))
        bird.plot(0, 0, 'k^', label='robot')
        bird.set(xlabel='Right (m)', ylabel='Forward (m)', title='Two-second forecast')
        bird.set_aspect('equal', adjustable='datalim')
        bird.grid(alpha=.3)
        bird.legend()
        output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, dpi=140, bbox_inches='tight')
        plt.close(fig)
        print(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    model_options(parser)
    parser.add_argument('--source-root', type=Path, default=SOURCE)
    parser.add_argument('--sample', type=Path, required=True)
    parser.add_argument('--index', type=int, required=True)
    parser.add_argument('--output', type=Path, default=Path('path_overlay.png'))
    parser.add_argument('--show-poses', action='store_true', help='Overlay YOLO poses on the displayed frame')
    args = parser.parse_args()
    recording = torch.load(args.sample, map_location='cpu', weights_only=True)
    data = {key: value[args.index:args.index + 1] for key, value in recording.items()}
    plot_clips(args, data, [(args.sample, args.index)], [args.output])


if __name__ == '__main__':
    main()
