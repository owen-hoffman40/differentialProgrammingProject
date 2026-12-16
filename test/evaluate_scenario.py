"""Read-only checkpoint evaluation on geometric turn / image-crossing proxies.

These labels use ground truth only for evaluation. Image-center crossings are
not confirmed crossings of the robot's path: camera motion can also cause them.
"""
import argparse
import csv
import json
import sys
from torch import nn
from pathlib import Path

import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from model import futureLatentPredictor, waypointHead, pedestrianMotionHead


ROOT = Path(__file__).resolve().parents[1]
DATA = Path('/media/owen-hoff/data/diffProgrammingProject/processed_with_stride4')
VARIANTS = ('visual', 'tracking', 'pose', 'jepa', 'full')


def checkpoint_path(args, variant):
    path = args.checkpoint_root / variant / f'{args.checkpoint}.pt'
    if path.exists():
        return path
    return args.checkpoint_root / f'{args.checkpoint}_{variant}{args.seed}.pt'


def model_options(parser):
    parser.add_argument('--checkpoint-root', type=Path, default=ROOT / 'stride4_seed41')
    parser.add_argument('--checkpoint', default='best')
    parser.add_argument('--seed', type=int, default=41)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--batch-size', type=int, default=64)


def test_files(args):
    if args.external_dir:
        return sorted(args.external_dir.glob('*.pt'))
    ck = torch.load(checkpoint_path(args, 'visual'), map_location='cpu', weights_only=True)
    files = [Path(f) for f in ck['splits']['test']]
    return [f if f.exists() else args.processed_root / f.parent.name / f.name for f in files]


def scenario_labels(data, turn_degrees=20.0, crossing_margin=0.05,
                    crossing_displacement=0.15):
    path = data['path_xy']
    origin = torch.zeros_like(path[:, :1])
    steps = torch.diff(torch.cat([origin, path], dim=1), dim=1)
    distance = steps.norm(dim=-1).sum(dim=1)
    early = path[:, 3]
    late = path[:, -1] - path[:, 3]
    # Two half-horizon directions, plus endpoint bearing from the initial
    # robot-forward axis (x). This is trajectory geometry, not measured yaw.
    cross = early[:, 0] * late[:, 1] - early[:, 1] * late[:, 0]
    dot = (early * late).sum(dim=1)
    bend = torch.atan2(cross, dot).abs().rad2deg()
    bend_valid = (early.norm(dim=1) >= 0.1) & (late.norm(dim=1) >= 0.1)
    bend = torch.where(bend_valid, bend, torch.zeros_like(bend))
    bearing = torch.atan2(path[:, -1, 1], path[:, -1, 0]).abs().rad2deg()
    turn_angle = torch.maximum(bend, bearing)
    turns = (distance >= 0.5) & (turn_angle >= turn_degrees)

    boxes = torch.cat([data['past_boxes'], data['future_boxes']], dim=1)
    visible = torch.cat([data['past_mask'], data['future_mask']], dim=1).bool()
    x = boxes[..., 0]
    lower = x.masked_fill(~visible, float('inf')).amin(dim=1)
    upper = x.masked_fill(~visible, -float('inf')).amax(dim=1)
    # Same tracked person must have >=3 observations and traverse both sides
    # of image center, with an appreciable horizontal displacement.
    crossing_tracks = ((visible.sum(dim=1) >= 3) & (lower <= 0.5 - crossing_margin) & (upper >= 0.5 + crossing_margin) & ((upper - lower) >= crossing_displacement))
    crossing = crossing_tracks.any(dim=1)
    labels = {
        'all': torch.ones_like(turns),
        'pedestrians_present': data['past_mask'].any(dim=(1, 2)),
        'robot_turn_proxy': turns,
        'image_crossing_proxy': crossing,
        'image_crossing_without_turn': crossing & ~turns,
        'turn_without_image_crossing': ~crossing & turns,
        'both_proxies': turns & crossing,
        'neither_proxy': ~turns & ~crossing,
    }
    return labels, turn_angle


def load_test_data(files):
    recordings = [torch.load(f, map_location='cpu', weights_only=True) for f in files]
    ids = [(f, i) for f, r in zip(files, recordings) for i in range(len(r['path_xy']))]
    data = {key: torch.cat([r[key] for r in recordings]) for key in recordings[0]}
    return data, ids


@torch.inference_mode()
def predict(checkpoint, variant, data, batch_size, device):
    def load(module, key):
        module.load_state_dict(checkpoint[key])
        return module.to(device).eval()

    if variant == 'visual':
        mlp = nn.Sequential(nn.Linear(771, 256), nn.GELU(), nn.Dropout(.1), nn.Linear(256, 16))
        head = load(mlp, 'visual_head')
    else:
        predictor = load(futureLatentPredictor(hidden_dim=512), 'pose_predictor')
        head = load(waypointHead(hidden_dim=256), 'waypoint_head')
    if variant == 'full':
        motion_head = load(pedestrianMotionHead(hidden_dim=128), 'motion_head')

    outputs, motion = [], []
    keys = ['z_past', 'ego_motion', 'past_poses', 'past_boxes', 'past_mask']
    for start in range(0, len(data['z_past']), batch_size):
        z, ego, poses, boxes, mask = [data[key][start:start + batch_size].to(device) for key in keys]
        if variant == 'visual':
            prediction = head(torch.cat([z, ego], dim=-1)).reshape(-1, 8, 2)
        else:
            if variant == 'tracking':
                poses = torch.zeros_like(poses)
            if variant in ('tracking', 'pose'):
                past = predictor.poseEncoder(poses, boxes, mask)
                latent = torch.zeros_like(past)
            else:
                latent, past = predictor(z, poses, boxes, mask)
            prediction = head(z, latent, past, ego)
            if variant == 'full':
                motion.append(motion_head(latent).cpu())
        outputs.append(prediction.cpu())
    return torch.cat(outputs), torch.cat(motion) if motion else None


def pedestrian_metrics(data, motion):
    # Same normalized box-center displacements and visibility masks as train.py.
    centers = data['past_boxes'][..., :2]
    last = torch.zeros_like(centers[:, 0])
    for t in range(centers.shape[1]):
        last = torch.where(data['past_mask'][:, t, :, None], centers[:, t], last)
    valid = data['past_mask'].any(dim=1)[:, None] & data['future_mask']
    target = data['future_boxes'][..., :2] - last[:, None]
    delta = motion - target
    distance = delta.norm(dim=-1)
    final = distance[:, -1][valid[:, -1]]
    return dict(units='normalized image coordinates',
                pedestrian_count=int(valid.sum()), pedestrian_final_count=final.numel(),
                motion_loss=float(delta[valid].abs().mean()) if valid.any() else None,
                pedestrian_ade=float(distance[valid].mean()) if valid.any() else None,
                pedestrian_fde=float(final.mean()) if final.numel() else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    model_options(parser)
    parser.add_argument('--processed-root', type=Path, default=DATA)
    parser.add_argument('--external-dir', type=Path)
    parser.add_argument('--scenes', nargs='+', help='GMU scene:start or scene:start:end (inclusive)')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--turn-degrees', type=float, default=20)
    parser.add_argument('--crossing-margin', type=float, default=.05)
    parser.add_argument('--crossing-displacement', type=float, default=.15)
    args = parser.parse_args()

    files = test_files(args)
    data, ids = load_test_data(files)
    if args.scenes:
        selected = set()
        for spec in args.scenes:
            scene, start, *end = map(int, spec.split(':'))
            last = end[0] if end else float('inf')
            matches = [i for i, (file, clip) in enumerate(ids)
                       if file.stem == f'jc_6_{scene}_merged_0' and start <= clip <= last]
            if not matches:
                parser.error(f'No clips matched {spec}')
            selected.update(matches)
        indices = sorted(selected)
        data = {key: value[indices] for key, value in data.items()}
        ids = [ids[i] for i in indices]
        files = {file for file, clip in ids}

    args.output_dir.mkdir(parents=True, exist_ok=False)
    labels, angles = scenario_labels(data, args.turn_degrees, args.crossing_margin, args.crossing_displacement)
    results = dict(seed=args.seed, checkpoint=args.checkpoint, recordings=len(files), clips=len(ids),
                   evaluation_source=str(args.external_dir or 'checkpoint test split'), variants={})
    print(f'Evaluating {len(files)} recordings, {len(ids)} clips')
    rows = []
    for variant in VARIANTS:
        path = checkpoint_path(args, variant)
        ck = torch.load(path, map_location='cpu', weights_only=True)
        predictions, motion = predict(ck, variant, data, args.batch_size, args.device)
        errors = (predictions - data['path_xy']).norm(dim=-1)
        ade, fde = errors.mean(1), errors[:, -1]
        metrics = {}
        print(variant, 'epoch', ck['epoch'])
        for name, mask in labels.items():
            count = int(mask.sum())
            metrics[name] = dict(n=count, ade_m=float(ade[mask].mean()) if count else None,
                                 fde_m=float(fde[mask].mean()) if count else None)
            if count:
                print(f"  {name} ({count})  ADE {metrics[name]['ade_m']:.5f} m  FDE {metrics[name]['fde_m']:.5f} m")
        result = dict(checkpoint_path=str(path), epoch=ck['epoch'], metrics=metrics)
        if motion is not None:
            result['pedestrian_motion'] = pedestrian_metrics(data, motion)
            print(result['pedestrian_motion'])
        results['variants'][variant] = result
        for i, (filename, clip) in enumerate(ids):
            rows.append(dict(variant=variant, source_file=str(filename), clip_index=clip,
                             ade_m=float(ade[i]), fde_m=float(fde[i]), turn_angle_degrees=float(angles[i]),
                             **{name: bool(mask[i]) for name, mask in labels.items()}))

    (args.output_dir / 'summary.json').write_text(json.dumps(results, indent=2))
    with (args.output_dir / 'clips.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print('Saved reports to', args.output_dir)


if __name__ == '__main__':
    main()
