"""Plot one example per recording, ranked by turn angle or visible people."""
import argparse
import csv
import json
from pathlib import Path

from plot_paths import SOURCE, plot_clips
from evaluate_scenario import DATA, ROOT, load_test_data, model_options, scenario_labels, test_files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    model_options(parser)
    parser.add_argument('--source-root', type=Path, default=SOURCE)
    parser.add_argument('--processed-root', type=Path, default=DATA)
    parser.add_argument('--external-dir', type=Path)
    parser.add_argument('--selection', choices=['turns', 'dense'], default='turns')
    parser.add_argument('--count', type=int, default=10)
    parser.add_argument('--output', type=Path, default=ROOT / 'output/examples41')
    args = parser.parse_args()

    data, ids = load_test_data(test_files(args))
    labels, angles = scenario_labels(data)
    scores = {}
    if args.selection == 'turns':
        for i, turn in enumerate(labels['robot_turn_proxy']):
            if turn:
                scores[i] = float(angles[i])
    else:
        # Use ACME tracks to count people beyond the model's five-person cap.
        previous = None
        for i, (file, clip) in enumerate(ids):
            if file != previous:
                source = args.source_root / file.parent.name / file.stem / 'tracks.json'
                counts = {row['frame_idx']: len({d['track_id'] for d in row['detections']})
                          for row in json.loads(source.read_text())}
                previous = file
            scores[i] = counts.get(4 * clip + 15, 0)

    best = {}
    for i in sorted(scores, key=scores.get, reverse=True):
        best.setdefault(ids[i][0], i)
    selected = list(best.values())[:args.count]
    clips = [ids[i] for i in selected]
    outputs = [args.output / f'{rank:02d}-{p.stem}-clip{k}.png'
               for rank, (p, k) in enumerate(clips, 1)]
    args.output.mkdir(parents=True, exist_ok=False)
    plot_clips(args, {k: v[selected] for k, v in data.items()}, clips, outputs)
    with (args.output / 'selection.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['plot', 'source_file', 'clip_index', 'turn_degrees' if args.selection == 'turns' else 'tracks'])
        for i, output in zip(selected, outputs):
            writer.writerow([output.name, *ids[i], scores[i]])


if __name__ == '__main__':
    main()
