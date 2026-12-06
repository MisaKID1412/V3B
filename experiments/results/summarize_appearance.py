"""Recompute equal-room means, sample SDs, paired differences, bootstrap CIs, and wins."""
import csv
import json
import sys
from collections import defaultdict
from itertools import product
from statistics import stdev

import numpy as np
from pathlib import Path

SEED = 2035
REPLICATES = 10000
METRICS = ('PSNR', 'SSIM', 'LPIPS', 'MAE', 'Dispersion')
FULL = 'Full V3B (illuminated)'
PANORAMA = 'Full V3B (illuminated)'
UNLIT = 'V3B clean BaseColor (unlit)'


def signed_rank_p(differences):
    """Two-sided exact signed rank test, using midranks and dropping zero differences."""
    differences = differences[differences != 0]
    absolute = abs(differences)
    ranks = np.array([1 + (absolute < x).sum() + ((absolute == x).sum() - 1) / 2 for x in absolute])
    observed = abs(np.sign(differences) @ ranks)
    signs = np.array(list(product((-1, 1), repeat=len(ranks))))
    return np.mean(abs(signs @ ranks) >= observed)


def report(path, full_method, comparisons, writer, rooms):
    methods = defaultdict(lambda: defaultdict(dict))
    with path.open(encoding='utf-8', newline='') as stream:
        reader = csv.DictReader(stream)
        long_form = 'metric' in reader.fieldnames
        metrics = [metric for metric in METRICS if metric in reader.fieldnames]
        for row in reader:
            room, method = row['room'], row['method']
            scores = methods[method][room]
            entries = [(row['metric'], row['value'])] if long_form else [(m, row[m]) for m in metrics]
            for metric, value in entries:
                if metric not in METRICS or metric in scores:
                    raise ValueError(f'Invalid or duplicate metric {metric} for {room}, {method}')
                scores[metric] = float(value)
    if full_method not in methods or any(sorted(rows) != rooms for rows in methods.values()):
        raise ValueError(f'Unmatched room IDs in {path.name}')
    samples = np.random.Generator(np.random.PCG64(SEED)).integers(0, len(rooms), size=(REPLICATES, len(rooms)))
    for method, measurements in methods.items():
        for name in METRICS:
            if not any(name in scores for scores in measurements.values()):
                continue
            if not all(name in scores for scores in measurements.values()):
                raise ValueError(f'Incomplete {name} room scores for {method}')
            values = [measurements[r][name] for r in rooms]
            writer.writerow([path.stem, method, '', name, np.mean(values), stdev(values), '', '', '', ''])
    for method, comparator, n_metrics in comparisons:
        for i, name in enumerate(METRICS[:n_metrics]):
            diffs = np.array([methods[method][r][name] - methods[comparator][r][name] for r in rooms])
            low, high = np.percentile(diffs[samples].mean(axis=1), [2.5, 97.5])
            wins = np.count_nonzero(diffs > 0 if i < 2 else diffs < 0)
            writer.writerow([path.stem, method, comparator, name, diffs.mean(), '', low, high, wins, signed_rank_p(diffs)])


def main():
    folder = Path(__file__).resolve().parent
    manifest = json.loads((folder / 'paper_rooms.json').read_text(encoding='utf-8'))
    rooms = sorted(manifest['room_ids'])
    if len(rooms) != manifest['room_count'] or len(set(rooms)) != len(rooms):
        raise ValueError('Invalid evaluation room list')
    writer = csv.writer(sys.stdout)
    writer.writerow(['sheet', 'method', 'comparator', 'metric', 'mean or paired difference', 'SD', 'CI low', 'CI high', 'wins', 'unadjusted p'])
    report(folder / 'table1_per_room.csv', FULL, [(FULL, b, 5) for b in ('MVInpainter', 'Fillerbuster')]
           + [(UNLIT, b, 1) for b in ('MVInpainter', 'Fillerbuster')] + [(FULL, UNLIT, 1)], writer, rooms)
    report(folder / 'table2_per_room.csv', PANORAMA, [(PANORAMA, b, 4) for b in ('LGPN', 'PanoDR')], writer, rooms)


if __name__ == '__main__':
    main()
