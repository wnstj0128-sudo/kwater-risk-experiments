from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import re
import unicodedata

import numpy as np
from PIL import Image, ImageOps
from scipy.fft import dctn


KWATER_INPUTS = Path(os.getenv("KWATER_INPUT_DIR", str(Path.home() / "Kwater")))
DATA = Path(os.getenv("KWATER_TRAIN_DIR", str(KWATER_INPUTS / "kwater-train")))
WORK = Path(__file__).resolve().parent
SUPPORTED = (
    'fall_height', 'slip_trip', 'caught_in_machine', 'struck_by_lifting',
    'electrical_energy', 'fire_explosion', 'chemical_exposure', 'other',
)


def hash_bits(values):
    return int.from_bytes(np.packbits(values.reshape(-1)).tobytes(), 'big')


def fingerprint(row):
    with Image.open(DATA / row['image']) as opened:
        image = ImageOps.exif_transpose(opened)
        aspect = math.log(image.width / image.height)
        low = image.convert('L')
        thumbnail = np.asarray(low.resize((9, 8), Image.Resampling.LANCZOS))
        frequency = dctn(np.asarray(low.resize((32, 32), Image.Resampling.LANCZOS), dtype=np.float32))[:8, :8]
    return (
        hash_bits(thumbnail[:, 1:] > thumbnail[:, :-1]),
        hash_bits(frequency > np.median(frequency.reshape(-1)[1:])),
        aspect,
    )


def groups_for(rows):
    with ThreadPoolExecutor(max_workers=4) as threads:
        fingerprints = list(threads.map(fingerprint, rows))
    parent = list(range(len(rows)))

    def find(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def join(left, right):
        parent[find(right)] = find(left)

    for left, (d1, p1, a1) in enumerate(fingerprints):
        for right, (d2, p2, a2) in enumerate(fingerprints[:left]):
            if abs(a1 - a2) <= 0.27 and (d1 ^ d2).bit_count() <= 8 and (p1 ^ p2).bit_count() <= 10:
                join(left, right)
    notes = {}
    for index, row in enumerate(rows):
        note = unicodedata.normalize('NFKC', row['notes']['scene_note']).casefold()
        note = re.sub(r'[^\w]', '', note)
        if len(note) >= 30:
            earlier = notes.setdefault(note, index)
            join(earlier, index)
    return [find(index) for index in range(len(rows))]


def partition(rows, groups):
    buckets = defaultdict(list)
    for i, group in enumerate(groups):
        buckets[group].append(i)
    clusters = list(buckets.values())
    targets = np.array((0.70, 0.15, 0.15))
    all_counts = np.asarray([
        [1, int(not row['target']['hazards']), int(len(row['target']['hazards']) > 1),
         *(int(code in row['target']['hazards']) for code in SUPPORTED)]
        for row in rows
    ])
    totals = all_counts.sum(0)
    counts = np.asarray([all_counts[chunk].sum(0) for chunk in clusters])
    rng = np.random.default_rng(420626)
    n = len(clusters)
    cuts = [round(targets[0] * n), round((targets[0] + targets[1]) * n)]
    best = None
    for _ in range(1500):
        indices = np.split(rng.permutation(n), cuts)
        distributions = np.asarray([counts[subset].sum(0) / totals for subset in indices])
        error = ((distributions - targets[:, None]) ** 2).mean()
        error += 2 * ((distributions[:, 0] - targets) ** 2).sum()
        if best is None or error < best[0]:
            best = error, indices
    return {
        name: sorted(i for idx in subset for i in clusters[idx])
        for name, subset in zip(('train', 'calibration', 'test'), best[1], strict=True)
    }


def main():
    rows = [json.loads(line) for line in (DATA / 'train.jsonl').read_text(encoding='utf-8').splitlines() if line.strip()]
    group_ids = groups_for(rows)
    pieces = partition(rows, group_ids)
    split_map = {index: name for name, indices in pieces.items() for index in indices}
    actual_groups = {name: {group_ids[i] for i in indices} for name, indices in pieces.items()}
    assert len(split_map) == len(rows)
    assert sum(map(len, actual_groups.values())) == len(set(group_ids))
    sizes = Counter(group_ids)
    print(f'Rows {len(rows)}, groups {len(sizes)}, groups with multiple rows {sum(n > 1 for n in sizes.values())}, largest group {max(sizes.values())}', flush=True)
    plan = []
    for index, row in enumerate(rows):
        plan.append({'sample_id': row['sample_id'], 'image': row['image'],
                     'group': group_ids[index], 'split': split_map[index],
                     'codes': list(row['target']['hazards'])})
    output = WORK / 'split.json'
    output.write_text(json.dumps(plan, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    for name in pieces:
        entries = [plan[i] for i in pieces[name]]
        by_class = Counter(code for entry in entries for code in entry['codes'])
        print(name, len(entries), 'no_visible', sum(not entry['codes'] for entry in entries), 'multiple', sum(len(entry['codes']) > 1 for entry in entries), dict(by_class), flush=True)


if __name__ == '__main__':
    main()
