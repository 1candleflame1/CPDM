"""Score paired 64px RGB outputs, including the unenhanced input baseline."""
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from guided_diffusion.single_step import ssim_loss

root = Path(sys.argv[1])
torch.set_num_threads(1)
def read(path):
    return torch.from_numpy(np.array(Image.open(path).convert('RGB'))).permute(2, 0, 1)[None].float() / 255

rows = []
for gt in sorted((root / 'gt').glob('*.png')):
    target = read(gt)
    row = {'name': gt.name}
    for side in ['input', 'generate']:
        pred = read(root / side / gt.name)
        mse = (pred - target).square().mean().item()
        row[side + '_psnr'] = -10 * math.log10(mse) if mse else float('inf')
        row[side + '_ssim'] = 1 - ssim_loss(2 * pred - 1, 2 * target - 1).item()
    rows.append(row)
if len(rows) != json.loads((root / 'sampling.json').read_text())['images']:
    raise ValueError('Missing paired results')
with (root / 'scores.csv').open('w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=rows[0])
    w.writeheader()
    w.writerows(rows)
summary = {k: np.mean([r[k] for r in rows]) for k in rows[0] if k != 'name'}
(root / 'scores.json').write_text(json.dumps(summary, indent=2))
print(root, summary)

if sys.argv[2:] == ['test']:
    excluded = ['1973.png', '1994.png', '2046.png', '3051.png', '3082.png']
    subset = [row for row in rows if row['name'] not in excluded]
    if len(rows) != 400 or len(subset) != 395:
        raise ValueError('Audited LSUI test keys do not match')
    scores = {k: np.mean([r[k] for r in subset]) for k in summary}
    (root / 'scores_395.json').write_text(json.dumps(scores, indent=2))
