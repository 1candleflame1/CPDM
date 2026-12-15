"""Aggregate the five fixed test arms and export paired comparisons and images."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from scripts.image_single_step import write_json

root = Path('output/lsui_single_test_v1')
protocol = json.loads((root / 'protocol.json').read_text())
methods = ['ddpm1000', 'ddim1000', 'ddim50', 'distill', 'gt']
per_image, summary = {}, []
for method in methods:
    directory = root / method
    timing = json.loads((directory / 'sampling.json').read_text())
    scores = json.loads((directory / 'scores.json').read_text())
    reduced = json.loads((directory / 'scores_395.json').read_text())
    with (directory / 'scores.csv').open() as handle:
        records = {r['name']: r for r in csv.DictReader(handle)}
    if len(records) != 400 or timing['images'] != 400:
        raise ValueError('Incomplete test results')
    if per_image and records.keys() != next(iter(per_image.values())).keys():
        raise ValueError('Mismatched test keys')
    if timing['cuda_visible_devices'] != protocol['physical_gpu']:
        raise ValueError('Mismatched CUDA device')
    per_image[method] = records
    psnr_values = np.array([float(r['generate_psnr']) for r in records.values()])
    summary.append(dict(method=method, images=400,
                        mean_mse=float(np.mean(10 ** (-psnr_values / 10))),
                        psnr_p10=float(np.quantile(psnr_values, .1)),
                        psnr_median=float(np.median(psnr_values)),
                        psnr_min=float(psnr_values.min()), below_20db=int((psnr_values < 20).sum()),
                        psnr=scores['generate_psnr'],
                        ssim=scores['generate_ssim'], psnr_395=reduced['generate_psnr'],
                        ssim_395=reduced['generate_ssim'], nfe=timing['nfe_per_image'],
                        forward_ms=timing['ms_per_image'],
                        pipeline_ms=timing['pipeline_ms_per_image'],
                        peak_allocated_mib=timing['peak_cuda_allocated_bytes'] / 2**20))
    for metric in ['input_psnr', 'input_ssim']:
        if abs(scores[metric] - json.loads((root / methods[0] / 'scores.json').read_text())[metric]) > 1e-9:
            raise ValueError('Input baseline mismatch')
baseline = json.loads((root / 'distill' / 'scores.json').read_text())
baseline_395 = json.loads((root / 'distill' / 'scores_395.json').read_text())
input_baseline = dict(images=400, psnr=baseline['input_psnr'], ssim=baseline['input_ssim'],
                      psnr_395=baseline_395['input_psnr'], ssim_395=baseline_395['input_ssim'])
write_json(dict(protocol=protocol, input_baseline=input_baseline, methods=summary), root / 'summary.json')
with (root / 'summary.csv').open('w', newline='') as handle:
    writer = csv.DictWriter(handle, fieldnames=summary[0])
    writer.writeheader()
    writer.writerows(summary)

comparisons = {}
for first, second in [('ddim50', 'ddim1000'), ('distill', 'ddim50'), ('distill', 'gt'), ('ddim1000', 'ddpm1000')]:
    value = {}
    keys = sorted(per_image[first])
    indices = np.random.default_rng(247).integers(0, len(keys), (10000, len(keys)))
    for metric in ['generate_psnr', 'generate_ssim']:
        difference = np.array([float(per_image[first][k][metric])-float(per_image[second][k][metric]) for k in keys])
        value[metric] = dict(mean=float(difference.mean()), first_wins=int((difference > 0).sum()),
                             percentile_bootstrap_95=np.quantile(difference[indices].mean(1), [.025, .975]).tolist())
    comparisons[first + '_minus_' + second] = value
write_json(comparisons, root / 'paired_comparisons.json')

font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 13)
columns = [('Input', 'reference/input'), ('DDPM1000', 'ddpm1000/generate'),
           ('DDIM1000', 'ddim1000/generate'), ('DDIM50', 'ddim50/generate'),
           ('Distilled 50k', 'distill/generate'), ('GT-only 50k', 'gt/generate'), ('Reference', 'reference/gt')]
def contact_sheet(names, filename):
    width, height = 140, 158
    sheet = Image.new('RGB', (len(columns) * width, 28 + len(names) * height), 'white')
    draw = ImageDraw.Draw(sheet)
    for col, (label, directory) in enumerate(columns):
        draw.text((col*width+3, 5), label, fill='black', font=font)
        for row, name in enumerate(names):
            with Image.open(root / directory / name) as im:
                tile = im.convert('RGB').resize((128, 128), Image.Resampling.NEAREST)
            y = 28 + row * height
            sheet.paste(tile, (col*width+3, y))
            label = name
            if col in (1, 2, 3, 4, 5):
                label += ' %.2f' % float(per_image[methods[col-1]][name]['generate_psnr'])
            draw.text((col*width+3, y+130), label, fill='black', font=font)
    sheet.save(root / filename)

keys = sorted(per_image['distill'])
fixed = sorted(keys, key=lambda k: hashlib.sha256(('247:'+k).encode()).digest())[:6]
worst = sorted(keys, key=lambda k: float(per_image['distill'][k]['generate_psnr']))[:6]
contact_sheet(fixed, 'comparison_fixed.png')
contact_sheet(worst, 'comparison_worst_distill.png')
lines = ['Matched 400-image LSUI test, 64px center crop, seed 247, batch 4.',
         f"Unenhanced input baseline: {input_baseline['psnr']:.4f} dB PSNR, {input_baseline['ssim']:.6f} SSIM.", '',
         '| Method | PSNR | SSIM | Mean MSE | PSNR (395) | SSIM (395) | Forward ms/image | Pipeline ms/image | Peak allocated MiB |',
         '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
for r in summary:
    lines.append(f"| {r['method']} | {r['psnr']:.4f} | {r['ssim']:.6f} | {r['mean_mse']:.7f} | {r['psnr_395']:.4f} | {r['ssim_395']:.6f} | {r['forward_ms']:.3f} | {r['pipeline_ms']:.3f} | {r['peak_allocated_mib']:.1f} |")
lines += ['', '| Method | PSNR 10th percentile | Median PSNR | Minimum PSNR | Images below 20 dB |',
          '| --- | ---: | ---: | ---: | ---: |']
for r in summary:
    lines.append(f"| {r['method']} | {r['psnr_p10']:.3f} | {r['psnr_median']:.3f} | {r['psnr_min']:.3f} | {r['below_20db']} |")
lines += ['', 'PSNR averages per-image dB scores. Mean MSE averages squared RGB errors in [0,1]. Their rankings can differ when methods have different hard failures.',
          'The students have the same architecture and operation count. Small measured timing differences between them should be treated as run variability.',
          'Student checkpoints are the fixed 50000-step EMA weights selected from validation.',
          'All arms share the same keyed Gaussian initial noise. DDPM uses the original p_sample_loop with separately seeded transition noise. Its initial Gaussian noise differs from the historical script uniform-noise convention.',
          'Pipeline time covers input decode, keyed noise, transfers, forward, PNG encoding and writes. Model loading, warmup, reference export, progress saves and metric computation are excluded.',
          'The shared RTX 4090 runs arms sequentially. Other server workloads can affect timing. GPU identity, hashes, full-state progress, per-image scores and warmup configuration are retained.',
          '395-image scores exclude the five previously audited similar samples listed in protocol.json. Paired bootstrap intervals describe images from this fixed run, without independent training seeds.',
          '', '![Fixed hash-selected examples](comparison_fixed.png)', '', '![Lowest student PSNR examples](comparison_worst_distill.png)']
(root / 'report.md').write_text('\n'.join(lines)+'\n')
print('\n'.join(lines[:10]), flush=True)
