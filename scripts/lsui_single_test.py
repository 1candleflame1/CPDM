"""Matched, resumable LSUI test inference with frozen 50k student checkpoints."""
import argparse
import gc
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import torch
from torch.utils.data import Subset

from scripts.image_single_step import loader, write_json
from guided_diffusion.single_step import (
    STUDENT_FORMAT, PairedImages, atomic_save, build_cpdm, cpdm_defaults,
    file_sha256, load_teacher_weights, pack_condition, save_rgb,
    student_forward, teacher_sample,
)

METHODS = ('distill', 'gt', 'ddim50', 'ddim1000', 'ddpm1000')


def prepare(root, paired, config, seed, limit):
    checkpoints = {
        'teacher': 'output/ema_0.9999_0600000.pt',
        'distill': 'output/lsui_single_v1/distill/ema_50000.pt',
        'gt': 'output/lsui_single_v1/gt/ema_50000.pt',
    }
    protocol = dict(
        format='lsui-matched-test-v1', seed=seed, images=len(paired), limit=limit,
        physical_gpu=os.environ.get('CUDA_VISIBLE_DEVICES'),
        gpu_identity=subprocess.check_output([
            'nvidia-smi', '-i', os.environ['CUDA_VISIBLE_DEVICES'],
            '--query-gpu=uuid,name,driver_version', '--format=csv,noheader'
        ], text=True).strip(),
        torch_version=torch.__version__, cuda_version=torch.version.cuda,
        cudnn_deterministic=True,
        code_sha256={name: file_sha256(name) for name in (
            'scripts/lsui_single_test.py', 'scripts/lsui_single_scores.py',
            'guided_diffusion/single_step.py', 'guided_diffusion/gaussian_diffusion.py',
            'guided_diffusion/unet.py', 'guided_diffusion/image_datasets.py')},
        data_signature=paired.signature(), model_config=config,
        checkpoints={k: dict(path=v, sha256=file_sha256(v)) for k, v in checkpoints.items()},
        batch_size=4, noise='keyed CPU standard Gaussian, variant=0',
        preprocessing='resize short side then center crop to 64; RGB [-1,1]',
        ddpm='original p_sample_loop, fixed Gaussian initial noise and seeded transition noise',
        exclusion_names=['1973.png', '1994.png', '2046.png', '3051.png', '3082.png'],
    )
    root.mkdir(parents=True, exist_ok=True)
    manifest = root / 'protocol.json'
    if manifest.exists():
        if json.loads(manifest.read_text()) != protocol:
            raise ValueError('Protocol/checkpoint/data mismatch with existing test run')
    elif any(root.iterdir()):
        raise ValueError('Existing directory has no matching protocol')
    else:
        write_json(protocol, manifest)
    common = root / 'reference'
    marker = common / 'complete.json'
    if not marker.exists():
        for i in range(len(paired)):
            sample = paired[i]
            name = Path(sample['key'] + '.png')
            save_rgb(sample['input'], common / 'input' / name)
            save_rgb(sample['reference'], common / 'gt' / name)
        write_json(dict(images=len(paired)), marker)
    return protocol


def evaluate(args):
    root = Path(args.output_dir)
    config = cpdm_defaults()
    paired = PairedImages('data/LSUI/test/input', 'data/LSUI/test/GT', 64, args.seed, args.limit)
    if not args.limit and len(paired) != 400:
        raise ValueError('Expected audited 400-image test split')
    protocol = prepare(root, paired, config, args.seed, args.limit)
    # Reference export is outside the timed path. Inference loads only inputs.
    dataset = PairedImages('data/LSUI/test/input', None, 64, args.seed, args.limit)
    output = root / args.method
    output.mkdir(exist_ok=True)
    for side in ('input', 'gt'):
        link = output / side
        if not link.exists():
            link.symlink_to((root / 'reference' / side).resolve(), target_is_directory=True)
        if link.resolve() != (root / 'reference' / side).resolve():
            raise ValueError('Wrong reference directory')
    completed = output / 'sampling.json'
    if completed.exists():
        result = json.loads(completed.read_text())
        if result['images'] != len(dataset) or result['warmup_batches'] != args.warmup:
            raise ValueError('Completed run metadata mismatch')
        print('Inference already complete: ' + args.method, flush=True)
        score(output, args.limit)
        return
    device = torch.device('cuda:0')
    model, diffusion = build_cpdm(config)
    if args.method in ('distill', 'gt'):
        checkpoint = torch.load(protocol['checkpoints'][args.method]['path'], map_location='cpu')
        if (checkpoint.get('format') != STUDENT_FORMAT or checkpoint['step'] != 50000
                or checkpoint['model_config'] != config
                or checkpoint['teacher_sha256'] != protocol['checkpoints']['teacher']['sha256']):
            raise ValueError('Student checkpoint metadata mismatch')
        model.load_state_dict(checkpoint['model'], strict=True)
        del checkpoint
        nfe = 1
    else:
        load_teacher_weights(model, protocol['checkpoints']['teacher']['path'])
        nfe = int(args.method[4:])
    model.to(device).eval().requires_grad_(False)
    gc.collect()

    @torch.no_grad()
    def predict(underwater, noise):
        if args.method in ('distill', 'gt'):
            return student_forward(model, underwater, noise, config)
        if args.method == 'ddpm1000':
            return diffusion.p_sample_loop(
                model, (len(underwater), 9, 64, 64),
                noise=pack_condition(noise, underwater), device=device,
                clip_denoised=True, progress=False,
            )
        return teacher_sample(model, diffusion, underwater, noise, nfe)

    progress_file = output / 'progress.pt'
    state = dict(count=0, forward_seconds=0., pipeline_seconds=0., peak_cuda_allocated_bytes=0,
                 method=args.method, warmup_batches=args.warmup)
    if progress_file.exists():
        state = torch.load(progress_file, map_location='cpu')
        if state['method'] != args.method or state['warmup_batches'] != args.warmup:
            raise ValueError('Progress metadata mismatch')
    batch_args = argparse.Namespace(num_workers=0, seed=args.seed, batch_size=4)
    if state['count'] < len(dataset):
        warm = next(iter(loader(Subset(dataset, [0, 1, 2, 3][:len(dataset)]), batch_args)))
        underwater, noise = warm['input'].to(device), warm['noise'].to(device)
        for _ in range(args.warmup):
            predict(underwater, noise)
        torch.cuda.synchronize(device)
        del warm, underwater, noise
        torch.cuda.reset_peak_memory_stats(device)
        # Warmup must not alter DDPM transition noise or replayed batches.
        if 'cuda_rng' in state:
            torch.set_rng_state(state['torch_rng'])
            torch.cuda.set_rng_state(state['cuda_rng'], device)
        else:
            torch.manual_seed(args.seed)
            torch.cuda.manual_seed(args.seed)
        remaining = Subset(dataset, range(state['count'], len(dataset)))
        iterator = iter(loader(remaining, batch_args))
        while state['count'] < len(dataset):
            torch.cuda.synchronize(device)
            batch_start = time.perf_counter()
            batch = next(iterator)
            underwater, noise = batch['input'].to(device), batch['noise'].to(device)
            torch.cuda.synchronize(device)
            started = time.perf_counter()
            prediction = predict(underwater, noise)
            torch.cuda.synchronize(device)
            forward = time.perf_counter() - started
            if not torch.isfinite(prediction).all():
                raise FloatingPointError('Nonfinite output')
            for index, key in enumerate(batch['key']):
                save_rgb(prediction[index], output / 'generate' / (key + '.png'))
            pipeline = time.perf_counter() - batch_start
            state['count'] += len(batch['key'])
            state['forward_seconds'] += forward
            state['pipeline_seconds'] += pipeline
            state['peak_cuda_allocated_bytes'] = max(
                state['peak_cuda_allocated_bytes'], torch.cuda.max_memory_allocated(device))
            state['torch_rng'] = torch.get_rng_state()
            state['cuda_rng'] = torch.cuda.get_rng_state(device)
            atomic_save(state, progress_file)
            print(f"{args.method}: {state['count']}/{len(dataset)}; forward={forward:.3f}s; batch={pipeline:.3f}s", flush=True)
            del batch, underwater, noise, prediction
    expected = {key + '.png' for key in dataset.keys}
    if {p.relative_to(output / 'generate').as_posix() for p in (output / 'generate').rglob('*.png')} != expected:
        raise ValueError('Generated output keys mismatch')
    result = {k: v for k, v in state.items() if k not in ('cuda_rng', 'torch_rng')}
    result.update(images=len(dataset), nfe_per_image=nfe, seed=args.seed, batch_size=4,
                  image_size=64, gpu=torch.cuda.get_device_name(device),
                  cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
                  ms_per_image=1000 * state['forward_seconds'] / len(dataset),
                  pipeline_ms_per_image=1000 * state['pipeline_seconds'] / len(dataset),
                  timing_scope='forward excludes input/output and transfers; pipeline includes input decode, noise generation, transfers, forward, output PNG encoding/writing; excludes model loading, warmup, reference export, progress saves and scoring',
                  ddpm_initial_noise='standard Gaussian; differs from original sample.sh uniform initialization')
    write_json(result, completed)
    score(output, args.limit)


def score(output, limit):
    cmd = [sys.executable, 'scripts/lsui_single_scores.py', str(output)]
    if not limit:
        cmd.append('test')
    subprocess.run(cmd, check=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--method', choices=METHODS, required=True)
    parser.add_argument('--output_dir', default='output/lsui_single_test_v1')
    parser.add_argument('--limit', type=int, default=0, help='Only for separate smoke directories')
    parser.add_argument('--seed', type=int, default=247)
    parser.add_argument('--warmup', type=int, default=2)
    args = parser.parse_args()
    if args.warmup < 0:
        raise ValueError('warmup must be nonnegative')
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    evaluate(args)
