"""Cache a CPDM teacher, distill an x0 student, or run one-call enhancement."""

import argparse
import copy
import json
import math
import os
from pathlib import Path
import signal
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from guided_diffusion.image_datasets import _ignore_sigint_in_worker
from guided_diffusion.script_util import add_dict_to_argparser, args_to_dict
from guided_diffusion.single_step import (
    CACHE_FORMAT, STUDENT_FORMAT, PairedImages, StepBatchSampler, TeacherCache,
    atomic_save, build_cpdm, cpdm_defaults, distillation_losses, file_sha256,
    load_teacher_weights, save_rgb, student_forward, teacher_sample, validate_config,
)


DEFAULT_TEACHER = "./output/ema_0.9999_0600000.pt"


def parser():
    root = argparse.ArgumentParser(description=__doc__)
    commands = root.add_subparsers(dest="command", required=True)
    for command in ("cache", "train", "sample"):
        sub = commands.add_parser(command)
        sub.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:N")
        sub.add_argument("--threads", type=int, default=1)
        sub.add_argument("--num_workers", type=int, default=0)
        sub.add_argument("--batch_size", type=int, default=4)
        sub.add_argument("--seed", type=int, default=247)
        sub.add_argument("--num_samples", type=int, default=0, help="0 uses all images")
        sub.add_argument("--data_dir", default="")
        sub.add_argument("--data_gt_dir", default="")
        sub.add_argument("--output_dir", default={
            "cache": "./output/teacher_cache_lsui64",
            "train": "./output/single_step",
            "sample": "./output/single_step_eval",
        }[command])
        sub.add_argument("--teacher_steps", type=int, default=50)
        # For sample, these flags apply only to a raw teacher; student model
        # configuration and its x0 parameterization come from its checkpoint.
        add_dict_to_argparser(sub, cpdm_defaults())
        if command != "sample":
            sub.add_argument("--teacher_checkpoint", default=DEFAULT_TEACHER)
        if command == "train":
            sub.add_argument("--teacher_cache", default="")
            sub.add_argument("--resume_checkpoint", default="")
            sub.add_argument("--train_steps", type=int, default=50000,
                             help="Total optimizer steps, including resumed steps")
            sub.add_argument("--microbatch", type=int, default=1)
            sub.add_argument("--lr", type=float, default=1e-5)
            sub.add_argument("--weight_decay", type=float, default=0.0)
            sub.add_argument("--ema_rate", type=float, default=0.999)
            sub.add_argument("--grad_clip", type=float, default=1.0)
            sub.add_argument("--lambda_distill", type=float, default=1.0)
            sub.add_argument("--lambda_reference", type=float, default=1.0)
            sub.add_argument("--lambda_ssim", type=float, default=0.1)
            sub.add_argument("--gradient_checkpointing", action="store_true")
            sub.add_argument("--save_interval", type=int, default=5000)
            sub.add_argument("--log_interval", type=int, default=10)
        if command == "sample":
            source = sub.add_mutually_exclusive_group(required=True)
            source.add_argument("--checkpoint", help="Distilled x0 student checkpoint")
            source.add_argument("--teacher_checkpoint", help="Raw epsilon CPDM for baselines")
            sub.add_argument("--raw_weights", action="store_true",
                             help="Use raw rather than EMA weights from a resume checkpoint")
            sub.add_argument("--warmup", type=int, default=2)
    return root


def runtime(args):
    if args.threads < 1 or args.batch_size < 1 or args.num_workers < 0:
        raise ValueError("threads and batch_size must be positive; num_workers must be nonnegative.")
    if any(int(os.environ.get(key, "1")) > 1 for key in (
        "WORLD_SIZE", "OMPI_COMM_WORLD_SIZE", "PMI_SIZE"
    )):
        raise ValueError("This first adapter is single-process; do not launch it with torchrun/mpirun.")
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed % (2 ** 32))
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu")
                          if args.device == "auto" else args.device)
    if device.type not in ("cuda", "cpu"):
        raise ValueError("This adapter supports CPU and CUDA devices.")
    if device.type == "cuda":
        if device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        torch.cuda.set_device(device)
    print(f"device={device}; command={args.command}", flush=True)
    return device


def model_config(args):
    config = args_to_dict(args, cpdm_defaults().keys())
    validate_config(config)
    return config


def paired_data(args, config, require_reference=True):
    if not args.data_dir or (require_reference and not args.data_gt_dir):
        raise ValueError("--data_dir and --data_gt_dir are required for paired training/cache generation.")
    return PairedImages(args.data_dir, args.data_gt_dir or None,
                        config["image_size"], args.seed, args.num_samples)


def loader(dataset, args, batch_sampler=None):
    kwargs = dict(num_workers=args.num_workers, worker_init_fn=_ignore_sigint_in_worker,
                  generator=torch.Generator().manual_seed(args.seed))
    if batch_sampler is not None:
        kwargs["batch_sampler"] = batch_sampler
    else:
        kwargs.update(batch_size=args.batch_size, shuffle=False, drop_last=False)
    return DataLoader(dataset, **kwargs)


def empty_output(directory):
    directory = Path(directory)
    if directory.exists() and any(directory.iterdir()):
        raise ValueError(f"Choose an empty output directory to avoid mixing results: {directory}")
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def write_json(value, filename):
    filename = Path(filename)
    temporary = filename.with_name(filename.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    os.replace(temporary, filename)


def cache_teacher(args, device):
    config = model_config(args)
    dataset = paired_data(args, config)
    if not 1 <= args.teacher_steps <= config["diffusion_steps"]:
        raise ValueError("Invalid teacher_steps.")
    teacher_sha = file_sha256(args.teacher_checkpoint)
    model, diffusion = build_cpdm(config)
    load_teacher_weights(model, args.teacher_checkpoint)
    model.to(device).eval().requires_grad_(False)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    progress = output / "cache_config.json"
    settings = dict(format=CACHE_FORMAT, model_config=config, seed=args.seed,
                    teacher_steps=args.teacher_steps, teacher_sha256=teacher_sha,
                    source_signature=dataset.signature(), count=len(dataset))
    if progress.exists():
        if json.loads(progress.read_text()) != settings:
            raise ValueError("Incomplete cache belongs to a different run.")
    elif any(output.iterdir()):
        raise ValueError("Choose an empty cache directory or a matching resumable cache.")
    else:
        write_json(settings, progress)
    records = []
    for index, key in enumerate(dataset.keys):
        filename = f"{index:07d}.pt"
        if not (output / filename).is_file():
            break
        records.append(dict(key=key, file=filename))
    remaining = torch.utils.data.Subset(dataset, range(len(records), len(dataset)))
    print(f"resume_cached={len(records)}/{len(dataset)}", flush=True)
    for batch in loader(remaining, args):
        target = teacher_sample(model, diffusion, batch["input"].to(device),
                                batch["noise"].to(device), args.teacher_steps).cpu()
        for index, key in enumerate(batch["key"]):
            # Stable integer names avoid filesystem restrictions on dataset keys.
            filename = f"{len(records):07d}.pt"
            record = {field: batch[field][index].clone() for field in ("input", "reference", "noise")}
            record.update(key=key, teacher=target[index].clone())
            atomic_save(record, output / filename)
            records.append(dict(key=key, file=filename))
        print(f"cached={len(records)}/{len(dataset)}; teacher_nfe={args.teacher_steps}", flush=True)
    # The final manifest marks a complete cache. An interrupted cache cannot be
    # mistaken for a complete dataset or mixed with a different noise convention.
    write_json(dict(format=CACHE_FORMAT, model_config=config,
                    teacher_checkpoint=str(Path(args.teacher_checkpoint).resolve()),
                    teacher_sha256=teacher_sha, teacher_steps=args.teacher_steps,
                    start_timestep=config["diffusion_steps"] - 1,
                    sampler="conditional DDIM eta=0; inclusive uniform timesteps",
                    noise="CPU keyed standard normal; exact z stored with each target",
                    seed=args.seed, source_signature=dataset.signature(), records=records),
               output / "manifest.json")
    print(f"complete_cache={output.resolve()}; records={len(records)}", flush=True)


def train_student(args, device):
    config = model_config(args)
    for name in ("train_steps", "microbatch", "save_interval", "log_interval"):
        if getattr(args, name) < 1:
            raise ValueError(f"{name} must be positive.")
    if not (0 <= args.ema_rate < 1) or not math.isfinite(args.lr) or args.lr <= 0:
        raise ValueError("Require 0 <= ema_rate < 1 and a positive finite lr.")
    if not math.isfinite(args.grad_clip) or args.grad_clip <= 0:
        raise ValueError("grad_clip must be positive and finite.")
    if not math.isfinite(args.weight_decay) or args.weight_decay < 0:
        raise ValueError("weight_decay must be nonnegative and finite.")
    # Validate the objective before constructing the large CPDM networks.
    weights = (args.lambda_distill, args.lambda_reference, args.lambda_ssim)
    if any(not math.isfinite(w) or w < 0 for w in weights) or sum(weights) <= 0:
        raise ValueError("Loss weights must be finite, nonnegative, and not all zero.")
    if not 1 <= args.teacher_steps <= config["diffusion_steps"]:
        raise ValueError("Invalid teacher_steps.")
    output = Path(args.output_dir)
    if output.exists() and any(output.iterdir()) and not args.resume_checkpoint:
        raise ValueError("Training output is not empty; use --resume_checkpoint or a new directory.")
    dataset = TeacherCache(args.teacher_cache) if args.teacher_cache else paired_data(args, config)
    if args.teacher_cache:
        if args.num_samples or args.data_dir or args.data_gt_dir:
            raise ValueError("Cached training uses its complete snapshot; omit data_dir/data_gt_dir/num_samples.")
        manifest = dataset.manifest
        if manifest["model_config"] != config or manifest["seed"] != args.seed:
            raise ValueError("Model configuration or seed disagrees with the teacher cache.")
        if args.lambda_distill and manifest["teacher_steps"] != args.teacher_steps:
            raise ValueError("teacher_steps disagrees with the teacher cache.")
    teacher_sha = file_sha256(args.teacher_checkpoint)
    if args.teacher_cache and dataset.manifest["teacher_sha256"] != teacher_sha:
        raise ValueError("Student initialization checkpoint differs from the cached teacher.")
    training = {key: getattr(args, key) for key in (
        "seed", "batch_size", "microbatch", "lr", "weight_decay", "ema_rate", "grad_clip",
        "lambda_distill", "lambda_reference", "lambda_ssim", "teacher_steps",
        "gradient_checkpointing",
    )}
    signature = dataset.signature()
    resume = torch.load(args.resume_checkpoint, map_location="cpu") if args.resume_checkpoint else None
    if resume:
        if resume.get("format") != STUDENT_FORMAT or "optimizer" not in resume:
            raise ValueError("Resume requires student_latest.pt, including optimizer and EMA state.")
        for key, expected in (("model_config", config), ("training", training),
                              ("data_signature", signature), ("teacher_sha256", teacher_sha)):
            if resume[key] != expected:
                raise ValueError(f"Resume configuration mismatch: {key}")
    step = resume["step"] if resume else 0
    if step >= args.train_steps:
        print(f"Checkpoint already completed {step} steps (train_steps={args.train_steps}).")
        return
    student, diffusion = build_cpdm(config, args.gradient_checkpointing)
    if resume:
        student.load_state_dict(resume["model"], strict=True)
    else:
        # Reuse the full backbone/compensation weights. Its former epsilon head
        # is now optimized against x0 targets; there is no epsilon loss here.
        load_teacher_weights(student, args.teacher_checkpoint)
    student.to(device).train()
    teacher = None
    if args.lambda_distill and not args.teacher_cache:
        teacher = copy.deepcopy(student).eval().requires_grad_(False)
        # On resume the student no longer predicts epsilon: reload the original
        # teacher, never use a resumed student's weights for target generation.
        if resume:
            load_teacher_weights(teacher, args.teacher_checkpoint)
    optimizer = torch.optim.AdamW(student.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    ema = {key: value.detach().clone() for key, value in student.state_dict().items()}
    if resume:
        optimizer.load_state_dict(resume["optimizer"])
        for key, value in resume["ema"].items():
            ema[key].copy_(value)
        torch.set_rng_state(resume["torch_rng"])
        if device.type == "cuda" and resume.get("cuda_rng"):
            if len(resume["cuda_rng"]) == torch.cuda.device_count():
                torch.cuda.set_rng_state_all(resume["cuda_rng"])
    del resume
    output.mkdir(parents=True, exist_ok=True)
    metadata = dict(format=STUDENT_FORMAT, prediction_type="x_start",
                    model_config=config, start_timestep=config["diffusion_steps"] - 1,
                    teacher_sha256=teacher_sha, training=training,
                    data_signature=signature, training_pairs=len(dataset),
                    target_source="cached" if args.teacher_cache else "online",
                    noise="keyed standard normal; same z for student and teacher")
    write_json(dict(metadata=metadata, arguments=vars(args)), output / "config.json")
    stopped = [False]
    last_saved_step = None
    stop_signals = (signal.SIGINT, signal.SIGTERM)
    previous_handlers = {sig: signal.getsignal(sig) for sig in stop_signals}

    def request_stop(signum, frame):
        if stopped[0]:
            raise KeyboardInterrupt
        stopped[0] = True
        print("Stopping after the current optimizer step, then saving...", flush=True)

    def save():
        nonlocal last_saved_step
        # Keep one complete resume state and one smaller EMA deployment file.
        atomic_save(dict(metadata, step=step, model=student.state_dict(), ema=ema,
                         optimizer=optimizer.state_dict(), torch_rng=torch.get_rng_state(),
                         cuda_rng=torch.cuda.get_rng_state_all() if device.type == "cuda" else []),
                    output / "student_latest.pt")
        atomic_save(dict(metadata, step=step, model=ema, weights="ema"), output / "student.pt")
        last_saved_step = step
        print(f"saved_step={step}; checkpoint={output / 'student.pt'}", flush=True)

    batches = loader(dataset, args, StepBatchSampler(len(dataset), args.batch_size,
                                                     step, args.train_steps, args.seed))
    for sig in stop_signals:
        signal.signal(sig, request_stop)
    try:
        for batch in batches:
            if stopped[0]:
                break
            started = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            size = batch["input"].shape[0]
            totals = dict(loss=0.0, distill_l1=0.0, reference_l1=0.0, ssim=0.0)
            for begin in range(0, size, args.microbatch):
                end = min(begin + args.microbatch, size)
                underwater = batch["input"][begin:end].to(device)
                reference = batch["reference"][begin:end].to(device)
                noise = batch["noise"][begin:end].to(device)
                target = None
                if args.lambda_distill:
                    target = (batch["teacher"][begin:end].to(device) if args.teacher_cache else
                              teacher_sample(teacher, diffusion, underwater, noise, args.teacher_steps))
                prediction = student_forward(student, underwater, noise, config)
                losses = distillation_losses(prediction, reference, target, *weights)
                if not torch.isfinite(losses["loss"]):
                    raise FloatingPointError(f"Nonfinite loss at optimizer step {step}")
                fraction = (end - begin) / size
                (losses["loss"] * fraction).backward()
                for key in totals:
                    totals[key] += float(losses[key].detach()) * fraction
            torch.nn.utils.clip_grad_norm_(student.parameters(), args.grad_clip, error_if_nonfinite=True)
            optimizer.step()
            with torch.no_grad():
                for key, value in student.state_dict().items():
                    ema[key].mul_(args.ema_rate).add_(value, alpha=1 - args.ema_rate)
            step += 1
            if step == 1 or step % args.log_interval == 0 or stopped[0]:
                record = dict(step=step, **totals, seconds=time.perf_counter() - started)
                with (output / "train_log.jsonl").open("a") as log:
                    log.write(json.dumps(record) + "\n")
                print(json.dumps(record), flush=True)
            if stopped[0] or step == 1 or step % args.save_interval == 0:
                save()
            if stopped[0]:
                break
        if last_saved_step != step:
            save()
    finally:
        for sig, handler in previous_handlers.items():
            signal.signal(sig, handler)


def sample_images(args, device):
    if args.warmup < 0:
        raise ValueError("warmup must be nonnegative.")
    if args.checkpoint:
        checkpoint = torch.load(args.checkpoint, map_location="cpu")
        if checkpoint.get("format") != STUDENT_FORMAT or checkpoint.get("prediction_type") != "x_start":
            raise ValueError("Expected a distilled x0 checkpoint; raw CPDM weights are epsilon predictors.")
        config = checkpoint["model_config"]
        model, diffusion = build_cpdm(config)
        use_ema = "ema" in checkpoint and not args.raw_weights
        model.load_state_dict(checkpoint["ema"] if use_ema else checkpoint["model"], strict=True)
        del checkpoint
        nfe, mode = 1, "student_x0"
    else:
        config = model_config(args)
        if not 1 <= args.teacher_steps <= config["diffusion_steps"]:
            raise ValueError("Invalid teacher_steps.")
        model, diffusion = build_cpdm(config)
        load_teacher_weights(model, args.teacher_checkpoint)
        nfe, mode = args.teacher_steps, "teacher_ddim"
    model.to(device).eval().requires_grad_(False)
    dataset = paired_data(args, config, require_reference=False)
    output = empty_output(args.output_dir)
    latencies, count = [], 0

    def synchronize():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    @torch.no_grad()
    def predict(underwater, noise):
        if mode == "student_x0":
            return student_forward(model, underwater, noise, config)
        return teacher_sample(model, diffusion, underwater, noise, args.teacher_steps)

    for batch in loader(dataset, args):
        underwater, noise = batch["input"].to(device), batch["noise"].to(device)
        if not count:
            for _ in range(args.warmup):
                predict(underwater, noise)
            synchronize()
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
        synchronize()
        started = time.perf_counter()
        prediction = predict(underwater, noise)
        synchronize()
        latencies.append(time.perf_counter() - started)
        if not torch.isfinite(prediction).all():
            raise FloatingPointError("Nonfinite enhancement output.")
        for index, key in enumerate(batch["key"]):
            filename = Path(key + ".png")
            save_rgb(prediction[index], output / "generate" / filename)
            save_rgb(batch["input"][index], output / "input" / filename)
            if "reference" in batch:
                save_rgb(batch["reference"][index], output / "gt" / filename)
        count += len(batch["key"])
        print(f"generated={count}/{len(dataset)}; nfe={nfe}", flush=True)
    result = dict(mode=mode, images=count, nfe_per_image=nfe, seed=args.seed,
                  device=str(device), batch_size=args.batch_size,
                  image_size=config["image_size"], warmup_batches=args.warmup,
                  forward_seconds=sum(latencies), ms_per_image=1000 * sum(latencies) / count,
                  peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(device)
                  if device.type == "cuda" else None,
                  timing_scope="forward only; excludes loading, CPU/CUDA transfers, PNG I/O and warmup")
    write_json(result, output / "sampling.json")
    print(json.dumps(result, indent=2), flush=True)


def main():
    args = parser().parse_args()
    device = runtime(args)
    {"cache": cache_teacher, "train": train_student, "sample": sample_images}[args.command](args, device)


if __name__ == "__main__":
    main()
