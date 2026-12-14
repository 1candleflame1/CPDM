"""Single-step x0 students and deterministic, conditional CPDM teachers.

The original diffusion training and sampling APIs are deliberately independent
of this module. A student's RGB output is x0, never an epsilon prediction.
"""

import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, Sampler

from .image_datasets import center_crop_arr
from .script_util import create_model_and_diffusion, model_and_diffusion_defaults


STUDENT_FORMAT = "cpdm-single-step-x0-v1"
CACHE_FORMAT = "cpdm-teacher-cache-v1"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def cpdm_defaults():
    config = model_and_diffusion_defaults()
    config.update(num_res_blocks=3, noise_schedule="cosine")
    return config


def validate_config(config):
    # These are the channel widths and encoder positions hard-coded in CPDM's
    # four content-compensation projections. Keep its pretrained architecture.
    required = dict(image_size=64, num_channels=128, num_res_blocks=3,
                    learn_sigma=False, class_cond=False, use_fp16=False,
                    predict_xstart=False, use_kl=False, resblock_updown=False)
    for key, value in required.items():
        if config[key] != value:
            raise ValueError(f"This CPDM adapter requires {key}={value!r}.")
    if config["channel_mult"] not in ("", "1,2,3,4"):
        raise ValueError("CPDM's compensation branch requires channel_mult=1,2,3,4.")
    if config["timestep_respacing"]:
        raise ValueError("Keep the original noise schedule; use --teacher_steps to subsample it.")
    if config["diffusion_steps"] < 2:
        raise ValueError("diffusion_steps is the original schedule length, not the student NFE.")


def build_cpdm(config, gradient_checkpointing=False):
    validate_config(config)
    config = dict(config, use_checkpoint=gradient_checkpointing)
    return create_model_and_diffusion(**config)


def load_teacher_weights(model, filename):
    state = torch.load(filename, map_location="cpu")
    if state.get("format") == STUDENT_FORMAT:
        raise ValueError("An x0 student checkpoint cannot be used as an epsilon teacher.")
    model.load_state_dict(state, strict=True)


def pack_condition(state, underwater):
    if state.shape != underwater.shape or state.ndim != 4 or state.shape[1] != 3:
        raise ValueError("Expected matching NCHW RGB state and underwater tensors.")
    return torch.cat((state, underwater, underwater - state), dim=1)


def student_forward(model, underwater, noise, config):
    """Exactly one U-Net call, returning raw x0 (no epsilon conversion)."""
    timestep = config["diffusion_steps"] - 1
    t = torch.full((underwater.shape[0],), timestep, device=underwater.device,
                   dtype=torch.long)
    if config["rescale_timesteps"]:
        t = t.float() * (1000.0 / config["diffusion_steps"])
    prediction = model(pack_condition(noise, underwater), t)
    if prediction.shape != underwater.shape:
        raise ValueError("The student must output exactly three x0 channels.")
    return prediction


@torch.no_grad()
def teacher_sample(model, diffusion, underwater, noise, steps=50):
    """DDIM eta=0 on original timesteps, rebuilding all 9 channels per call.

    Unlike CPDM's original DDIM loop, the evolving state always has three
    channels. Its two conditioning groups are reconstructed before each call.
    Both the 50-step teacher and the 1-NFE baseline start at the last timestep.
    """
    if not 1 <= steps <= diffusion.num_timesteps:
        raise ValueError("teacher_steps must be between 1 and diffusion_steps.")
    timesteps = (np.rint(np.linspace(0, diffusion.num_timesteps - 1, steps))
                 .astype(int).tolist()) if steps > 1 else [diffusion.num_timesteps - 1]
    state = noise.clone()
    for index in range(len(timesteps) - 1, -1, -1):
        timestep = timesteps[index]
        t = torch.full((state.shape[0],), timestep, device=state.device,
                       dtype=torch.long)
        out = diffusion.p_mean_variance(
            model, pack_condition(state, underwater), t, clip_denoised=True
        )
        x0 = out["pred_xstart"]
        if index == 0:
            return x0
        alpha = float(diffusion.alphas_cumprod[timestep])
        previous_alpha = float(diffusion.alphas_cumprod[timesteps[index - 1]])
        # Recompute epsilon from clipped x0, as in the standard DDIM update.
        epsilon = (state - math.sqrt(alpha) * x0) / math.sqrt(1.0 - alpha)
        state = math.sqrt(previous_alpha) * x0 + math.sqrt(1.0 - previous_alpha) * epsilon


def ssim_loss(prediction, reference):
    """Differentiable RGB SSIM: [0,1] units, 11x11 Gaussian, valid windows."""
    if prediction.shape != reference.shape or min(prediction.shape[-2:]) < 11:
        raise ValueError("SSIM requires matching RGB images at least 11x11.")
    # Do not clamp the training output: clipping would kill out-of-range grads.
    x, y = (prediction.float() + 1) / 2, (reference.float() + 1) / 2
    coordinate = torch.arange(11, device=x.device, dtype=x.dtype) - 5
    gaussian = torch.exp(-coordinate.square() / (2 * 1.5 ** 2))
    gaussian = gaussian / gaussian.sum()
    kernel = (gaussian[:, None] * gaussian[None, :]).expand(x.shape[1], 1, 11, 11)

    def average(value):
        return F.conv2d(value, kernel, groups=x.shape[1])

    mu_x, mu_y = average(x), average(y)
    var_x = (average(x * x) - mu_x.square()).clamp_min(0)
    var_y = (average(y * y) - mu_y.square()).clamp_min(0)
    covariance = average(x * y) - mu_x * mu_y
    score = ((2 * mu_x * mu_y + 0.01 ** 2) * (2 * covariance + 0.03 ** 2)) / (
        (mu_x.square() + mu_y.square() + 0.01 ** 2) * (var_x + var_y + 0.03 ** 2)
    )
    return 1 - score.mean()


def distillation_losses(prediction, reference, teacher, lambda_distill=1.0,
                        lambda_reference=1.0, lambda_ssim=0.1):
    weights = (lambda_distill, lambda_reference, lambda_ssim)
    if any(not math.isfinite(w) or w < 0 for w in weights) or sum(weights) <= 0:
        raise ValueError("Loss weights must be finite, nonnegative, and not all zero.")
    zero = prediction.new_zeros(())
    if lambda_distill and teacher is None:
        raise ValueError("A teacher target is required when lambda_distill > 0.")
    teacher_l1 = F.l1_loss(prediction, teacher.detach()) if lambda_distill else zero
    reference_l1 = F.l1_loss(prediction, reference) if lambda_reference else zero
    structural = ssim_loss(prediction, reference) if lambda_ssim else zero
    return dict(loss=lambda_distill * teacher_l1 + lambda_reference * reference_l1
                + lambda_ssim * structural,
                distill_l1=teacher_l1, reference_l1=reference_l1, ssim=structural)


def index_images(directory):
    root = Path(directory).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Image directory not found: {root}")
    images = {}
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
            key = path.relative_to(root).with_suffix("").as_posix()
            if key in images:
                raise ValueError(f"Duplicate image key {key!r} in {root}")
            images[key] = path
    if not images:
        raise ValueError(f"No RGB images found in {root}")
    return images


def keyed_noise(key, seed, shape, variant=0):
    """CPU noise is stable across batch sizes, order, and CPU/CUDA inference."""
    digest = hashlib.sha256(f"cpdm:{seed}:{variant}:{key}".encode()).digest()
    generator = torch.Generator().manual_seed(int.from_bytes(digest[:8], "little") % (2 ** 63))
    return torch.randn(shape, generator=generator)


class PairedImages(Dataset):
    def __init__(self, data_dir, data_gt_dir=None, image_size=64, seed=247, limit=0):
        inputs = index_images(data_dir)
        references = index_images(data_gt_dir) if data_gt_dir else None
        if references is not None and inputs.keys() != references.keys():
            missing = sorted(inputs.keys() - references.keys())[:5]
            extra = sorted(references.keys() - inputs.keys())[:5]
            raise ValueError(f"Input/GT pairing mismatch: missing GT={missing}, extra GT={extra}")
        self.keys = sorted(inputs)
        if limit < 0 or limit > len(self.keys):
            raise ValueError("num_samples must be 0 (all) or within the dataset size.")
        if limit:
            self.keys = self.keys[:limit]
        self.inputs, self.references = inputs, references
        self.image_size, self.seed = image_size, seed

    def __len__(self):
        return len(self.keys)

    def __getitem__(self, index):
        index, variant = index if isinstance(index, tuple) else (index, 0)
        key = self.keys[index]

        def read_image(path):
            with Image.open(path) as image:
                array = center_crop_arr(image.convert("RGB"), self.image_size)
            return torch.from_numpy(array.astype(np.float32).transpose(2, 0, 1).copy()) / 127.5 - 1

        underwater = read_image(self.inputs[key])
        result = dict(key=key, input=underwater,
                      noise=keyed_noise(key, self.seed, underwater.shape, variant))
        if self.references is not None:
            result["reference"] = read_image(self.references[key])
        return result

    def signature(self):
        records = []
        for key in self.keys:
            for path in [self.inputs[key]] + ([self.references[key]] if self.references else []):
                stat = path.stat()
                records.append((str(path), stat.st_size, stat.st_mtime_ns))
        return hashlib.sha256(json.dumps(records).encode()).hexdigest()


class TeacherCache(Dataset):
    def __init__(self, directory):
        self.directory = Path(directory)
        self.manifest = json.loads((self.directory / "manifest.json").read_text())
        if self.manifest.get("format") != CACHE_FORMAT or not self.manifest.get("records"):
            raise ValueError("Not a complete CPDM teacher cache.")
        self.records = self.manifest["records"]
        for record in self.records:
            if Path(record["file"]).name != record["file"]:
                raise ValueError("Invalid teacher cache record path.")
            if not (self.directory / record["file"]).is_file():
                raise FileNotFoundError(f"Missing cached teacher record: {record['file']}")

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        index = index[0] if isinstance(index, tuple) else index
        record = self.records[index]
        sample = torch.load(self.directory / record["file"], map_location="cpu")
        if sample["key"] != record["key"]:
            raise ValueError("Teacher cache key mismatch.")
        expected = (3, self.manifest["model_config"]["image_size"],
                    self.manifest["model_config"]["image_size"])
        for field in ("input", "reference", "noise", "teacher"):
            if sample[field].shape != expected or not torch.isfinite(sample[field]).all():
                raise ValueError(f"Invalid {field} tensor in cached record {record['key']}")
        return sample

    def signature(self):
        return hashlib.sha256((self.directory / "manifest.json").read_bytes()).hexdigest()


class StepBatchSampler(Sampler):
    """Resume at the exact next shuffled batch; retain the final partial batch."""
    def __init__(self, size, batch_size, start_step, end_step, seed):
        self.size, self.batch_size = size, batch_size
        self.start_step, self.end_step, self.seed = start_step, end_step, seed

    def __iter__(self):
        batches_per_epoch = math.ceil(self.size / self.batch_size)
        last_epoch, order = None, None
        for step in range(self.start_step, self.end_step):
            epoch, batch = divmod(step, batches_per_epoch)
            if epoch != last_epoch:
                generator = torch.Generator().manual_seed(self.seed + epoch)
                order = torch.randperm(self.size, generator=generator).tolist()
                last_epoch = epoch
            yield [(index, epoch) for index in order[batch * self.batch_size:(batch + 1) * self.batch_size]]

    def __len__(self):
        return max(0, self.end_step - self.start_step)


def file_sha256(filename):
    digest = hashlib.sha256()
    with open(filename, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_save(value, filename):
    filename = Path(filename)
    filename.parent.mkdir(parents=True, exist_ok=True)
    temporary = filename.with_name(filename.name + ".tmp")
    torch.save(value, temporary)
    os.replace(temporary, filename)


def save_rgb(tensor, filename):
    filename = Path(filename)
    filename.parent.mkdir(parents=True, exist_ok=True)
    array = ((tensor.detach().cpu().clamp(-1, 1) + 1) * 127.5).round().byte()
    Image.fromarray(array.permute(1, 2, 0).numpy()).save(filename)
