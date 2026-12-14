"""Numerical and data-integrity checks for the single-step adapter."""

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image
import torch

from guided_diffusion.script_util import create_gaussian_diffusion
from guided_diffusion.single_step import (
    CACHE_FORMAT, PairedImages, StepBatchSampler, TeacherCache, atomic_save,
    cpdm_defaults, distillation_losses, keyed_noise, pack_condition, ssim_loss,
    student_forward, teacher_sample, validate_config,
)


def setUpModule():
    torch.set_num_threads(1)


class OracleEpsilon(torch.nn.Module):
    def __init__(self, diffusion, target):
        super().__init__()
        self.diffusion, self.target = diffusion, target
        self.calls = []

    def forward(self, packed, t):
        self.calls.append((packed.detach().clone(), t.detach().clone()))
        alpha = torch.as_tensor(self.diffusion.alphas_cumprod, dtype=packed.dtype)[t]
        alpha = alpha.view(-1, 1, 1, 1)
        return (packed[:, :3] - alpha.sqrt() * self.target) / (1 - alpha).sqrt()


class SingleStepNumerics(unittest.TestCase):
    def test_teacher_ddim_reconstructs_oracle_and_rebuilds_condition(self):
        diffusion = create_gaussian_diffusion(steps=10, noise_schedule="cosine")
        underwater = torch.rand(2, 3, 16, 16) * 2 - 1
        noise = torch.randn_like(underwater)
        model = OracleEpsilon(diffusion, 0.2)
        output = teacher_sample(model, diffusion, underwater, noise, steps=4)
        torch.testing.assert_close(output, torch.full_like(output, 0.2), atol=2e-5, rtol=0)
        self.assertEqual([int(t[0]) for _, t in model.calls], [9, 6, 3, 0])
        self.assertFalse(output.requires_grad)
        torch.testing.assert_close(model.calls[0][0][:, :3], noise)
        for packed, _ in model.calls:
            self.assertEqual(packed.shape[1], 9)
            torch.testing.assert_close(packed[:, 3:6], underwater)
            torch.testing.assert_close(packed[:, 6:9], underwater - packed[:, :3])
        second = teacher_sample(model, diffusion, underwater, noise, steps=4)
        torch.testing.assert_close(output, second, rtol=0, atol=0)

    def test_one_step_baseline_starts_at_original_terminal_timestep(self):
        diffusion = create_gaussian_diffusion(steps=10, noise_schedule="cosine")
        model = OracleEpsilon(diffusion, -0.3)
        underwater = torch.zeros(1, 3, 16, 16)
        output = teacher_sample(model, diffusion, underwater, torch.randn_like(underwater), steps=1)
        self.assertEqual(len(model.calls), 1)
        self.assertEqual(int(model.calls[0][1][0]), 9)
        # At terminal SNR, float32 x0 reconstruction subtracts large terms.
        torch.testing.assert_close(output, torch.full_like(output, -0.3), atol=1e-4, rtol=0)

    def test_student_is_one_call_and_returns_raw_x0(self):
        class Student(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.calls = []

            def forward(self, packed, t):
                self.calls.append((packed, t))
                return torch.full_like(packed[:, :3], 0.25)

        config = cpdm_defaults()
        config.update(diffusion_steps=40, rescale_timesteps=True)
        underwater, noise = torch.rand(2, 3, 16, 16), torch.randn(2, 3, 16, 16)
        model = Student()
        result = student_forward(model, underwater, noise, config)
        self.assertEqual(len(model.calls), 1)
        torch.testing.assert_close(result, torch.full_like(underwater, 0.25))
        torch.testing.assert_close(model.calls[0][1], torch.full((2,), 975.0))
        torch.testing.assert_close(model.calls[0][0], pack_condition(noise, underwater))

    def test_teacher_targets_are_detached_but_student_gets_gradients(self):
        prediction = torch.zeros(1, 3, 16, 16, requires_grad=True)
        teacher = torch.full_like(prediction, 0.3, requires_grad=True)
        reference = torch.full_like(prediction, 0.4)
        losses = distillation_losses(prediction, reference, teacher)
        losses["loss"].backward()
        self.assertIsNone(teacher.grad)
        self.assertTrue(torch.isfinite(prediction.grad).all())
        self.assertGreater(float(prediction.grad.abs().sum()), 0)
        # The supervised-only baseline must not require a teacher or its graph.
        supervised = distillation_losses(prediction, reference, None, lambda_distill=0)
        self.assertTrue(torch.isfinite(supervised["loss"]))

    def test_ssim_matches_numpy_evaluation_definition(self):
        # Independent float64 weighted moments, with the same RGB/valid-window
        # definition as evaluate_metrics.py; no OpenCV dependency for training.
        random = np.random.RandomState(42)
        x = random.randint(0, 256, (32, 32, 3), dtype=np.uint8)
        y = random.randint(0, 256, (32, 32, 3), dtype=np.uint8)

        def tensor(array):
            return torch.from_numpy(array.transpose(2, 0, 1).copy()).float()[None] / 127.5 - 1

        coordinate = np.arange(11, dtype=np.float64) - 5
        gaussian = np.exp(-coordinate ** 2 / (2 * 1.5 ** 2))
        gaussian /= gaussian.sum()
        window = gaussian[:, None] * gaussian[None, :]
        scores = []
        for channel in range(3):
            for row in range(5, 27):
                for column in range(5, 27):
                    a = x[row-5:row+6, column-5:column+6, channel].astype(np.float64) / 255
                    b = y[row-5:row+6, column-5:column+6, channel].astype(np.float64) / 255
                    mu_a, mu_b = (window * a).sum(), (window * b).sum()
                    var_a = (window * (a - mu_a) ** 2).sum()
                    var_b = (window * (b - mu_b) ** 2).sum()
                    covariance = (window * (a - mu_a) * (b - mu_b)).sum()
                    scores.append(((2 * mu_a * mu_b + 0.01 ** 2) * (2 * covariance + 0.03 ** 2)) /
                                  ((mu_a ** 2 + mu_b ** 2 + 0.01 ** 2) * (var_a + var_b + 0.03 ** 2)))
        actual = float(1 - ssim_loss(tensor(x), tensor(y)))
        self.assertAlmostEqual(actual, float(np.mean(scores)), delta=3e-5)
        self.assertAlmostEqual(float(ssim_loss(tensor(x), tensor(x))), 0, delta=1e-6)

    def test_invalid_architecture_and_loss_weights_fail(self):
        config = cpdm_defaults()
        config["num_channels"] = 32
        with self.assertRaises(ValueError):
            validate_config(config)
        image = torch.zeros(1, 3, 16, 16)
        for weights in [(0, 0, 0), (-1, 1, 0), (float("nan"), 1, 0)]:
            with self.assertRaises(ValueError):
                distillation_losses(image, image, image, *weights)


class SingleStepData(unittest.TestCase):
    def test_noise_is_reproducible_independent_of_batch_order(self):
        keys = ["scene/1", "2"]
        forward = {key: keyed_noise(key, 247, (3, 16, 16)) for key in keys}
        for key in reversed(keys):
            torch.testing.assert_close(forward[key], keyed_noise(key, 247, (3, 16, 16)))
            self.assertFalse(torch.equal(forward[key], keyed_noise(key, 247, (3, 16, 16), variant=1)))

    def test_pairing_is_by_key_and_mismatch_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "input").mkdir()
            (root / "gt").mkdir()
            image = Image.new("RGB", (20, 16), (10, 20, 30))
            image.save(root / "input/a.jpg")
            image.save(root / "gt/wrong.jpg")
            with self.assertRaisesRegex(ValueError, "pairing mismatch"):
                PairedImages(root / "input", root / "gt")
            (root / "gt/wrong.jpg").rename(root / "gt/a.jpg")
            dataset = PairedImages(root / "input", root / "gt", image_size=16)
            first, next_epoch = dataset[0], dataset[(0, 1)]
            torch.testing.assert_close(first["input"], first["reference"])
            torch.testing.assert_close(first["input"], next_epoch["input"])
            self.assertFalse(torch.equal(first["noise"], next_epoch["noise"]))

    def test_resume_batches_match_uninterrupted_order_and_keep_tail(self):
        full = list(StepBatchSampler(5, 2, 0, 10, 247))
        resumed = list(StepBatchSampler(5, 2, 4, 10, 247))
        self.assertEqual(full[4:], resumed)
        self.assertEqual([len(batch) for batch in full[:3]], [2, 2, 1])
        self.assertEqual(sorted(index for batch in full[:3] for index, _ in batch), list(range(5)))

    def test_cached_noise_and_target_are_kept_together(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            noise = keyed_noise("a", 247, (3, 64, 64))
            sample = dict(key="a", noise=noise, input=torch.zeros_like(noise),
                          reference=torch.ones_like(noise), teacher=noise.clamp(-1, 1))
            atomic_save(sample, root / "0000000.pt")
            manifest = dict(format=CACHE_FORMAT, model_config=cpdm_defaults(),
                            records=[dict(key="a", file="0000000.pt")])
            (root / "manifest.json").write_text(json.dumps(manifest))
            cache = TeacherCache(root)
            item = cache[(0, 100)]
            torch.testing.assert_close(item["noise"], noise)
            torch.testing.assert_close(item["teacher"], noise.clamp(-1, 1))
            (root / "0000000.pt").unlink()
            with self.assertRaises(FileNotFoundError):
                TeacherCache(root)


if __name__ == "__main__":
    unittest.main()
