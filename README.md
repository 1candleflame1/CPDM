# The code for CPDM：Content-Preserving Diffusion Model for Underwater Image Enhancement

# Environment
conda create -f environment.yml

pip install -e .
# train
bash train.sh
# sample
bash sample.sh

# Single-step CPDM distillation
See [SINGLE_STEP.md](SINGLE_STEP.md) for teacher caching, x0 student training,
single-call inference, baselines, and verification.
