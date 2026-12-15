# LSUI single-step experiment

Use the underwater Python environment from the repository root. Set CPDM_PYTHON to its python binary and set CUDA_VISIBLE_DEVICES to one available GPU. All outputs live under output/lsui_single_v1. The 600k EMA teacher must be present at output/ema_0.9999_0600000.pt.

## Protocol and decision points

1. Run `bash scripts/lsui_single.sh split`. The first 64 train names ordered by SHA-256 of "247:<filename>" form the student validation set. The other 3815 train pairs form the student training set. This holdout is drawn from the original teacher training split. Use the original 400 test pairs only after selecting a student.
2. Run `bash scripts/lsui_single.sh teacher val ddim50` and repeat with ddim1. Both use the same 600k weights, keyed Gaussian noise, seed 247, batch 4, and 64px center crops. Save RGB PSNR, Gaussian RGB SSIM, per-image scores, and inference timing. The input baseline uses the same saved GT. Compare mean per-image scores.
3. After the operator approves compute, run `bash scripts/lsui_single.sh cache` once. The two student arms share identical cached input, GT, and noise. The cache also contains the 50-step DDIM teacher target.
4. Pilot two arms sequentially with `bash scripts/lsui_single.sh train distill 5000` and `bash scripts/lsui_single.sh train gt 5000`. Both use the same teacher initialization, seed, order, AdamW, learning rate 1e-5, batch 4, microbatch 1, EMA 0.999 and fixed terminal timestep. Loss weights (teacher L1, GT L1, GT SSIM loss) are (1,1,0.1) versus (0,1,0.1).
5. After each arm reaches its target, evaluate with `bash scripts/lsui_single.sh eval val distill` or `gt`. Preserve its EMA file before extending, e.g. `ln output/lsui_single_v1/distill/student.pt output/lsui_single_v1/distill/ema_5000.pt` after confirming saved_step=5000. Atomic replacement of student.pt keeps the hard link valid. Compare validation PSNR first, SSIM as tie-breaker. Inspect low-PSNR cases and compare both arms at the same budget. If extending, repeat at 20000 and 50000 total steps and preserve their EMA files. The operator selects the budget.
6. For final evaluation run `bash scripts/lsui_single.sh eval test ddim50` and repeat with ddim1. For each selected student use e.g. `CPDM_STUDENT=output/lsui_single_v1/distill/ema_5000.pt bash scripts/lsui_single.sh eval test distill`. Each evaluation gets a unique directory. Report the 400-image scores and the 395-image sensitivity analysis excluding five previously flagged GT matches. Compare forward time at identical batch size on the same GPU, excluding two warmup batches. Historical eval64 uses a different sampling protocol.

## Disconnect and restart

Run the commands inside tmux. On EDANet, attach with `tmux attach -t CPDM_single_v1`; Ctrl-b then d detaches. A lost SSH connection leaves the server process running. After a server restart, enter the repository in a new tmux session and restore the environment settings. Reissue the same cache or train command. Cache continues at the first missing atomic record. Training automatically loads student_latest.pt, including the model, EMA, optimizer, Torch RNG, sampler step and configuration signature. The target is a total step count. Checkpoints are saved after step 1, every 250 steps, on graceful termination and on reaching the target. A hard stop can replay up to one checkpoint interval. Appended console and JSONL logs can include replayed steps. Use the latest entry for a repeated step. An interrupted initial save is archived before a fresh start. Training and cache writers using the wrapper have per-run locks.

## Preflight on one shared RTX 4090

64 student-validation images: unenhanced 18.487 dB / 0.83484 SSIM, DDIM50 38.340 / 0.99167, DDIM1 6.135 / 0.03950. Warm forward times were 370.34 and 7.60 ms/image for DDIM50 and DDIM1. The 50-step cache for 3815 images is estimated at 25-40 min. A disposable batch-4, microbatch-1 cached student probe took 0.39-0.48 s per warm optimizer step. Allow 40-60 min per 5000-step arm or 6-9 h per 50000-step arm, including checkpoint I/O and moderate contention. Do not add pilot time to an extended run from the pilot checkpoint.

GPU restart rehearsal: after step 6 the process was killed with SIGKILL. The step-4 checkpoint replayed steps 5 and 6 and completed step 8. A cache with four of twelve records resumed at 4 and produced the same final manifest. Ten adapter unit tests passed. No formal student was trained in preflight.

## Approved pilot launch and notes

The operator approved launching the pilot on 2026-12-14. The chosen budget is 5000 total optimizer steps for each arm, with the shared cache generated first. GPU 2 is selected because it had approximately 15 GiB free at launch. It is shared with other workloads, so the 2-3 hour total estimate can vary. This pilot asks whether the 50-step CPDM teacher improves a one-forward x0 student compared with paired-reference supervision at the same budget. Compare validation PSNR and SSIM, then inspect matching image outputs. The pilot does not establish convergence; any extension to 20000 or 50000 total steps is a separate compute decision.

Start or resume the complete sequence with `bash scripts/lsui_single_pilot.sh` from the repository root inside tmux. It runs split verification, resumable cache generation, distillation training, validation, GT-only training and validation in sequence. A lock prevents overlapping pilot launches. SSH disconnection leaves the tmux job running. After a process crash or server reboot, relaunch the script to resume from saved cache records and checkpoints. Hard termination can replay work since the last 250-step checkpoint. Successful training preserves each arm's 5000-step EMA as ema_5000.pt. Status is recorded in output/lsui_single_v1/pilot.state, and the appended full log is pilot.log. On a rerun, already-completed training returns immediately; validation creates another uniquely named result directory. Existing tmux sessions for the original CPDM are separate from this pilot.

The original 600k teacher already saw the source train split, including the 64 student-validation pairs. Select the student within this protocol and report final quality on the original test split, alongside the documented 395-image sensitivity result. The repository stores experiment code and notes. Runtime checkpoints, source images, cache tensors and generated images remain in the server output directories.

## Launch environment correction

The first formal student attempt failed before optimizer step 1 on 2026-12-14 at 15:52 because the inherited CUDA visibility selected a GPU with insufficient free memory. The completed 3815-record teacher cache is retained. The pilot now explicitly defaults to physical GPU 2, using CPDM_GPU to override it, and logs CUDA visibility and available device memory at launch. A restart archives the incomplete initial student directory and starts the approved 5000-step arm from the original teacher weights.

## Completed 5000-step pilot review, 2026-12-15

Both arms completed 5000 optimizer steps and validation on 2026-12-14, with the complete pipeline ending at 17:20:55 Asia/Shanghai. Checkpoints ema_5000.pt and student_latest.pt are retained in each arm's output directory for inference and full-state continuation.

| Method | Validation RGB PSNR (dB) | Validation RGB SSIM | Warm forward ms/image |
| --- | ---: | ---: | ---: |
| Unenhanced input | 18.48696 | 0.83484 | n/a |
| DDIM50 teacher | 38.33959 | 0.99167 | 370.34 |
| Distilled student, 5000 steps | 26.09054 | 0.92797 | 7.64 |
| GT-only student, 5000 steps | 26.34672 | 0.93421 | 6.92 |

Distillation minus GT-only is -0.25618 dB PSNR and -0.006246 SSIM. On matched validation images distillation wins on PSNR for 24/64 and on SSIM for 5/64. A descriptive paired bootstrap over the 64 images, 10000 resamples with seed 247, gives a 95% percentile interval of [-0.47035, -0.03998] dB for the mean PSNR difference and [-0.007803, -0.004850] for SSIM. These intervals describe image variability in this one training run; additional independent training seeds were not evaluated.

Validation artifacts are val-distill.4W52uB and val-gt.nMlJwa under output/lsui_single_v1. Aggregate paired comparisons are in pilot_comparison.json. The student validation set comes from the original teacher training split; these are validation results. Test evaluation remains reserved for the selected configuration.

The operator authorized the next experiment conditional on good results. This pilot demonstrates improved enhancement over input and approximately 48x faster pure forward inference for the distilled student than DDIM50, but the matched GT-only student has higher PSNR and SSIM. There is currently no demonstrated quality benefit from adding the teacher loss at this budget. Therefore the 20000-step extension was not launched at this review. The available checkpoints allow continuation after a subsequent experiment decision.

## Speed objective and 20000-step continuation, 2026-12-15

The operator clarified that acceleration is a primary success criterion. DDIM50 takes 370.34 ms/image and the 5000-step distilled student takes 7.64 ms/image, approximately 48.5x faster for warmed pure forward inference at batch 4. The measured student PSNR is 26.09 dB versus 38.34 dB for the teacher on this validation split. The next experiment studies recovery of quality at a fixed single-forward inference cost by extending both arms from 5000 to 20000 total optimizer steps. The GT-only arm remains the matched control for the contribution of teacher supervision. The aim of continuation is a better quality/speed tradeoff.

Launch or resume using `CPDM_GPU=2 bash scripts/lsui_single_pilot.sh 20000` inside the tmux session CPDM_single_v1. The script now accepts a total step count, defaults to 5000 for compatibility, and automatically resumes student_latest.pt. It keeps ema_5000.pt, preserves ema_20000.pt after each arm, and validates the budget-specific EMA after training. The shared completed teacher cache is reused. Both arms retain their existing training hyperparameters and data signatures. Allow approximately 4-6 additional hours for both 15000-step extensions plus checkpoint I/O and validation on the shared GPU. Inspect validation quality, per-image failures and measured forward time after this stage. The previously documented 20000-step hold was superseded by this clarified speed objective.

## Completed 20000-step review and 50000-step continuation, 2026-12-15

Both 20000-step arms and their validation finished at 04:07:48 Asia/Shanghai on 2026-12-15. The distilled arm scored 29.13208 dB PSNR and 0.960601 SSIM on the 64-image student validation set, versus 26.09054 dB and 0.927967 at 5000 steps. The GT-only arm scored 29.78015 dB and 0.962669 SSIM, versus 26.34672 dB and 0.934213 at 5000 steps. Both ema_20000.pt snapshots and resumable student_latest.pt files are present.

The distilled student's warmed pure forward latency was 6.645 ms/image and the GT-only student's was 6.291 ms/image. Against the earlier DDIM50 measurement of 370.336 ms/image, the distilled student is approximately 55.7x faster. These measurements use the same batch size and device type but separate runs on a shared GPU; the ratios exclude I/O, data transfer and warmup. Distillation's quality gain from 5000 to 20000 steps is 3.04154 dB. Relative to GT-only at 20000 steps it is lower by 0.64807 dB and 0.002068 SSIM. Relative to DDIM50 its validation PSNR is lower by 9.20751 dB. Full test-set quality has not yet been measured for these students.

Validation artifacts are val-distill.wOEQ4q and val-gt.lpxXYl under output/lsui_single_v1. The speed objective and substantial validation quality improvement satisfy the operator's standing instruction to proceed when the completed experiment is promising. The next planned budget is 50000 total steps per arm. Launch or resume with CPDM_GPU=2 bash scripts/lsui_single_pilot.sh 50000 inside CPDM_single_v1. Both arms continue from their 20000-step full-state checkpoints, retain their 5000/20000-step EMA snapshots and preserve ema_50000.pt after completion. Allow approximately 6-9 further hours for both arms and validation, depending on shared GPU and disk contention. This stage tests whether further training closes the quality gap while retaining single-forward inference.

## Matched held-out test execution, 2026-12-16

The approved evaluation freezes both students at their 50000-step EMA snapshots and the teacher at ema_0.9999_0600000.pt. It compares five arms in sequence on physical GPU 0: distilled student, GT-only student, 50-step DDIM, 1000-step DDIM and 1000-step DDPM. Every arm uses all 400 paired test images, the identical keyed Gaussian initial noise (seed 247), 64px center crops, RGB normalization and batch size 4. DDPM reuses the original p_sample_loop and fixed transition-noise seeds, with Gaussian initialization to align the comparison. This is a controlled Gaussian-initialized DDPM baseline; the historical sample.sh uniform initialization remains a different configuration.

Run or resume with CPDM_GPU=0 bash scripts/lsui_single_test.sh inside tmux. Per-batch progress contains counts, aggregate timers and CPU/CUDA RNG states. Interrupted batches are replayed from the prior complete batch. Completed arms are scored again and skipped for inference. Protocol checks bind checkpoints, dataset metadata, sampling code hashes, PyTorch/CUDA versions and GPU identity. Keep those inputs fixed when resuming. output/lsui_single_test_v1 holds images, protocol.json, progress.pt, sampling.json, per-image scores, 400/395-image summaries, paired comparisons and contact sheets. output/lsui_single_test.state and .log record overall progress. DDPM transitions remain stochastic but reproducible under this fixed setup.

Forward timing is synchronized and excludes warmup, loading, transfers and PNG I/O. Pipeline timing includes input decoding, keyed noise generation, transfers, forward inference, output conversion and PNG writes. Reference exports, model loading, progress saves and scoring are excluded from both per-image timing scopes. Two warmup batches precede each arm or resumed segment. Peak allocated CUDA memory is recorded. All five arms share the same preprocessing and postprocessing. The 395-image sensitivity subset is fixed before evaluation by the prior similarity audit. Shared-server load can affect speed ratios.

Ten existing adapter tests passed, and all five arms completed an independent one-image smoke run before full testing. The full test uses separate directories and two warmup batches. Formal inference includes approximately two 1000-step runs, so allow roughly 2-3 hours on the currently shared server; this is a runtime estimate rather than a deadline.

## Completed matched held-out test, 2026-12-16

All five arms completed 400 test images at 03:23:15 Asia/Shanghai. The models, seed 247, physical GPU 0, FP32 execution, batch size 4 and 64px center-crop preprocessing were fixed. The 1000-step DDPM arm used the original p_sample_loop with shared Gaussian initial noise and seeded transition noise. Its initialization differs from the historical uniform-noise script.

| Method | PSNR | SSIM | Mean MSE | PSNR 395 | SSIM 395 | Forward ms/image | Pipeline ms/image |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ddpm1000 | 30.5392 | 0.958365 | 0.0028151 | 30.4139 | 0.959355 | 6893.289 | 6897.911 |
| ddim1000 | 30.1464 | 0.956536 | 0.0032364 | 30.1057 | 0.957617 | 6693.002 | 6697.628 |
| ddim50 | 29.4558 | 0.953372 | 0.0037276 | 29.4452 | 0.954543 | 341.415 | 346.010 |
| distill | 28.4790 | 0.951925 | 0.0032064 | 28.4396 | 0.953205 | 6.573 | 10.909 |
| gt | 28.5943 | 0.953306 | 0.0031344 | 28.5514 | 0.954552 | 6.937 | 11.525 |

The distilled student is 51.9x faster than DDIM50 for pure forward execution and 31.7x for the measured input-to-PNG pipeline. Against DDPM1000 these ratios are 1048.7x and 632.3x. Its mean per-image PSNR is lower by 0.977 dB and 2.060 dB respectively. Model loading, warmup, reference export, progress saves and metric computation are outside these timing scopes.

GT-only has 0.115 dB higher mean PSNR than distillation. The paired image-bootstrap interval for distillation minus GT-only PSNR is [-0.250, 0.025] dB, spanning zero. The SSIM difference is -0.001380 with interval [-0.002189, -0.000553]. These describe a single trained pair of models and fixed inference seed.

Hard cases change metric rankings. DDIM50 has 41 images below 20 dB, compared with 33 for the distilled student and 32 for GT-only. Mean MSE is lower for the students than DDIM50 even though average per-image PSNR is higher for DDIM50. DDPM1000 has the best mean MSE and 29 images below 20 dB. Both metrics and tail statistics are retained in the report.

The old 64-image student validation set comes from the original teacher training split. Its teacher score of 38.34 dB and student score of 30.65 dB belong to that cohort. The new numbers above belong to the independent test split, including the documented five similar samples and its fixed 395-image sensitivity subset.

Error decomposition attributes 72.47% of the distilled student total test MSE to per-image global RGB mean bias, with median per-image bias fraction 53.71%. The corresponding aggregate fraction on student validation is 64.75%. This motivates a controlled color/brightness supervision experiment. Fixed hash-selected examples and the six lowest student-PSNR images are exported for visual review.

Changing inference noise seed from 247 to 248 changes student-validation PSNR by +0.156 dB for distillation and -0.00047 dB for GT-only. Mean absolute output changes are 1.71 and 1.12 RGB levels. On the fixed 64 training-image subset the changes are +0.172 and -0.277 dB. This two-seed diagnostic supports monitoring noise robustness rather than assuming severe fixed-noise memorization.

Ten adapter unit tests and five one-image sampler smoke runs passed. Independent float64 NumPy verification on all five 400-image output sets gives maximum absolute PSNR differences below 0.0000014 dB and SSIM differences below 0.000026. In an eight-image DDPM resume regression, execution exited after writing the second batch images but before committing its progress. Resuming from the four-image checkpoint produced PNGs byte-identical to the uninterrupted eight-image control.

Artifacts are in output/lsui_single_test_v1, including report.md, summary.csv/json, protocol.json, paired_comparisons.json, error_decomposition.json, independent_metric_check.json, resume_verification.json, quality_speed.png/svg and two contact sheets. The matched_test tmux window retains its output after completion.

## Validation-only precision exploration

The same distilled 50000-step EMA was checked on the 64 student-validation images. The checkpoint file was read without updating its parameters. Output quantization used float32 in all paths. Each timing probe used ten warmup forwards and 100 measured repetitions on physical GPU 0.

| Precision path | Validation PSNR | SSIM | Batch 1 P50 ms | Batch 1 P95 ms | Batch 4 mean ms/image |
| --- | ---: | ---: | ---: | ---: | ---: |
| fp32 | 30.651629 | 0.968533 | 23.970 | 28.441 | 6.792 |
| amp_fp16 | 30.652018 | 0.968516 | 32.595 | 38.268 | 9.119 |
| static_conv_fp16 | 30.650835 | 0.968523 | 30.922 | 40.251 | 8.574 |

Both tested half-precision paths were slower than eager FP32 at this small fixed resolution. Further acceleration needs profiling and a measured implementation improvement. The formal 400-image comparison above used FP32 throughout. The precision results also show why batch-4 average milliseconds per image and batch-1 latency must be reported separately.

Source inspection found the content projections fixed to 128/256/384/512 channels and encoder block indices 3/7/11/15. They operate on the underwater input. A lightweight student requires consistent channel and injection-position adaptation. Feature distillation should study fused encoder features rather than treating the four linear RGB projections alone as a rich teacher representation.

## Proposed next experiments in planning mode

The next training phase is pending review of this plan and budget. The objective is a better quality/latency tradeoff for a single-forward CPDM student.

1. Profile batch-1 eager FP32 to locate convolution, normalization/cast and launch overhead. Test caching the fixed terminal time embedding and compiled/CUDA-graph execution with equivalent outputs. Allow approximately 30-60 minutes for implementation and feasibility benchmarking. A proposed useful gain is at least 20% lower batch-1 P50 latency with P95 at or below the current 28.44 ms, while validation PSNR changes by at most 0.05 dB and SSIM by at most 0.001.
2. Run a small quality experiment using the existing 50-step cache. Initialize every arm from the same best-validation GT-only 50000-step EMA, create independent fine-tuning phase directories and reset the optimizer identically. Train each arm for 5000 additional steps, using batch 4, microbatch 1, lr 1e-5, EMA 0.999, identical seed and data order. The normalized loss is (1-alpha)*L1(student,GT) + alpha*L1(student,teacher) + 0.1*(1-SSIM(student,GT)) + gamma*L1(spatial_mean_RGB(student),spatial_mean_RGB(GT)).

| Arm | alpha, teacher mixture | gamma, global-color loss | Purpose |
| --- | ---: | ---: | --- |
| A | 0 | 0 | Equal-budget GT continuation control |
| B | 0.1 | 0 | Test weak teacher supervision |
| C | 0 | 0.1 | Isolate global-color supervision |
| D | 0.1 | 0.1 | Test their combined effect |

The four-arm budget is approximately 3-4 GPU hours including checkpoint I/O and validation. Evaluate matching stage checkpoints every 1000 steps on the 64 student-validation images with both fixed inference seeds 247 and 248. Select using validation PSNR and SSIM together with mean MSE and low-PSNR tail behavior. Repeat promising comparisons with additional training seeds before a major acceptance test.
3. Check 100- and 250-step deterministic DDIM teachers on validation as a short separate sampling study, approximately 5-10 minutes of evaluation. Keep teacher-step changes separate from the four-arm loss experiment. Generate a new full teacher cache only after a student experiment justifies the cost.
4. After latency profiling and quality supervision are established, design a smaller student with the four content-compensation paths adapted to its depth/width. Compare GT supervision, RGB output distillation and fused encoder-feature distillation on the same small architecture. Establish runtime and training cost with a short benchmark before proposing its full budget.

Every new training phase must retain atomic full-state checkpoints, EMA, optimizer, RNG and sampler position, parent-checkpoint hashes and data/loss configuration. Check compatibility with existing checkpoints when extending the trainer. Use tmux and a dedicated explicit physical GPU setting. Keep all frozen baseline artifacts and use new directories for new configurations. Student validation guides model selection, and the 400-image benchmark is used for fixed-candidate stage acceptance.
