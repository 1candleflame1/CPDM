# CPDM 单步教师输出蒸馏

第一版保留 CPDM 的 U-Net、四个内容补偿投影和 9 通道条件输入，使用已有多步 CPDM 生成教师目标。学生经过训练后，一次 U-Net 前向直接输出增强 RGB 图像。这是扩散教师到单步生成器的蒸馏，尚未实现条件一致性模型或轨迹一致性训练。

## 输入、目标与参数化

水下图为 `y`，配对参考图为 `x_ref`，标准正态初始噪声为 `z`：

```text
x_teacher = CPDM_DDIM(z, y), eta = 0
x_student = student([z, y, y-z], T)
L = lambda_distill * L1(x_student, x_teacher)
  + lambda_reference * L1(x_student, x_ref)
  + lambda_ssim * (1 - SSIM(x_student, x_ref))
```

- 教师冻结并设为 `eval()`，沿原始 cosine 噪声日程进行确定性 DDIM 采样。
- 默认教师 50 次网络调用，时间步均匀覆盖原始 `0..999`，从 `999` 开始；这里不是原仓库的 `ddim50` 整数步长规则。
- 学生和教师使用完全相同的 `y` 和 `z`。每个 DDIM 更新后重新构造 `[x_t, y, y-x_t]`。
- 学生在原始终止时间步 `T=999` 直接预测 `x0`。复用教师权重初始化，但不再使用 epsilon 训练目标，也不把学生输出再转换为 `x0`。
- 初始噪声使用 `randn` 标准正态分布。原采样脚本的 `rand` 均匀噪声没有沿用到新入口。
- 默认损失权重为 `1, 1, 0.1`，只是实验起点，需要验证集调参。
- 图像归一化为 `[-1,1]`。SSIM 使用 `[0,1]` 单位、11×11 高斯窗口、有效区域、RGB 均值。训练输出不裁剪，保存 PNG 时才裁剪。

当前适配固定原预训练架构：`image_size=64, num_channels=128, num_res_blocks=3, channel_mult=1,2,3,4, learn_sigma=False`。四个补偿分支的通道数和注入位置仍保持原样。输入沿用原 CPDM 的缩放加中心裁剪预处理；本版没有原分辨率增强或通用模型宽度适配。

## 环境与快速开始

在仓库根目录执行，使用现有 `underwater` 环境，无须新增依赖：

```bash
conda activate underwater
python scripts/image_single_step.py --help
```

默认初始化/教师权重为 `output/ema_0.9999_0600000.pt`，可用 `--teacher_checkpoint` 指定其他原始 CPDM 权重。不要把学生权重传入教师参数。

### 方案 A：在线生成教师目标

```bash
python scripts/image_single_step.py train \
  --teacher_checkpoint output/ema_0.9999_0600000.pt \
  --data_dir data/LSUI/train/input \
  --data_gt_dir data/LSUI/train/GT \
  --teacher_steps 50 \
  --train_steps 50000 --batch_size 4 --microbatch 1 \
  --lr 1e-5 --lambda_distill 1 --lambda_reference 1 --lambda_ssim 0.1 \
  --output_dir output/single_step
```

在线模式在每个 epoch 为同一张图生成新的 `z`，同一个训练样本内教师和学生共享该噪声。代价是每个 microbatch 都要运行多步教师。显存不够时可以加入 `--gradient_checkpointing`；该选项只影响学生训练的内存计算权衡。

### 方案 B：缓存教师结果后训练

```bash
python scripts/image_single_step.py cache \
  --teacher_checkpoint output/ema_0.9999_0600000.pt \
  --data_dir data/LSUI/train/input \
  --data_gt_dir data/LSUI/train/GT \
  --teacher_steps 50 --batch_size 4 --seed 247 \
  --output_dir output/teacher_cache_lsui64

python scripts/image_single_step.py train \
  --teacher_checkpoint output/ema_0.9999_0600000.pt \
  --teacher_cache output/teacher_cache_lsui64 \
  --teacher_steps 50 --seed 247 \
  --train_steps 50000 --batch_size 4 --microbatch 1 \
  --output_dir output/single_step
```

缓存中同时保存原图、参考图、实际噪声 `z` 和浮点教师目标，不通过 PNG 重建监督。manifest 记录教师权重 SHA-256、噪声约定、种子和模型配置；不完整缓存不能用来训练。缓存模式不在显存中加载教师，适合重复训练与消融。本版每张训练图缓存一份噪声，噪声多样性少于在线模式；需要单独验证是否过拟合。不要用测试集制作训练缓存。

两个目录按相对路径和去扩展名后的文件名严格配对，不使用两个独立随机数据迭代器。在线数据签名还记录文件大小与修改时间；缓存训练使用保存时的图像快照。缓存和采样输出必须使用空目录，防止不同配置的结果混用。

### 续训与停止

```bash
python scripts/image_single_step.py train \
  --teacher_checkpoint output/ema_0.9999_0600000.pt \
  --teacher_cache output/teacher_cache_lsui64 \
  --teacher_steps 50 --seed 247 \
  --train_steps 100000 --batch_size 4 --microbatch 1 \
  --resume_checkpoint output/single_step/student_latest.pt \
  --output_dir output/single_step
```

`train_steps` 是包括已训练部分的总步数。恢复时检查模型、损失、优化参数、数据签名和教师权重，恢复优化器、EMA、随机数状态和下一批数据的位置；延长训练只需增大总步数。第一次 Ctrl+C 请求完成当前 optimizer step 后保存，第二次强制中断。

输出目录保留两份权重并在保存时原子替换，不累计所有中间权重：

- `student_latest.pt`：模型、EMA、优化器、步数及随机数状态，用于续训。
- `student.pt`：EMA 学生及输入/输出元信息，用于部署；不含教师和优化器。
- `config.json`、`train_log.jsonl`：训练配置和分项损失。

### 单步推理

```bash
python scripts/image_single_step.py sample \
  --checkpoint output/single_step/student.pt \
  --data_dir data/LSUI/test/input \
  --data_gt_dir data/LSUI/test/GT \
  --batch_size 4 --seed 247 \
  --output_dir output/single_step_eval

python scripts/evaluate_metrics.py \
  --generated-dir output/single_step_eval/generate \
  --gt-dir output/single_step_eval/gt \
  --output-dir output/single_step_eval/metrics
```

实际应用可省略 `data_gt_dir`，推理不读取参考图。学生配置从权重读取，使用 CPU 或单张 GPU；本版不支持多进程分布式训练。可用 `--device cpu` 或 `--device cuda:0` 指定设备，默认自动选择。输入不满一批时仍会处理，不重复或丢弃最后几张图。

采样目录保存同名 `input/`、`generate/` 和可选的 `gt/`，兼容现有 LSUI 平面目录评估脚本。嵌套数据的子目录会保留，现有评估脚本需要另行支持递归匹配。`sampling.json` 记录 NFE、预热后的纯前向耗时、设备与 CUDA 峰值已分配显存；不包含图像读写和数据搬运。`--warmup` 控制不计时的预热批次数。

## 必做对照

新增入口同时支持原始 epsilon 教师的确定性 DDIM 推理。教师和学生使用相同的数据预处理、种子、标准正态噪声、分辨率及 batch size：

```bash
# 未蒸馏的原始 CPDM，直接只运行一次网络，作为少步失效对照。
python scripts/image_single_step.py sample \
  --teacher_checkpoint output/ema_0.9999_0600000.pt --teacher_steps 1 \
  --data_dir data/LSUI/test/input --data_gt_dir data/LSUI/test/GT \
  --output_dir output/cpdm_ddim1_eval

# 实际用于蒸馏的 50 步教师；先检查教师本身的增强质量。
python scripts/image_single_step.py sample \
  --teacher_checkpoint output/ema_0.9999_0600000.pt --teacher_steps 50 \
  --data_dir data/LSUI/test/input --data_gt_dir data/LSUI/test/GT \
  --output_dir output/cpdm_ddim50_eval
```

`teacher_steps=1000` 可测完整日程的确定性 DDIM；它与原始随机 DDPM 是不同的采样基线，不能混称原始 DDPM 结果。训练前应先在验证集检查 50 步教师，必要时增加教师步数。

仅参考图监督的单步对照：在线训练命令中设 `--lambda_distill 0`，使用独立输出目录。这时仍用原 CPDM 初始化学生，但不会加载额外的教师网络，也不生成教师目标。用相同的训练步数、种子和学习率与蒸馏学生比较。

后续再分别消融差分条件和内容补偿。当前代码不自动执行这些结构消融，也没有增加梯度、颜色、感知或对抗损失。

## 验证与当前限制

```bash
python -m unittest discover -s tests -p 'test_single_step.py' -v
```

测试覆盖教师轨迹的 9 通道重建、oracle epsilon 的 DDIM 数值还原、单步调用次数、时间步映射、SSIM 与独立 NumPy 评估定义的一致性、教师目标停止梯度、文件配对、同噪声缓存和续训批次。训练管线不依赖 OpenCV；已有 `evaluate_metrics.py` 仍需要其原有的 OpenCV/SciPy 评估环境。

默认架构和已有权重可直接用于管线验证，但只有完成学生训练及独立验证后才能判断增强质量。少量样本的一两步训练只证明程序能运行，不能作为 PSNR/SSIM、泛化或加速收益的实验结论。本实现也不构成新颖性证明。

See [the LSUI experiment protocol](LSUI_SINGLE_EXPERIMENT.md) for the held-out split, baseline results, compute estimates and resumable commands. Cache generation can resume a partial cache created with a matching cache_config.json.
