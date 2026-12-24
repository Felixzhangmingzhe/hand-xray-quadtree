# 基于四叉树分块的手部 X 光关节定位

[English](README.md)

给定一张完整的手部 X 光片，模型需要找出 15 个指定关节，并为每个关节预测一个边界框。本指南从安装环境开始，介绍如何训练模型、核验预测结果并生成测试指标表。即使还没有取得数据集访问权限，也可以先在 CPU 上用合成图像检查数据处理流程。

完整复现实验时，先完成第 1、2 步，再根据计算环境选择 [Nibi 集群](#nibi) 或 [配备 NVIDIA GPU 的 Linux 单机](#local)。两条路径只需选一条，生成的训练和评估文件都可以按[第 4 步](#verify)核验。仓库提供代码和[参考结果](#results)。模型权重、预测文件和每次训练的独立指标会在运行过程中生成。

## 1. 用合成图像检查安装环境

在一台可以联网的 Linux 或 WSL 机器上准备好 Bash、Git 和 Python 3.11。克隆仓库后，后续命令均在项目根目录运行。第一次检查只需要 CPU，无需安装 PyTorch。

```bash
git clone https://github.com/Felixzhangmingzhe/hand-xray-quadtree.git
cd hand-xray-quadtree
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install numpy scipy Pillow openpyxl huggingface_hub
bash synthetic-qa/run.sh --data-only
```

如果最后一行显示 `All requested synthetic checks passed.`，说明检查通过。脚本会生成 16 张合成图像，检查同一患者的影像是否分散在不同数据集中，并测试程序如何处理缺失或重复的标注。对于六种分块配置，脚本还会检查每个像素是否恰好被覆盖一次，以及从缓存读取的图像块是否与直接计算的结果一致。

## 2. 下载实验数据

使用自己的 Hugging Face 账号在 [RAM-H1200-v1 数据集页面](https://huggingface.co/datasets/TokyoTechMagicYang/RAM-H1200-v1)申请访问权限。关于原始标注和评测任务，可查阅[数据集作者的基准代码](https://github.com/YSongxiao/RAM-H1200)。请将原始影像、逐患者结果和模型权重保存在获准使用的私有存储空间中。[下载脚本](ram_nibi/fetch_data.py)会读取已有的 Hugging Face 登录信息，也可以根据提示输入只读访问令牌。

首次下载前复制 [dataset_revision.json](dataset_revision.json)，可以将数据集固定在原实验使用的版本 `4fd528bbf697dd5d7db293cbba0f849297ad536d`。`-n` 会保留已有的版本文件。如果 `raw/source_revision.json` 已存在，请先确认其中的 `revision` 与上述版本一致。下载中断后，可在同一目录重新执行下载命令续传。

```bash
mkdir -p raw
cp -n dataset_revision.json raw/source_revision.json
python ram_nibi/fetch_data.py raw
```

脚本应选中 **1,204 个文件**，下载完成后显示 `Download verified`。下表说明各类文件的用途，其中 `<split>` 分别代表训练集 `train`、验证集 `val` 和测试集 `test`。

| `raw/` 下的路径 | 用途 |
|---|---|
| `Metadata.xlsx` | 结合采集中心和归一化患者编号识别患者，检查不同数据划分之间是否有患者重叠。 |
| `Segmentation/<split>/*.bmp` | 提供 1,200 张完整的手部 X 光片。 |
| `SvdH_Scoring/SvdH_JSN_Scoring/<split>/_annotations_jsn_joint_detection.coco.json` | 提供各数据划分中的关节名称和真实边界框。 |

## 3. 训练与评估

程序先裁去手片外围的黑边，再将图像缩放并填充到 512 × 512 像素，再划分为 64 或 256 个图像块。每个图像块对应一个输入 token。程序提供三种分块方法。`uniform` 使用规则网格，`edge` 和 `entropy` 分别依据边缘像素数和灰度熵，决定优先细分四叉树中的哪个区域。三种方法与两种图像块数量组合成六种配置。每种配置使用随机种子 17 和 29 各训练一次，共 **12 次训练**。

每次训练 50 轮，批大小为 16，数据加载器的工作进程数为 0，AdamW 优化器的基础学习率为 0.0003。预测框和真实框的交集面积除以并集面积，称为交并比（IoU）。每轮训练结束后，程序在验证集上计算平均 IoU。训练完成后，程序只用验证集平均 IoU 最高的那一轮模型评估测试集。

<a id="nibi"></a>

### 3A. 在 Nibi 集群上使用 Slurm

**在下载数据的机器上**，将 `YOUR_USER@YOUR_NIBI_HOST` 替换为登录 Nibi 使用的用户名和主机名。下面的命令会在 Nibi 的个人临时存储目录中创建新的项目目录，并传输代码和数据。本地虚拟环境和 Hugging Face 登录凭据留在下载机器上。如果代码和数据已完整存放在 Nibi 的 `$SCRATCH/hand-xray-quadtree/` 下，可跳过传输步骤。

```bash
NIBI='YOUR_USER@YOUR_NIBI_HOST'
(
  set -eo pipefail
  tar -cf - ram_nibi analysis synthetic-qa requirements.txt dataset_revision.json \
      raw/source_revision.json raw/Metadata.xlsx raw/Segmentation raw/SvdH_Scoring |
    ssh "$NIBI" 'set -eu
      umask 077
      cd "$SCRATCH"
      mkdir hand-xray-quadtree
      cd hand-xray-quadtree
      tar -xf -'
)
```

传输命令会在目标目录已存在时停止，以免覆盖已有实验。传输成功后，在同一终端运行 `ssh "$NIBI"` 登录集群。

**在 Nibi 登录节点上**，将 `YOUR_ALLOCATION_BASE` 替换为获准使用的项目账户基础名。[提交脚本](ram_nibi/submit.sh)会自动添加 `_cpu` 或 `_gpu` 后缀。检查 [settings.sh](ram_nibi/settings.sh) 中的 Python 模块和 GPU 资源名称是否适用于你的环境。默认值分别为 `python/3.11.5` 和 `h100_1g.10gb`。

```bash
cd "$SCRATCH/hand-xray-quadtree"
export RAM_ACCOUNT='YOUR_ALLOCATION_BASE'
bash ram_nibi/submit.sh prepare
```

每次重新登录都需要再次执行 `cd` 和 `export` 两行命令。提交后，Slurm 会返回作业编号。**每个阶段及其依赖作业都成功完成后，再提交下一阶段。** 可以运行 `bash ram_nibi/submit.sh status` 查看队列，在 `logs/` 中查看程序输出和错误信息。

| 阶段 | 进入下一阶段前应检查的内容 |
|---|---|
| 上一步已提交的 `prepare` | 作业使用 Alliance 提供的软件包创建 `venv/`，并缓存六种配置的图像块。确认 `work/prepare.ok` 已生成。检查 `results/data_audit.json`，训练、验证和测试集应分别有 793、140 和 267 张手片，患者重叠数应为 0。打开 `results/qc_train.png` 检查标注框位置。 |
| `bash ram_nibi/submit.sh smoke` | 在相同的 16 张训练图像上训练和评估模型。检查损失是否下降，以及模型能否在这个小样本子集上学会定位关节。 |
| `bash ram_nibi/submit.sh pilot` | 用 256 个 token 和种子 17 训练并验证 Uniform 模型。查看 `results/pilot.csv` 和 `results/pilot.png`，将模型预测与固定模板对比。模板中每个关节的框由训练集对应关节的坐标中位数确定。 |
| `bash ram_nibi/submit.sh matrix` | 提交脚本会复用试跑得到的模型，完成其余训练并导出测试集预测。等待结果汇总作业 `report` 和计时作业 `latency` 均成功完成。 |

如果训练提前中断，先查看对应的错误日志。待本项目的作业退出队列后，使用相同配置重新提交中断的阶段。如果已有 `last.pt`，训练程序会从中恢复训练状态，`matrix` 会跳过已完成测试预测导出的训练任务。

完成 `matrix` 及其后续作业后，核验阶段只需要 CPU。可以在登录节点上用以下命令申请交互式计算资源。

```bash
salloc --account="${RAM_ACCOUNT}_cpu" --time=00:15:00 --cpus-per-task=1 --mem=4G
```

进入分配的计算节点后，加载与 `prepare` 相同的模块并激活它创建的环境。以下命令使用默认模块。如果修改过模块设置，请以 `logs/modules.txt` 中的记录为准。

```bash
cd "$SCRATCH/hand-xray-quadtree"
module load StdEnv/2023 python/3.11.5
source venv/bin/activate
```

环境激活后，直接进入[第 4 步](#verify)。

<a id="local"></a>

### 3B. 在配备 NVIDIA GPU 的 Linux 单机上运行

继续使用第 1 步下载的代码和创建的 `.venv` 环境。安装训练依赖并检查 PyTorch 能否识别 GPU。如果检查失败，请先安装与显卡驱动兼容且符合 [requirements.txt](requirements.txt) 版本要求的 CUDA 版 PyTorch。

```bash
source .venv/bin/activate
python -m pip install -r requirements.txt
python -c 'import torch; assert torch.cuda.is_available(), "CUDA unavailable"; print(torch.__version__, torch.cuda.get_device_name(0))'
```

如需先在 CPU 上检查训练流程，可运行 `bash synthetic-qa/run.sh`，让三种方法分别在合成图像上训练一轮。接着对真实影像进行一次预处理和分块缓存，让两个随机种子使用完全相同的输入。

```bash
python ram_nibi/data_pipeline.py --raw raw --work work
python ram_nibi/cache_tokens.py --work work
```

在 `work/audit.json` 中确认训练、验证和测试集分别有 793、140 和 267 张手片，并检查 `work/qc_train.png` 中的标注框。先用 256 个 token 和种子 17 训练 Uniform 模型，检查它在验证集上的表现。[train.py](ram_nibi/train.py) 的默认批大小为 8，数据加载进程数为 2。为与 Nibi 的正式实验一致，下面的命令将两者分别设为 16 和 0。

```bash
python ram_nibi/train.py --work work --runs runs --method uniform --budget 256 \
    --seed 17 --epochs 50 --batch-size 16 --workers 0 --device cuda --validation-only
python ram_nibi/results.py --work work --runs runs --out results --pilot
```

在 `results/pilot.csv` 和 `results/pilot.png` 中，对比模型预测和由训练集关节框中位数构成的固定模板。如果不同手片上的预测框几乎完全相同，请先检查标注和坐标变换。确认试跑结果合理后，运行下面的命令。循环会复用试跑得到的模型完成测试。任一任务失败时，循环会停止，排除问题后可以重新执行整个代码块续跑。

```bash
(
  set -e
  for method in uniform edge entropy; do
    for budget in 64 256; do
      for seed in 17 29; do
        python ram_nibi/train.py --work work --runs runs \
            --method "$method" --budget "$budget" --seed "$seed" \
            --epochs 50 --batch-size 16 --workers 0 --device cuda
      done
    done
  done
  python ram_nibi/results.py --work work --runs runs --out results
  export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
  python ram_nibi/results.py --work work --runs runs --out results --latency --device cuda
)
```

<a id="verify"></a>

## 4. 核验实验并读取输出

训练、结果汇总和计时全部完成后，在训练所用的环境中，从项目根目录运行以下命令。

```bash
python analysis/verify_matrix.py &&
  python analysis/regional_metrics.py > results/regional_metrics.csv
```

[verify_matrix.py](analysis/verify_matrix.py) 会检查患者划分和最佳模型选择，从保存的预测框重新计算指标，并核对计时记录。使用原实验的数据划分时，应有 **12 次训练、600 轮训练记录、24 组预测和 360 次计时**。这些检查用于核对本次实验各项输出是否相互一致。要判断复现结果与原实验有多接近，还需对照文末的参考表。

| 文件或目录 | 如何读取 |
|---|---|
| 以 `runs/edge_256_s17/` 为例 | `config.json` 和 `history.csv` 记录训练配置和逐轮指标。`complete.json` 给出最佳轮次和测试集平均 IoU。 |
| `results/summary.csv` | `seed` 为 `17` 或 `29` 的行给出单次训练的指标。用标记为 `seed_mean` 的六行读取平均 IoU 和命中率。 |
| `results/contrasts.csv` | 查看相对 Uniform 的配对差值及其 95% 区间。程序固定两个训练种子，按患者进行 2,000 次 bootstrap 重采样。 |
| `results/regional_metrics.csv` 和 `results/allocation.csv` | 分别查看指关节与腕关节的定位误差和图像块大小。 |
| `results/latency.csv` | `median_bmp_to_cpu_boxes_ms` 表示从打开 BMP 到将 15 个预测框传回 CPU 的耗时中位数。硬件信息见 `results/latency_metadata.json`。 |

还可以运行 `python analysis/validation_image_check.py .`，检查试跑模型在验证集上使用原图和换用其他患者同侧手片时的表现差异。结果保存在 `results/step2_image_check.json`。

以下命令按分块方法和 token 数合并 `summary.csv` 与 `latency.csv`，将命中率转换为百分比，并在终端按文末参考表的顺序打印结果。

```bash
python - <<'PY'
import csv
from pathlib import Path

def read_table(name):
    with (Path("results") / name).open(newline="") as f:
        return list(csv.DictReader(f))

times = {(r["method"], r["budget"]): float(r["median_bmp_to_cpu_boxes_ms"])
         for r in read_table("latency.csv")}
print("Tokens  Method      Mean IoU  Hit rate  ms/hand")
rows = [r for r in read_table("summary.csv") if r["seed"] == "seed_mean"]
names = {"uniform": "Uniform", "edge": "Edge-QT", "entropy": "Entropy-QT"}
for r in sorted(rows, key=lambda row: int(row["budget"])):
    method, budget = r["method"], r["budget"]
    print(f"{budget:>6}  {names[method]:<10}  {float(r['mean_iou']):.4f}  "
          f"{float(r['iou_ge_0_5']):>8.2%}  {times[method, budget]:>7.2f}")
PY
```

<a id="results"></a>

## 5. 原实验测试结果

原测试集包含 101 位患者的 267 张手片，共 4,005 个标注框。对每个随机种子，程序先在单张手片内对关节指标取平均，再对所有手片取平均。下表中的平均 IoU 和命中率取两个种子的均值，IoU ≥ 0.5 记为命中。

延迟仅使用种子 17 的模型，在 NVIDIA H100 10 GB MIG 实例上以 FP32 精度逐张推理。每种配置预热 5 次后，对同一批 20 张手片各测量 3 次。软件版本和 GPU 硬件差异可能影响测量结果。

| Token 数 | 分块方法 | 平均 IoU | 命中率 | 单手延迟中位数（ms） |
|---:|---|---:|---:|---:|
| 64 | Uniform | 0.7238 | 88.26% | 9.11 |
| 64 | Edge-QT | 0.7259 | 89.79% | 16.88 |
| 64 | Entropy-QT | 0.7243 | 88.80% | 9.44 |
| 256 | Uniform | 0.7392 | 90.47% | 9.74 |
| 256 | Edge-QT | 0.7818 | 96.19% | 17.33 |
| 256 | Entropy-QT | 0.7634 | 95.62% | 11.06 |
