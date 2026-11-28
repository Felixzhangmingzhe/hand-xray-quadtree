# 手部 X 光关节定位的四叉树分块实验

[English](README.md)

在整张手部 X 光片上，把有限的图像 token 分配到边缘较多或灰度变化较大的区域，能否更准确地框出关节？本项目在同一张 512 × 512 灰度图上比较三种分块规则，模型为 15 个具名关节各预测一个框。数据与标注来自 [RAM-H1200](https://huggingface.co/datasets/TokyoTechMagicYang/RAM-H1200-v1)。

## 测试结果

每行取种子 17、29 的测试指标平均值。测试集包含 101 位患者的 267 张手片与 4,005 个关节框。平均 IoU 先在每张手片内对具名关节求均值，再对手片求均值。IoU ≥ 0.5 记为命中。

| 图像 token 数 | 分块方法 | 平均 IoU | 命中率 | 单手端到端延迟中位数（ms） |
|---:|---|---:|---:|---:|
| 64 | Uniform | 0.7238 | 88.26% | 9.11 |
| 64 | Edge-QT | 0.7259 | 89.79% | 16.88 |
| 64 | Entropy-QT | 0.7243 | 88.80% | 9.44 |
| 256 | Uniform | 0.7392 | 90.47% | 9.74 |
| 256 | Edge-QT | 0.7818 | 96.19% | 17.33 |
| 256 | Entropy-QT | 0.7634 | 95.62% | 11.06 |

预设主比较是 64 token 时 Edge-QT 相对 Uniform 的平均 IoU 差值，结果为 +0.0022，95% 区间为 −0.0071 至 +0.0107。256 token 时差值为 +0.0425，95% 区间为 +0.0336 至 +0.0504。区间使用 2,000 次患者级配对 bootstrap 得到，固定两个训练种子。64 token 时，指关节真实中心所在叶块的边长中位数从 Uniform 的 64 像素降至 Edge-QT 的 32 像素，腕关节仍为 64 像素。256 token 时，Edge-QT 平均 IoU 最高，端到端耗时也最长。

## 实验设计

- **Uniform** 使用 8 × 8 或 16 × 16 的规则网格。**Edge-QT** 每次分裂 Canny 边缘像素数最多的叶块。**Entropy-QT** 按叶块中落在有效图像矩形内的像素数乘以这些像素的 32 箱灰度 Shannon 熵选择叶块。每次分裂将一块换成四块，21 或 85 次分裂恰好得到 64 或 256 个叶块。最小边长为 16 像素。
- 每个叶块经区域平均缩放至 16 × 16 像素。模型加入叶块中心与尺度的位置编码。各组从随机初始化训练相同的 ViT，均为 12 层、192 维、3 个注意力头。15 个关节查询向量读取视觉 token，预测归一化框中心及宽高。
- 训练、验证与测试集分别采用官方的 793、140、267 张手片，以中心和归一化患者编号共同标识患者。每次训练采用 AdamW，基础学习率 0.0003，batch size 16，共 50 轮。验证平均 IoU 最高的一轮进入测试。
- 实测延迟使用一块 NVIDIA H100 10 GB MIG、FP32、单张推理与种子 17 的检查点。每组预热 5 次，在同一批 20 张测试片上各重复 3 次。从打开 BMP 到 15 个框返回 CPU 全部计时，包含解码、预处理、在线分块和网络前向。操作系统可缓存原始文件内容。

## 数据与环境

使用 Linux 或 WSL，推荐 Python 3.11。按[数据集发布页](https://huggingface.co/datasets/TokyoTechMagicYang/RAM-H1200-v1)说明获取访问权。每位使用者需以自己的授权账号下载。下列命令在可联网机器的仓库根目录运行。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
mkdir -p raw
cp -n dataset_revision.json raw/source_revision.json
python ram_nibi/fetch_data.py raw
```

下载程序读取已有 Hugging Face 登录信息，或在本机提示输入只读 token。以上命令在全新工作目录锁定实验使用的版本 `4fd528bbf697dd5d7db293cbba0f849297ad536d`。续传时程序读取 `raw/source_revision.json`。输入包括 `Metadata.xlsx`、`Segmentation/{train,val,test}/` 下的整手 BMP 以及 `SvdH_Scoring/SvdH_JSN_Scoring/{train,val,test}/` 内的 JSN 关节框 COCO 标注。原图、逐患者结果和检查点应保存在授权的工作目录。仓库收录代码与总体实验结果。

## 在 Nibi 上运行

把仓库和已授权的 `raw/` 放在自己的 `$SCRATCH` 下，把环境变量 `RAM_ACCOUNT` 设为可用项目账户的基础名。脚本根据任务追加 CPU/GPU 后缀。Python 模块与 MIG 资源名可在 `ram_nibi/settings.sh` 中核对。以下是不同阶段，每个阶段的作业成功后再提交下一阶段。

| 阶段 | 仓库根目录命令 | 检查项 |
|---|---|---|
| 数据准备 | `bash ram_nibi/submit.sh prepare` | `results/data_audit.json`、`results/qc_train.png` 与 token 缓存 |
| 小样本过拟合 | `bash ram_nibi/submit.sh smoke` | 在 16 张训练片上检查损失及该子集的定位表现 |
| 验证集试跑 | `bash ram_nibi/submit.sh pilot` | Uniform-256、种子 17，与训练集关节框中位数模板比较 |
| 六组正式实验 | `bash ram_nibi/submit.sh matrix` | 补全训练、导出测试预测，提交指标汇总与实测延迟作业 |
| 查询状态 | `bash ram_nibi/submit.sh status` | 队列与近期提交编号 |

数据处理、token 缓存、模型、评估、下载与批作业脚本均与正式实验在 Nibi 使用的版本一致。提交入口改为从环境变量读取项目账户，方便组员使用各自获准的配额。

准备作业使用 Alliance 的软件包在仓库内建立虚拟环境。试跑后，可在该环境执行 `python analysis/validation_image_check.py .`，用其他患者的同侧手片作输入替换对照。开发时可执行 `bash synthetic-qa/run.sh`，用合成图像验证数据并各训练一次单轮 CPU 模型。没有 PyTorch 的环境可运行 `bash synthetic-qa/run.sh --data-only`，检查患者隔离、标注异常、六种分块及缓存。普通 Linux 机器也可直接调用 `ram_nibi/` 下的命令行入口。下面是在装好依赖且有 GPU 的环境中运行一次正式训练的示例。

```bash
python ram_nibi/data_pipeline.py --raw raw --work work
python ram_nibi/cache_tokens.py --work work
python ram_nibi/train.py --work work --runs runs --method edge --budget 64 \
    --seed 17 --epochs 50 --batch-size 16 --workers 0 --device cuda
```

## 结果文件

| 路径 | 内容 |
|---|---|
| `runs/<方法>_<预算>_s<种子>/` | 训练配置、逐轮历史、最佳及最后检查点、验证和测试预测 |
| `results/summary.csv`、`results/contrasts.csv` | 测试指标、患者级配对差值及两种预算间的差中之差 |
| `results/allocation.csv`、`results/joint_details.csv`、`results/examples.png` | 指腕分块边长、逐关节误差、同一张预选手片的六种分块和定位框 |
| `results/latency.csv`、`latency_trials.csv`、`latency_metadata.json` | `results/` 下的耗时中位数、单次测量和硬件环境 |

在仓库根目录运行 `python analysis/regional_metrics.py > results/regional_metrics.csv`，可复算指关节与腕关节各自的平均 IoU、中心误差与画布对角线之比、样本数及相对 Uniform 的配对差值。`joint_details.csv` 中每个关节的指标已对两个种子取均值。脚本先在每只手内等权平均该区域的关节，再对手片等权平均。

全部训练、汇总和计时结束后，执行 `python analysis/verify_matrix.py` 可在本地复跑 Nibi 正式验收，检查患者划分、验证选模、从预测复算的测试指标、区域标注覆盖和计时记录。

原始任务与作者评测脚本见 [RAM-H1200 官方基准代码](https://github.com/YSongxiao/RAM-H1200)。
