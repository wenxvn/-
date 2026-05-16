# RTMPose 复现指南（Linux + RTX 3080 10G）

> 适用对象：你已经有 `mmpose-main.zip` 这份完整 MMPose 代码，想按步骤复现 RTMPose。  
> 推荐目标：先完成 **推理复现**，再做 **COCO 指标复现**，最后再考虑 **小 batch 微调**。  
> 不推荐目标：用单张 RTX 3080 10G 从零训练到论文最高指标。论文级训练使用大 batch、多 epoch，并且硬件远强于单卡 3080。

---

## 0. 复现成功的标准

建议把“复现成功”分成 4 个等级，不要一开始就把目标定成从零训练论文最高 AP。

| 等级 | 目标 | 成功标准 | 是否推荐新手 |
|---|---|---|---|
| A | 环境复现 | `import mmpose` 成功，`torch.cuda.is_available()` 为 `True` | 强烈推荐 |
| B | 推理复现 | 官方权重能跑图片/视频，输出人体框和 17 个关键点 | 强烈推荐 |
| C | 指标复现 | COCO val2017 上 RTMPose-m AP 大约在 75 附近，RTMDet-nano + RTMPose-m pipeline AP 大约在 73 附近 | 推荐 |
| D | 训练/微调复现 | 能完成训练，loss 正常下降，生成 checkpoint，并能用 checkpoint 推理/测试 | 推荐做小规模，不建议从零训满 |

**你这台 RTX 3080 10G 的合理目标：**

- 优先用 `RTMPose-m + RTMDet-nano` 做推理和指标复现；
- 训练时优先用 `RTMPose-s` 或 `RTMPose-m`，输入尺寸先用 `256x192`；
- 训练 batch size 建议从 `16` 或 `32` 开始；
- 不建议一开始用 `RTMPose-l/x`、`384x288`、WholeBody 133 点，或 COCO+AIC 全量从零训练。

---

## 1. 准备代码目录

假设你把上传的压缩包放在 `~/projects/` 下面：

```bash
cd ~/projects
unzip mmpose-main.zip
cd mmpose-main
```

如果你解压后的目录不是 `mmpose-main`，后面的命令把路径替换成你的实际目录即可。

检查关键文件是否存在：

```bash
ls tools/train.py tools/test.py demo/topdown_demo_with_mmdet.py
ls projects/rtmpose/rtmpose/body_2d_keypoint/rtmpose-m_8xb256-420e_coco-256x192.py
ls projects/rtmpose/rtmdet/person/rtmdet_nano_320-8xb32_coco-person.py
```

只要这些文件都存在，说明代码层面已经具备复现基础。

---

## 2. 创建 Python 环境

下面给出一套对 RTX 3080 比较稳的环境方案。你也可以根据本机 CUDA/PyTorch 版本微调。

### 2.1 创建 conda 环境

```bash
conda create -n rtmpose python=3.10 -y
conda activate rtmpose
```

### 2.2 安装 PyTorch GPU 版

推荐先用 CUDA 11.8 轮子：

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

检查 GPU 是否可用：

```bash
python - <<'PY'
import torch
print('torch:', torch.__version__)
print('cuda available:', torch.cuda.is_available())
print('gpu:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')
PY
```

成功标准：

```text
cuda available: True
gpu: NVIDIA GeForce RTX 3080
```

如果这里不是 `True`，先不要继续装 MMPose，先解决 PyTorch 与显卡驱动/CUDA 的问题。

---

## 3. 安装 MMPose 依赖

在 `mmpose-main` 根目录执行：

```bash
pip install -U openmim
mim install mmengine
mim install "mmcv>=2.0.1"
mim install "mmdet>=3.1.0"

pip install -r requirements.txt
pip install -v -e .
```

检查安装：

```bash
python - <<'PY'
import torch
import mmcv
import mmengine
import mmdet
import mmpose
print('torch:', torch.__version__)
print('mmcv:', mmcv.__version__)
print('mmengine:', mmengine.__version__)
print('mmdet:', mmdet.__version__)
print('mmpose:', mmpose.__version__)
print('cuda:', torch.cuda.is_available())
PY
```

成功标准：没有报错，并且 `cuda: True`。

---

## 4. 下载官方权重

建议先把权重下载到本地，避免每次运行都从 URL 加载。

```bash
mkdir -p checkpoints

# 人体检测器：RTMDet-nano person detector
wget -O checkpoints/rtmdet_nano_coco_person.pth \
  https://download.openmmlab.com/mmpose/v1/projects/rtmpose/rtmdet_nano_8xb32-100e_coco-obj365-person-05d8511e.pth

# 姿态模型：RTMPose-m, COCO 17 点
wget -O checkpoints/rtmpose_m_coco_256x192.pth \
  https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/rtmpose-m_simcc-aic-coco_pt-aic-coco_420e-256x192-63eb25f7_20230126.pth
```

可选：如果你担心 10G 显存不够，先下载 RTMPose-s：

```bash
wget -O checkpoints/rtmpose_s_coco_256x192.pth \
  https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/rtmpose-s_simcc-aic-coco_pt-aic-coco_420e-256x192-fcb2599b_20230126.pth
```

---

## 5. 第一次推理复现：图片 demo

先用仓库自带测试图片跑通。

```bash
mkdir -p outputs/rtmpose_demo

python demo/topdown_demo_with_mmdet.py \
  projects/rtmpose/rtmdet/person/rtmdet_nano_320-8xb32_coco-person.py \
  checkpoints/rtmdet_nano_coco_person.pth \
  projects/rtmpose/rtmpose/body_2d_keypoint/rtmpose-m_8xb256-420e_coco-256x192.py \
  checkpoints/rtmpose_m_coco_256x192.pth \
  --input tests/data/coco/000000000785.jpg \
  --output-root outputs/rtmpose_demo \
  --draw-bbox \
  --device cuda:0
```

查看结果：

```bash
ls outputs/rtmpose_demo
```

你应该能看到输出图片。打开后应当包含：

- 人体检测框；
- COCO 17 个关键点；
- 骨架连线基本贴合人体。

这一步成功，就说明：

1. MMPose 主代码可运行；
2. MMDetection 可调用；
3. RTMDet 检测权重可加载；
4. RTMPose 姿态权重可加载；
5. CUDA 推理链路正常。

---

## 6. 视频或摄像头推理

### 6.1 视频推理

仓库里有一个示例视频：

```bash
mkdir -p outputs/rtmpose_video

python demo/topdown_demo_with_mmdet.py \
  projects/rtmpose/rtmdet/person/rtmdet_nano_320-8xb32_coco-person.py \
  checkpoints/rtmdet_nano_coco_person.pth \
  projects/rtmpose/rtmpose/body_2d_keypoint/rtmpose-m_8xb256-420e_coco-256x192.py \
  checkpoints/rtmpose_m_coco_256x192.pth \
  --input demo/resources/demo.mp4 \
  --output-root outputs/rtmpose_video \
  --draw-bbox \
  --device cuda:0
```

成功标准：`outputs/rtmpose_video/` 下生成带关键点的视频。

### 6.2 摄像头推理

```bash
python demo/topdown_demo_with_mmdet.py \
  projects/rtmpose/rtmdet/person/rtmdet_nano_320-8xb32_coco-person.py \
  checkpoints/rtmdet_nano_coco_person.pth \
  projects/rtmpose/rtmpose/body_2d_keypoint/rtmpose-m_8xb256-420e_coco-256x192.py \
  checkpoints/rtmpose_m_coco_256x192.pth \
  --input webcam \
  --show \
  --draw-bbox \
  --device cuda:0
```

按 `ESC` 退出。

如果服务器没有显示器或没有 GUI，不要用 `--show`，改用 `--output-root outputs/webcam`。

---

## 7. 准备 COCO 数据集做指标复现

如果你只做推理 demo，可以跳过本节。  
如果你要复现 COCO AP，需要准备 COCO val2017 和标注文件。

在 `mmpose-main` 根目录执行：

```bash
mkdir -p data/coco
cd data/coco

# 验证集图片
wget http://images.cocodataset.org/zips/val2017.zip

# COCO train/val 标注
wget http://images.cocodataset.org/annotations/annotations_trainval2017.zip

unzip val2017.zip
unzip annotations_trainval2017.zip

cd ../../
```

最终目录应当长这样：

```text
mmpose-main/
  data/
    coco/
      annotations/
        person_keypoints_val2017.json
        person_keypoints_train2017.json
        instances_val2017.json
        ...
      val2017/
        000000000139.jpg
        ...
```

检查：

```bash
test -f data/coco/annotations/person_keypoints_val2017.json && echo OK
test -d data/coco/val2017 && echo OK
```

---

## 8. COCO pose-only 指标复现

这一步测试的是 **姿态模型本身**，不是完整 RTMDet + RTMPose pipeline。它使用 COCO 标注中的人体框或配置中的评测方式来评估姿态模型。

运行 RTMPose-m：

```bash
python tools/test.py \
  projects/rtmpose/rtmpose/body_2d_keypoint/rtmpose-m_8xb256-420e_coco-256x192.py \
  checkpoints/rtmpose_m_coco_256x192.pth \
  --work-dir work_dirs/test_rtmpose_m_coco
```

如果显存或速度压力较大，可以先测 RTMPose-s：

```bash
python tools/test.py \
  projects/rtmpose/rtmpose/body_2d_keypoint/rtmpose-s_8xb256-420e_coco-256x192.py \
  checkpoints/rtmpose_s_coco_256x192.pth \
  --work-dir work_dirs/test_rtmpose_s_coco
```

成功标准：

- 程序跑完整个 COCO val2017；
- 终端输出 `coco/AP`、`coco/AP .5`、`coco/AP .75` 等指标；
- RTMPose-m 的 AP 大致在 75 附近即可视为合理复现；
- RTMPose-s 的 AP 大致在 71 左右即可视为合理复现。

说明：不同版本依赖、是否开启 flip test、评测方式、权重版本可能导致小幅差异。新手阶段不要纠结 0.1～0.5 AP 的差异。

---

## 9. 训练复现：先做“能训练”的 sanity check

论文级训练非常重，单张 3080 10G 不建议直接从零训练 420 epoch。建议先做一个短训练，验证训练链路没问题。

### 9.1 下载训练集

如果你已经下载了 `annotations_trainval2017.zip`，还需要下载 train2017 图片：

```bash
cd data/coco
wget http://images.cocodataset.org/zips/train2017.zip
unzip train2017.zip
cd ../../
```

检查：

```bash
test -d data/coco/train2017 && echo OK
test -f data/coco/annotations/person_keypoints_train2017.json && echo OK
```

### 9.2 用小 batch 跑通训练

先用 RTMPose-s，batch size 设为 16，开启 AMP 和自动学习率缩放。

```bash
python tools/train.py \
  projects/rtmpose/rtmpose/body_2d_keypoint/rtmpose-s_8xb256-420e_coco-256x192.py \
  --work-dir work_dirs/train_rtmpose_s_smoke \
  --amp \
  --auto-scale-lr \
  --cfg-options \
    train_dataloader.batch_size=16 \
    train_dataloader.num_workers=4 \
    val_dataloader.batch_size=16 \
    val_dataloader.num_workers=4 \
    train_cfg.max_epochs=2 \
    train_cfg.val_interval=1
```

成功标准：

- 没有 CUDA OOM；
- 日志里出现 `Epoch(train)`；
- loss 有数值，不是 `nan`；
- `work_dirs/train_rtmpose_s_smoke/` 下生成日志和 checkpoint；
- 第 1 或第 2 个 epoch 后能进入验证流程。

这个短训练不追求 AP，只验证训练链路可用。

---

## 10. 训练复现：正式微调建议

如果 sanity check 成功，再考虑正式微调。

### 10.1 推荐配置

| 项目 | 推荐值 |
|---|---|
| 模型 | `RTMPose-s` 或 `RTMPose-m` |
| 输入尺寸 | `256x192` |
| batch size | 16 或 32 |
| AMP | 开启 `--amp` |
| 学习率 | 使用 `--auto-scale-lr`，或手动按 batch 缩放 |
| epoch | 先 20～50，不要一开始 420 |
| checkpoint | 优先从官方权重微调，不建议新手从零训 |

### 10.2 从官方权重微调

以 RTMPose-s 为例：

```bash
python tools/train.py \
  projects/rtmpose/rtmpose/body_2d_keypoint/rtmpose-s_8xb256-420e_coco-256x192.py \
  --work-dir work_dirs/finetune_rtmpose_s \
  --amp \
  --auto-scale-lr \
  --cfg-options \
    load_from=checkpoints/rtmpose_s_coco_256x192.pth \
    train_dataloader.batch_size=16 \
    train_dataloader.num_workers=4 \
    val_dataloader.batch_size=16 \
    val_dataloader.num_workers=4 \
    train_cfg.max_epochs=50 \
    train_cfg.val_interval=5
```

如果你用 RTMPose-m，把 config 和权重改成：

```text
projects/rtmpose/rtmpose/body_2d_keypoint/rtmpose-m_8xb256-420e_coco-256x192.py
checkpoints/rtmpose_m_coco_256x192.pth
```

### 10.3 手动学习率缩放规则

RTMPose 配置中基准 batch size 是 1024，base learning rate 是 0.004。  
如果不用 `--auto-scale-lr`，可按下面公式手动缩放：

```text
实际学习率 = 0.004 * 实际总 batch size / 1024
```

单卡 batch size = 16 时：

```text
0.004 * 16 / 1024 = 0.0000625
```

单卡 batch size = 32 时：

```text
0.004 * 32 / 1024 = 0.000125
```

---

## 11. 用自己训练的 checkpoint 做测试和推理

训练完成后，通常会在 work_dir 里得到：

```text
work_dirs/finetune_rtmpose_s/
  best_coco_AP_epoch_xxx.pth
  latest.pth
```

测试：

```bash
python tools/test.py \
  projects/rtmpose/rtmpose/body_2d_keypoint/rtmpose-s_8xb256-420e_coco-256x192.py \
  work_dirs/finetune_rtmpose_s/best_coco_AP_epoch_xxx.pth \
  --work-dir work_dirs/test_my_rtmpose_s
```

推理：

```bash
python demo/topdown_demo_with_mmdet.py \
  projects/rtmpose/rtmdet/person/rtmdet_nano_320-8xb32_coco-person.py \
  checkpoints/rtmdet_nano_coco_person.pth \
  projects/rtmpose/rtmpose/body_2d_keypoint/rtmpose-s_8xb256-420e_coco-256x192.py \
  work_dirs/finetune_rtmpose_s/best_coco_AP_epoch_xxx.pth \
  --input tests/data/coco/000000000785.jpg \
  --output-root outputs/my_finetuned_model \
  --draw-bbox \
  --device cuda:0
```

把 `best_coco_AP_epoch_xxx.pth` 替换成你的实际文件名。

---

## 12. 自定义数据集微调的最低要求

如果你要用自己的数据集，最省事的方式是转换成 COCO keypoint 格式。

推荐目录：

```text
mmpose-main/
  data/
    mypose/
      annotations/
        train.json
        val.json
      images/
        train/
          xxx.jpg
        val/
          yyy.jpg
```

如果你的关键点定义与 COCO 17 点一致，只需要复制一个 RTMPose-s/m config，然后改这些字段：

```python
data_root = 'data/mypose/'

train_dataloader = dict(
    batch_size=16,
    dataset=dict(
        ann_file='annotations/train.json',
        data_prefix=dict(img='images/train/'),
    ))

val_dataloader = dict(
    batch_size=16,
    dataset=dict(
        ann_file='annotations/val.json',
        data_prefix=dict(img='images/val/'),
    ))

test_dataloader = val_dataloader

val_evaluator = dict(
    type='CocoMetric',
    ann_file=data_root + 'annotations/val.json')

test_evaluator = val_evaluator
```

如果你的关键点数量不是 17，例如 5 点、21 点、26 点，需要额外修改：

- `num_keypoints`；
- dataset metainfo；
- skeleton 定义；
- flip_pairs；
- head 的 `out_channels`；
- 评估指标配置。

新手阶段建议先使用 COCO 17 点格式，降低配置复杂度。

---

## 13. 可选：ONNXRuntime / TensorRT 部署

新手不建议一开始做部署。建议顺序是：

1. PyTorch demo 推理成功；
2. COCO `tools/test.py` 指标正常；
3. 小 batch 训练或微调成功；
4. 再考虑 ONNXRuntime 或 TensorRT。

你的代码里有 ONNXRuntime 示例：

```text
projects/rtmpose/examples/onnxruntime/
```

也有部署相关示例：

```text
projects/rtmpose/examples/RTMPose-Deploy/
```

部署阶段的成功标准不是 AP，而是：

- 能导出 ONNX 或 TensorRT engine；
- 同一张图 PyTorch 与部署模型输出关键点基本一致；
- 推理速度明显提升；
- 显存占用稳定。

---

## 14. 常见报错与解决方案

### 14.1 `No module named mmdet`

原因：没有安装 MMDetection。

解决：

```bash
mim install "mmdet>=3.1.0"
```

### 14.2 `No module named mmcv._ext` 或 `No module named mmcv.ops`

常见原因：PyTorch、CUDA、MMCV 版本不匹配。

处理顺序：

```bash
python - <<'PY'
import torch
print(torch.__version__)
print(torch.version.cuda)
print(torch.cuda.is_available())
PY
pip list | grep -E "mmcv|mmengine|mmdet|mmpose|torch"
```

然后重新安装匹配的 MMCV：

```bash
pip uninstall -y mmcv mmcv-full
mim install "mmcv>=2.0.1"
```

注意：`mmcv-full` 通常对应旧版 OpenMMLab，不建议和 MMPose 1.x 混用。

### 14.3 `CUDA out of memory`

优先按顺序处理：

1. 把 `train_dataloader.batch_size` 降到 16、8；
2. 开启 `--amp`；
3. 用 `RTMPose-s` 替代 `RTMPose-m`；
4. 不使用 `384x288` 输入；
5. 减少 `num_workers`，例如设为 2 或 4；
6. 关闭其它占显存程序。

示例：

```bash
--amp --cfg-options train_dataloader.batch_size=8 train_dataloader.num_workers=2
```

### 14.4 demo 报错：`assert args.show or (args.output_root != '')`

原因：demo 要么显示窗口，要么保存结果。

解决：加其中一个参数：

```bash
--show
```

或：

```bash
--output-root outputs/rtmpose_demo
```

服务器环境推荐用 `--output-root`，不要用 `--show`。

### 14.5 找不到 COCO 文件

检查路径：

```bash
ls data/coco/annotations/person_keypoints_val2017.json
ls data/coco/val2017 | head
```

如果不存在，说明数据集没有放到 config 默认的 `data/coco/` 下，或者解压目录层级错了。

### 14.6 AP 明显不对

逐项检查：

1. config 和 checkpoint 是否匹配；
2. 是否使用了 COCO val2017；
3. 标注文件是否是 `person_keypoints_val2017.json`；
4. 是否误用了 WholeBody、Body8、HumanArt 等其它模型；
5. 是否改动过 `test_cfg.flip_test`；
6. 依赖版本是否有明显不兼容。

---

## 15. 建议的执行顺序清单

按这个顺序做，最稳：

```text
[ ] 解压 mmpose-main.zip
[ ] 创建 conda 环境
[ ] 安装 PyTorch GPU 版
[ ] 确认 torch.cuda.is_available() 为 True
[ ] 安装 mmengine / mmcv / mmdet / mmpose
[ ] 下载 RTMDet-nano 权重
[ ] 下载 RTMPose-m 权重
[ ] 跑通单张图片 demo
[ ] 跑通视频 demo
[ ] 下载 COCO val2017 与 annotations
[ ] 跑 tools/test.py，得到 COCO AP
[ ] 下载 COCO train2017
[ ] 用 RTMPose-s 小 batch 跑 2 epoch sanity check
[ ] 再考虑正式微调或部署
```

---

## 16. 最终判断

你现在这份 `mmpose-main.zip` 已经具备代码层面的复现条件。真正复现还需要：

- 正确安装依赖；
- 下载官方权重；
- 准备 COCO 数据集；
- 按合理目标定义成功标准。

对 RTX 3080 10G 来说，最推荐的复现路线是：

```text
RTMDet-nano + RTMPose-m 推理复现
→ COCO val2017 pose-only 指标复现
→ RTMPose-s/m 小 batch 微调
→ 可选 ONNX/TensorRT 部署
```

不要把“单卡从零训练到论文最高 AP”作为第一阶段目标。
