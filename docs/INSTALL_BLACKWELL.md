# VAD 安裝指南 — RTX Pro 6000 / RTX 50 系列 (Blackwell, sm_120)

VAD 原始安裝（[install.md](install.md)）綁定 PyTorch 1.9 + CUDA 11.1 + mmcv-full 1.4.0 / mmdet 2.14 / mmdet3d 0.17.1。Blackwell GPU 需要 CUDA 12.8+ 和 PyTorch 2.7+，所以原裝法跑不起來。本文件記錄把整套 stack 升到 torch 2.7+cu128，**保留** mmcv 1.x / mmdet 2.x / mmdet3d 0.17.1 API 不動的完整流程。

實機驗證環境：
- GPU: NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition (sm_120)
- 系統: Ubuntu, Linux 6.14, glibc 較新版
- 已驗證可訓練：`projects/configs/VAD/VAD_tiny_e2e_llava.py`（含 LLaVA-1.5-7b + LoRA）

---

## 0. 目標版本表

| 套件 | 版本 | 來源 |
| --- | --- | --- |
| Python | 3.10 | conda |
| CUDA toolkit | 12.8 | conda (`nvidia/cuda-toolkit=12.8`) |
| gcc / g++ | 11.4 | conda-forge (`gcc=11`, `gxx=11`) |
| torch / torchvision / torchaudio | 2.7.0+cu128 / 0.22.0+cu128 / 2.7.0+cu128 | pip wheel |
| numpy / scipy / matplotlib | 1.24.4 / 1.10.1 / 3.7.5 | pip |
| numba / llvmlite | 0.58.1 / 0.41.1 | pip |
| **mmcv-full** | 1.7.1 ([c7w torch-2 fork](https://github.com/c7w/mmcv-full-1.7.1-torch-2)) | source build, sm_120 |
| mmdet | 2.28.2 | pip |
| mmsegmentation | 0.30.0 | pip |
| mmcls | 0.25.0 | pip |
| **mmdet3d** | 0.17.1（本地 develop 模式） | source build |
| nuscenes-devkit | 1.1.9 | pip |
| transformers | 4.46.3 | pip |
| tokenizers / accelerate / peft / timm / safetensors / huggingface-hub | 0.20.3 / 0.26.0 / 0.13.2 / 1.0.24 / 0.5.3 / 0.36.2 | pip |
| yapf | **0.40.1**（不能 ≥ 0.43） | pip |
| **nvidia-nccl-cu12** | **2.27.3**（多卡 Blackwell 必須鎖此版） | pip（覆蓋 torch 2.7 預設的 2.26.2） |

> ⚠️ 多卡訓練專屬：torch 2.7 預設綁 `nvidia-nccl-cu12==2.26.2`，但這版在 dual Pro 6000 sm_120 上 NCCL collective 100% 撞 `CUDA error: illegal memory access`。實測 2.27.3 是修好的最低版本（vLLM 也鎖在這版）。**單卡訓練不影響，可保留 2.26.2。**

---

## 1. 建立 conda 環境 + toolchain

```bash
# 建環境
conda create -n vad-llava-pro6000 python=3.10 -y

# 用絕對路徑避免 conda activate 跟系統 pip 衝突
ENV=$HOME/miniconda3/envs/vad-llava-pro6000

# pip / setuptools / wheel：注意 setuptools 必須 < 70（mmdet3d 0.17.1 setup.py 用了
# pkg_resources 等舊 API；setuptools 70+ 會報 DeprecationWarning + 部分行為改變）
$ENV/bin/python -m ensurepip --upgrade
$ENV/bin/python -m pip install --upgrade "pip<25" "setuptools==69.5.1" wheel

# CUDA 12.8 toolkit（裝到 env 內，避免跟系統 nvcc 12.2 混用）
conda install -n vad-llava-pro6000 -c nvidia 'cuda-toolkit=12.8' -y

# gcc 11 / g++ 11（CUDA 12.8 host compiler 上限是 < gcc 14；gcc 11 比 gcc 12 對
# Ubuntu 新版 glibc 寬鬆，可以避開 cospi/sinpi noexcept 衝突）
conda install -n vad-llava-pro6000 -c conda-forge gcc=11 gxx=11 -y
```

驗證：
```bash
export PATH=$ENV/bin:$PATH
which nvcc && nvcc --version | tail -3   # 應顯示 12.8
which gcc && gcc --version | head -1     # 應顯示 11.4
```

---

## 2. PyTorch 2.7 + cu128

```bash
$ENV/bin/python -m pip install \
    torch==2.7.0 torchvision==0.22.0 torchaudio==2.7.0 \
    --index-url https://download.pytorch.org/whl/cu128
```

驗證 Blackwell：
```bash
$ENV/bin/python -c "
import torch
print('torch:', torch.__version__)
print('cuda:', torch.version.cuda)
print('device:', torch.cuda.get_device_name(0))
print('arch:', torch.cuda.get_device_capability(0))   # (12, 0) 即 sm_120
x = torch.randn(3,3).cuda(); print('mm:', (x @ x.T).shape)
"
```

---

## 3. 基礎科學運算套件

```bash
$ENV/bin/python -m pip install \
    "numpy==1.24.4" "scipy==1.10.1" "matplotlib==3.7.5" \
    "pandas==2.0.3" "scikit-learn==1.3.2" "scikit-image==0.21.0" \
    "opencv-python==4.10.0.84" "pyyaml" "tqdm" "addict" \
    "termcolor" "ninja" "fire" "tensorboard==2.14.0" "pillow<11"
```

> ⚠️ numpy **必須 < 2.0**：mmcv 1.x / numba 0.58 / mmdet3d 等都還沒支援 numpy 2.x；如果裝 numpy 2 會撞 `_ARRAY_API not found`。

---

## 4. 編譯 mmcv-full 1.7.1（torch-2 fork）

c7w 的 fork 把 mmcv 1.7.1 的 setup.py 從 `-std=c++14` 改成 `-std=c++17`，足以讓它能用 torch 2.x 編譯。

### 4.1 環境變數設定

```bash
ENV=$HOME/miniconda3/envs/vad-llava-pro6000
export PATH=$ENV/bin:$PATH
export CUDA_HOME=$ENV
export CUDA_PATH=$ENV
export LD_LIBRARY_PATH=$ENV/lib:$ENV/targets/x86_64-linux/lib:$LD_LIBRARY_PATH
# ⚠️ 關鍵：conda 的 cuda-toolkit 把 cuda_runtime_api.h 等 header 放在
# $CONDA_PREFIX/targets/x86_64-linux/include/ 而不是 $CONDA_PREFIX/include/，
# g++ 預設找不到。CPATH 必須加進去，否則 mmcv 的 info.cpp 會 fatal error:
# 'cuda_runtime_api.h: No such file or directory'
export CPATH=$ENV/targets/x86_64-linux/include:$CPATH
export LIBRARY_PATH=$ENV/targets/x86_64-linux/lib:$LIBRARY_PATH

export CC=$ENV/bin/gcc
export CXX=$ENV/bin/g++

export TORCH_CUDA_ARCH_LIST="12.0+PTX"   # 只編 Blackwell；想兼容 3090 加 "8.6;"
export FORCE_CUDA=1
export MMCV_WITH_OPS=1
export MAX_JOBS=8                         # 看 CPU 核心數
```

### 4.2 編譯

```bash
cd /tmp
git clone https://github.com/c7w/mmcv-full-1.7.1-torch-2.git mmcv-1.7.1-torch2
cd mmcv-1.7.1-torch2
$ENV/bin/python -m pip install -v .
```

> ⚠️ **不要**用 `pip install -e .`：mmcv 1.7 的 setup.py 沒實作 PEP 660 `build_editable` hook，editable 模式會炸。

編譯約 5–15 分鐘（看 CPU）。

### 4.3 驗證（必須 cd 出 source 目錄再 import，否則會抓到沒有 `_ext.so` 的 source 副本）

```bash
cd /tmp
$ENV/bin/python -c "
from mmcv.ops import RoIAlign
import torch
import warnings; warnings.filterwarnings('ignore')
x = torch.randn(2,3,4,4).cuda()
roi = torch.tensor([[0,0,0,3,3]], dtype=torch.float32).cuda()
y = RoIAlign(output_size=2, spatial_scale=1.0, sampling_ratio=2)(x, roi)
print('mmcv RoIAlign on Blackwell:', y.shape)
"
```

### 🚨 萬一撞到 glibc cospi 衝突（沒撞到就跳過）

某些 Ubuntu 新版 glibc 配 gcc-12 會在編 mmcv / mmdet3d 時噴：
```
error: declaration of 'cospi' conflicts with previous declaration ...
```
解法（直接 patch conda 內的 CUDA header）：
```bash
sed -i 's/cospi(double x);/cospi(double x) noexcept;/g'  $ENV/targets/x86_64-linux/include/crt/math_functions.h
sed -i 's/sinpi(double x);/sinpi(double x) noexcept;/g'  $ENV/targets/x86_64-linux/include/crt/math_functions.h
sed -i 's/cospif(float x);/cospif(float x) noexcept;/g'  $ENV/targets/x86_64-linux/include/crt/math_functions.h
sed -i 's/sinpif(float x);/sinpif(float x) noexcept;/g'  $ENV/targets/x86_64-linux/include/crt/math_functions.h
```
> 我們這次用 gcc 11.4 沒撞到。如果你用 gcc 12 才需要這個 patch。

---

## 5. mmdet / mmsegmentation / mmcls

```bash
$ENV/bin/python -m pip install \
    "mmdet==2.28.2" "mmsegmentation==0.30.0" "mmcls==0.25.0"
```

驗證 VAD 用到的舊 API：
```bash
cd /tmp
$ENV/bin/python -c "
import warnings; warnings.filterwarnings('ignore')
from mmdet.models import DETECTORS
from mmdet.utils import get_root_logger
from mmseg.apis import train_segmentor
print('mmdet/mmseg legacy API OK')
"
```

---

## 6. 編譯 mmdetection3d v0.17.1（最多坑的一步）

### 6.1 Clone v0.17.1

```bash
cd /path/to/VAD                              # VAD 專案 root
git clone https://github.com/open-mmlab/mmdetection3d.git
cd mmdetection3d
git checkout -f v0.17.1
```

### 6.2 Patches（共 7 處：A–F 必要，G 多卡才需要）

#### Patch A — `setup.py`：spconv 用 c++17（torch 2.x header 需要）

```diff
@@ -244 +244 @@
-                extra_args=['-w', '-std=c++14']),
+                extra_args=['-w', '-std=c++17']),
```

#### Patch B — `requirements/runtime.txt`：放寬 Python 3.10 不相容的版本鎖

```text
lyft_dataset_sdk
networkx>=2.5
numba>=0.58
numpy>=1.20,<2.0
nuscenes-devkit
plyfile
scikit-image
tensorboard
trimesh>=2.35.39
```
（原本鎖死 `numba==0.48.0`、`numpy<1.20`、`networkx<2.3`、`trimesh<2.35.40`，全在 Py3.10 上裝不起來。）

#### Patch C — 6 個 .cpp 檔：移除 PyTorch 1.11 起被刪掉的 `THC/THC.h`

涉及檔案：
```
mmdet3d/ops/knn/src/knn.cpp
mmdet3d/ops/gather_points/src/gather_points.cpp
mmdet3d/ops/ball_query/src/ball_query.cpp
mmdet3d/ops/furthest_point_sample/src/furthest_point_sample.cpp
mmdet3d/ops/group_points/src/group_points.cpp
mmdet3d/ops/interpolate/src/interpolate.cpp
```
每個檔都做兩個替換（這些 cpp 已經改用 `at::cuda::getCurrentCUDAStream()`，THC 是 dead code）：
```bash
for f in mmdet3d/ops/knn/src/knn.cpp \
         mmdet3d/ops/gather_points/src/gather_points.cpp \
         mmdet3d/ops/ball_query/src/ball_query.cpp \
         mmdet3d/ops/furthest_point_sample/src/furthest_point_sample.cpp \
         mmdet3d/ops/group_points/src/group_points.cpp \
         mmdet3d/ops/interpolate/src/interpolate.cpp; do
  sed -i 's|^#include <THC/THC.h>|#include <ATen/cuda/CUDAContext.h>|' "$f"
  sed -i '/^extern THCState \*state;/d' "$f"
done
```

#### Patch D — `mmdet3d/__init__.py`：放寬 mmcv 上限到 1.7.2

```diff
-mmcv_maximum_version = '1.4.0'
+mmcv_maximum_version = '1.7.2'
```

#### Patch E — `mmdet3d/ops/spconv/conv.py`：mmcv 1.5+ 已內建 SparseConv2d，加 `force=True`

```bash
sed -i 's|@CONV_LAYERS.register_module()|@CONV_LAYERS.register_module(force=True)|g' \
    mmdet3d/ops/spconv/conv.py
```
（共 10 處 decorator）

#### Patch F — `mmdet3d/datasets/pipelines/data_augment_utils.py`：numba 0.50+ 把 `numba.errors` 搬到 `numba.core.errors`

```diff
-from numba.errors import NumbaPerformanceWarning
+from numba.core.errors import NumbaPerformanceWarning
```

#### Patch G — `mmdet3d/datasets/nuscenes_dataset.py`：nuscenes-devkit `DetectionConfig.class_names` dict_keys 不可 pickle（**多卡必補**）

`nuscenes-devkit` 1.1.9 的 `DetectionConfig.__init__` 把 `class_names` 設為 `dict_keys`，無法 pickle。多卡訓練時 DataLoader 在 CUDA 已初始化的情況下會強制用 spawn 模式啟動 worker，需要把 dataset 物件 pickle 給每個 worker — 這時就炸 `TypeError: cannot pickle 'dict_keys' object`。單卡用 fork 不會碰到。

在 `mmdet3d/datasets/nuscenes_dataset.py` line 142 後追加：

```python
        from nuscenes.eval.detection.config import config_factory
        self.eval_detection_configs = config_factory(self.eval_version)
        # Workaround: nuscenes-devkit's DetectionConfig stores class_names as
        # dict_keys (not pickleable). Force list so DataLoader spawn works.
        if hasattr(self.eval_detection_configs, 'class_names'):
            self.eval_detection_configs.class_names = list(
                self.eval_detection_configs.class_names)
```

### 6.3 編譯（沿用 §4.1 的環境變數）

```bash
ENV=$HOME/miniconda3/envs/vad-llava-pro6000
export PATH=$ENV/bin:$PATH
export CUDA_HOME=$ENV CUDA_PATH=$ENV
export LD_LIBRARY_PATH=$ENV/lib:$ENV/targets/x86_64-linux/lib:$LD_LIBRARY_PATH
export CPATH=$ENV/targets/x86_64-linux/include:$CPATH
export LIBRARY_PATH=$ENV/targets/x86_64-linux/lib:$LIBRARY_PATH
export CC=$ENV/bin/gcc CXX=$ENV/bin/g++
export TORCH_CUDA_ARCH_LIST="12.0+PTX" FORCE_CUDA=1 MAX_JOBS=8

cd /path/to/VAD/mmdetection3d
$ENV/bin/python setup.py develop
```

> 用 `setup.py develop`（**不**用 `pip install -e .`）避開 PEP 660 問題。

### 6.4 驗證

```bash
cd /tmp
$ENV/bin/python -c "
import warnings; warnings.filterwarnings('ignore')
import mmdet3d
print('mmdet3d', mmdet3d.__version__)
from mmdet3d.ops.roiaware_pool3d import points_in_boxes_gpu
from mmdet3d.core import LiDARInstance3DBoxes
from mmdet3d.datasets import NuScenesDataset
from mmdet3d.models.detectors.mvx_two_stage import MVXTwoStageDetector
import torch
points = torch.randn(1, 100, 3, device='cuda')
boxes = torch.tensor([[[0,0,0,1,1,1,0]]], dtype=torch.float32, device='cuda')
print('points_in_boxes_gpu:', points_in_boxes_gpu(points, boxes).shape)
"
```

---

## 7. nuScenes / 3D 資料集套件

```bash
$ENV/bin/python -m pip install \
    "numba==0.58.1" "llvmlite==0.41.1" \
    "networkx>=2.8,<3.4" "trimesh>=4.0" \
    "lyft_dataset_sdk" "plyfile" "nuscenes-devkit==1.1.9"
```

> nuscenes-devkit 1.1.9 會把 shapely 升到 2.x。VAD 用到的 shapely API 在 2.x 仍可用，但少數已 deprecated 的 helper（如 `cascaded_union`）若觸發要再 patch。

---

## 8. LLaVA / HF stack（要訓 LLaVA 才需要）

```bash
$ENV/bin/python -m pip install \
    "transformers==4.46.3" "tokenizers==0.20.3" \
    "accelerate==0.26.0" "peft==0.13.2" "timm==1.0.24" \
    "safetensors==0.5.3" "huggingface-hub==0.36.2" \
    "regex" "sentencepiece" "protobuf"
```

驗證：
```bash
cd /tmp
$ENV/bin/python -c "
from transformers import AutoConfig, AutoModelForImageTextToText, AutoProcessor
print('LLaVA classes import OK')
"
```

LLaVA-1.5-7b weights 是 public，cache 完整時不需要 token；建議：
```bash
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
```

---

## 9. Runtime patches（執行訓練前必補）

### 9.1 yapf 0.43 移除 `FormatCode(verify=True)` 參數，mmcv 1.7 還在用

```bash
$ENV/bin/python -m pip install "yapf==0.40.1"
```
（**不能**升 ≥ 0.41。）

### 9.2 全專案掃 deprecated numpy aliases

numpy ≥ 1.20 移除 `np.bool / np.int / np.float / np.complex / np.long / np.object`。VAD 與 mmdet3d 多處還在用，會在 data pipeline 第一個 batch 就炸。

```bash
FILES="
  /path/to/VAD/projects/mmdet3d_plugin/datasets/pipelines/transform_3d.py
  /path/to/VAD/projects/mmdet3d_plugin/core/bbox/structures/nuscenes_box.py
  /path/to/VAD/mmdetection3d/mmdet3d/core/evaluation/seg_eval.py
  /path/to/VAD/mmdetection3d/mmdet3d/apis/inference.py
  /path/to/VAD/mmdetection3d/mmdet3d/core/visualizer/image_vis.py
  /path/to/VAD/mmdetection3d/mmdet3d/core/visualizer/open3d_vis.py
  /path/to/VAD/mmdetection3d/mmdet3d/datasets/sunrgbd_dataset.py
  /path/to/VAD/mmdetection3d/mmdet3d/datasets/s3dis_dataset.py
  /path/to/VAD/mmdetection3d/mmdet3d/datasets/scannet_dataset.py
  /path/to/VAD/mmdetection3d/mmdet3d/datasets/pipelines/dbsampler.py
  /path/to/VAD/mmdetection3d/mmdet3d/datasets/pipelines/loading.py
  /path/to/VAD/mmdetection3d/mmdet3d/datasets/pipelines/transforms_3d.py
"
for f in $FILES; do
  sed -i -E 's/\bnp\.bool\b/bool/g;
             s/\bnp\.int\b/int/g;
             s/\bnp\.float\b/float/g;
             s/\bnp\.complex\b/complex/g;
             s/\bnp\.long\b/int/g;
             s/\bnp\.object\b/object/g' "$f"
done
```

### 9.3 mmcv `Scatter.forward` 把 int 傳給 torch 2.7 的 `_get_stream`（後者要 `torch.device`）

`$ENV/lib/python3.10/site-packages/mmcv/parallel/_functions.py` 第 75 行：
```diff
-            streams = [_get_stream(device) for device in target_gpus]
+            streams = [_get_stream(torch.device('cuda', device)) for device in target_gpus]
```

不修這行，`MMDataParallel.scatter` 第一次呼叫就 `AttributeError: 'int' object has no attribute 'type'`。

### 9.4 mmcv `init_process_group` 沒帶 `device_id`（多卡必補）

torch 2.5+ 在 `init_process_group` 沒帶 `device_id` 時會吐警告 `device used by this process is currently unknown. This can potentially cause a hang`，配合 NCCL 2.26.2 在 dual Pro 6000 上會永遠 hang。

`$ENV/lib/python3.10/site-packages/mmcv/runner/dist_utils.py` `_init_dist_pytorch` 函式 cuda 分支：
```diff
     else:
         num_gpus = torch.cuda.device_count()
-        torch.cuda.set_device(rank % num_gpus)
-        dist.init_process_group(backend=backend, **kwargs)
+        local_rank = rank % num_gpus
+        torch.cuda.set_device(local_rank)
+        # 強制覆寫 device_id 避免 NCCL "device unknown" 警告/hang
+        kwargs['device_id'] = torch.device(f'cuda:{local_rank}')
+        dist.init_process_group(backend=backend, **kwargs)
```

改完後刪掉 .pyc：
```bash
rm -f $ENV/lib/python3.10/site-packages/mmcv/runner/__pycache__/dist_utils.*
```

---

### 9.5 多卡專屬：NCCL 升級到 2.27.3 + P2P 強制走 SHM

雙 RTX Pro 6000 Blackwell 在 WRX90 / 主機板 IOMMU+ACS 沒 disable 的情況下，PCIe P2P 會卡或炸 illegal memory access。BIOS 沒辦法調的話，唯一可行的純軟體 workaround 是：

```bash
# 1. NCCL 換 2.27.3（torch 預設 2.26.2 在 sm_120 hang/crash）
$ENV/bin/python -m pip install --upgrade "nvidia-nccl-cu12==2.27.3"

# 2. 訓練時 export 這兩個（強制 NCCL 走 shared memory，繞開 P2P）
export NCCL_P2P_DISABLE=1
export NCCL_IB_DISABLE=1
```

> 我們實測：
> - 預設（2.26.2）：minimal pure-torch 4-byte AllReduce 都 hang
> - 升 2.27.3 但不關 P2P：still hang
> - 升 2.27.3 **+ P2P_DISABLE=1**：✅ 全部 collective OK，VAD multi-GPU 正常開訓練

實機表現對照：

| 設定 | iter time | 樣本/秒 |
| --- | --- | --- |
| 單卡 b=12 + ckpt 開 | 5.84 s | 2.05 |
| 雙卡 b=2 + ckpt 開（smoke）| 1.50 s | 2.67 |

---

## 10. Smoke test

```bash
ENV=$HOME/miniconda3/envs/vad-llava-pro6000
export PATH=$ENV/bin:$PATH
export CUDA_HOME=$ENV
export LD_LIBRARY_PATH=$ENV/lib:$LD_LIBRARY_PATH
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

cd /path/to/VAD
CUDA_VISIBLE_DEVICES=0 timeout 240 $ENV/bin/python tools/train.py \
    projects/configs/VAD/VAD_tiny_e2e_llava.py \
    --no-validate --work-dir ./tmp_smoke \
    --cfg-options data.workers_per_gpu=0 data.samples_per_gpu=1 log_config.interval=1
```

預期 60–80 個 iter 內 loss 從 ~5 降到 ~2–3。實機表現（單卡 batch=1）：
| 模式 | iter time | GPU memory |
| --- | --- | --- |
| `llava_enabled=False` | ~3.3 s | ~4 GB |
| `llava_enabled=True` (LLaVA-1.5-7b fp16 + LoRA) | ~4.5 s | ~19 GB |

---

## 11. 正式訓練

### 11.1 單卡

```bash
ENV=$HOME/miniconda3/envs/vad-llava-pro6000
export PATH=$ENV/bin:$PATH
export CUDA_HOME=$ENV
export LD_LIBRARY_PATH=$ENV/lib:$LD_LIBRARY_PATH
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

CUDA_VISIBLE_DEVICES=0 python tools/train.py \
    projects/configs/VAD/VAD_tiny_e2e_llava.py \
    --launcher none --deterministic \
    --work-dir ./output_llava_v2 \
    --cfg-options data.samples_per_gpu=12 model.llava_enabled=True data.workers_per_gpu=16
```

### 11.2 雙卡 DDP（套用 §9.4 + §9.5 patch / NCCL 設定後）

```bash
ENV=$HOME/miniconda3/envs/vad-llava-pro6000
export PATH=$ENV/bin:$PATH
export CUDA_HOME=$ENV
export LD_LIBRARY_PATH=$ENV/lib:$LD_LIBRARY_PATH
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
# 多卡專屬 NCCL workaround
export NCCL_P2P_DISABLE=1
export NCCL_IB_DISABLE=1

CUDA_VISIBLE_DEVICES=0,1 python -m torch.distributed.run \
    --nproc_per_node=2 --master_port=2333 \
    tools/train.py projects/configs/VAD/VAD_tiny_e2e_llava.py \
    --launcher pytorch --deterministic \
    --work-dir ./output_llava_v2 \
    --cfg-options data.samples_per_gpu=6 model.llava_enabled=True data.workers_per_gpu=8
```

注意 batch 在多卡會 ×nproc，所以 `samples_per_gpu=6` × 2 卡 = global batch 12（跟單卡同）。或設 12 變成 global 24 拉吞吐。

---

## 12. 安全可忽略的警告

- `UserWarning: On January 1, 2023, MMCV will release v2.0.0 ...`：mmcv 1.x 自帶通知，跟版本選擇有關。
- `FutureWarning: torch.cuda.amp.autocast(...) is deprecated`：mmcv 1.7 的 autocast 寫法在 torch 2.5+ 被換 API 名，但功能仍正常。
- `NumbaDeprecationWarning: 'nopython' keyword argument was not supplied`：numba 0.58 對未來行為的提醒。
- 各種 `Tensor.type() is deprecated`：mmcv ops C++ 端 build 時印的警告，不影響執行。

---

## 13. 已知不影響但可優化的點

- `mmcv.parallel` / `mmcv.runner` 整套在 mmcv 2.0 後移除；目前 VAD 還是靠 1.7 跑得起來，但這條路已不被維護。長期遷移到 mmcv 2.x 需要大改 VAD 程式。
- 如果之後升 torch 2.8+ 再撞編譯問題，c7w fork 可能也跟不上，要再加 patch。
- yapf 0.40 ↔ mmcv 1.7 的 `FormatCode(verify=)` 相容性是脆的。如果 pip resolver 把 yapf 升上去要記得鎖。

---

## 13.5 試過但**不能用**的速度優化（避免重蹈覆轍）

跑訓練時很容易想到的兩個優化，在這個 stack 上**直接會炸**：

### A. Fused AdamW（`fused=True` in optimizer config）

**症狀**：

```
File ".../torch/optim/adam.py", line 591, in _multi_tensor_adam
    assert grad_scale is None and found_inf is None
AssertionError
```

**原因**：torch 2.7 的 fused AdamW dispatch 邏輯有 bug：當 fused 條件不滿足時 (例如 paramwise_cfg 多 group 或 mixed dtypes)，會 fallback 到 `_multi_tensor_adam`，但 fused init 已經把 `_step_supports_amp_scaling=True` 設好，GradScaler 仍然把 `grad_scale`/`found_inf` 傳給 optimizer.step()，撞 multi_tensor 的 assert。

`fused=True, foreach=False` 也救不了（fallback 仍然走 multi_tensor）。

**結論**：torch 2.7 + Fp16OptimizerHook + paramwise_cfg 不要開 `fused=True`。要等 torch 2.8+ 修了再說。

### B. 關掉 LLaVA gradient checkpointing（`llava_gradient_checkpointing=False`）

**症狀**：first iter 進入後 GPU 還沒到全速 forward，**process 進入軟卡**：CPU 100%、GPU 0% util、stdout 無新內容、`SIGKILL` 都殺不掉。

**原因**：batch=12 + grad_ckpt off → activation 一次性要 ~50 GB（32 layers × ~1.5 GB），加上 14 GB LLaVA 權重 + 5 GB VAD = **~70 GB**。雖然還在 96 GB 範圍，但 **cudaMallocAsync 在這種接近上限的情境下會在 user-space spin loop 等記憶體整理**，看起來就像 hang。

**workaround 嘗試**：
- 加 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` + 把 batch 拉到 16（91 GB 估算）：依然軟卡。
- 把 batch 降到 8 + grad_ckpt off：理論上 ~50 GB 應該夠，但沒實測。

**結論**：**batch ≥ 12 + LLaVA-7b ＋ grad_ckpt off** 在這台機器不可行。grad_ckpt 留 True，吞吐損失約 30%，換得穩定。

---

## 14. 一鍵摘要 — 哪些檔案被改過

| 檔案 | 改動 |
| --- | --- |
| `mmdetection3d/setup.py` | spconv `-std=c++14` → `c++17` |
| `mmdetection3d/requirements/runtime.txt` | 放寬 numba/numpy/networkx/trimesh |
| `mmdetection3d/mmdet3d/ops/{knn,gather_points,ball_query,furthest_point_sample,group_points,interpolate}/src/*.cpp` | 移除 `<THC/THC.h>` 與 `extern THCState *state;` |
| `mmdetection3d/mmdet3d/__init__.py` | mmcv 上限 1.4.0 → 1.7.2 |
| `mmdetection3d/mmdet3d/ops/spconv/conv.py` | 10 個 `register_module()` 加 `force=True` |
| `mmdetection3d/mmdet3d/datasets/pipelines/data_augment_utils.py` | `numba.errors` → `numba.core.errors` |
| `projects/mmdet3d_plugin/datasets/pipelines/transform_3d.py`, `projects/mmdet3d_plugin/core/bbox/structures/nuscenes_box.py` | 清掉 `np.bool/int/float/long/object` |
| `mmdetection3d/mmdet3d/{core/evaluation/seg_eval.py, apis/inference.py, core/visualizer/{image_vis,open3d_vis}.py, datasets/{sunrgbd,s3dis,scannet}_dataset.py, datasets/pipelines/{dbsampler,loading,transforms_3d}.py}` | 同上 |
| `$CONDA_PREFIX/lib/python3.10/site-packages/mmcv/parallel/_functions.py` | `_get_stream(device)` → `_get_stream(torch.device('cuda', device))` |
| `$CONDA_PREFIX/lib/python3.10/site-packages/yapf` | 整個套件降版 → 0.40.1 |
| **`mmdetection3d/mmdet3d/datasets/nuscenes_dataset.py`** | 多卡專屬：強制 `eval_detection_configs.class_names = list(...)` 解 dict_keys pickle 問題 |
| **`$CONDA_PREFIX/lib/python3.10/site-packages/mmcv/runner/dist_utils.py`** | 多卡專屬：`init_process_group` 強制帶 `device_id` 解 NCCL hang |
| **`$CONDA_PREFIX/lib/python3.10/site-packages/nvidia/nccl/`** | 多卡專屬：升級 `nvidia-nccl-cu12` 2.26.2 → 2.27.3 |
