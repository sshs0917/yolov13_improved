<p align="center">
  <img src="assets/icon.png" width="110" />
</p>

# yolov13_improved

本仓库用于目标检测实验与复现，核心基于 Ultralytics 框架，并集成了 YOLOv13 系列模型配置（`ultralytics/cfg/models/v13/`）。为控制仓库体积，数据集与训练权重（`.pt`）不随仓库提供，仅保留训练/推理脚本与模型配置；训练产物默认输出至 `runs/`。

## 项目内容

- YOLOv13 模型配置文件：`ultralytics/cfg/models/v13/`
- 数据集目录约定（YOLO 标注格式，需自行准备）：`Broiler/`
- 训练脚本：`train.py`
- 推理/评估脚本：`infter.py`
- 训练结果与权重（训练后生成）：`runs/detect/*/weights/best.pt`
- 其他数据处理脚本：`split_hixray_dataset.py`

## 环境安装

建议使用 Python 3.10/3.11，并准备好与本机 CUDA 匹配的 PyTorch。

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -U pip
pip install -r requirements.txt
pip install -e .
```

说明：

- `requirements.txt` 中包含 `flash_attn` 的 Linux wheel（第 3 行）。在 Windows 环境下通常无法直接安装，可先删除/注释该行再安装依赖。
- 也可以直接按 Ultralytics 的依赖方式安装（`pip install -e .` 会读取 `pyproject.toml` 的依赖）。

## 数据集（Broiler）

本仓库不包含 Broiler 数据集的图片与标签，请自行准备数据集并按以下目录结构放置（或使用你自己的数据目录，并在 `data.yaml` 中正确填写路径）：

- 图片：`Broiler/images/{train,val,test}/`
- 标签：`Broiler/labels/{train,val,test}/`

### 数据配置 YAML

Ultralytics 训练/验证需要一个数据配置 YAML。你需要自行创建该文件（例如放在 `Broiler/data.yaml`），其 `train/val/test` 路径需要与实际目录结构一致。推荐的配置如下（示例）：

```yaml
path: Broiler
train: images/train
val: images/val
test: images/test

names:
  0: broiler
```

你可以将以上内容保存为 `Broiler/data.yaml`，或在训练命令中指向你自己的数据 YAML。

## 训练

### 方式 1：命令行训练（推荐）

```bash
yolo detect train ^
  model=ultralytics/cfg/models/v13/yolov13_C3k2_DCNv4_Dysample13.yaml ^
  data=path/to/data.yaml ^
  epochs=300 ^
  imgsz=640 ^
  batch=32 ^
  device=0
```

训练输出默认保存在 `runs/detect/train*/`，权重在 `runs/detect/train*/weights/`。

### 方式 2：Python 训练

```python
from ultralytics import YOLO

model = YOLO("ultralytics/cfg/models/v13/yolov13_C3k2_DCNv4_Dysample13.yaml")
model.train(
    data="path/to/data.yaml",
    epochs=300,
    imgsz=640,
    batch=32,
    device="0",
)
```

## 验证 / 测试

```bash
yolo detect val model=path/to/best.pt data=path/to/data.yaml split=test imgsz=640 device=0
```

## 推理

### 对文件夹批量推理

```bash
yolo detect predict model=path/to/best.pt source=Broiler/images/test save=True save_txt=True save_conf=True
```

### Python 推理示例

```python
from ultralytics import YOLO

model = YOLO("path/to/best.pt")
results = model.predict(source="Broiler/images/test", save=True, save_txt=True, save_conf=True, imgsz=640, conf=0.25)
```

### 使用 infter.py

`infter.py` 内包含批量推理与评估函数示例（例如 `batch_inference()`、`evaluate_model()`），可按需修改其中的权重路径与数据 YAML 路径后直接运行：

```bash
python infter.py
```

## 导出

```bash
yolo export model=path/to/best.pt format=onnx
```

## 参考与致谢

- Ultralytics YOLO：<https://github.com/ultralytics/ultralytics>
- YOLOv13（论文与开源实现）：<https://arxiv.org/abs/2506.17733>

## License

本仓库代码遵循仓库内 [LICENSE](LICENSE) 约束；其中 Ultralytics 部分为 AGPL-3.0。请在使用与分发前确认合规性。
