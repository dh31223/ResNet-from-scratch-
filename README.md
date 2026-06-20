# Classify Leaves - ResNet34

手写 ResNet34 对 176 种树叶进行分类，基于 [Kaggle Classify-Leaves](https://www.kaggle.com/c/classify-leaves) 竞赛数据集。

## **ResNet 论文**
[Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385) — He, Zhang, Ren & Sun (2015)

>基于 [Kaggle >Classify-Leaves](https://www.kaggle.com/c/classify-leaves) 竞赛数据集。

## 项目结构

```
classify-leaves-ResNet/
├── model.py          # BasicBlock + ResNet34 模型定义
├── dataset.py        # 自定义 Dataset + 标签映射
├── transforms.py     # 数据增强
├── train.py          # 训练脚本
├── data/
│   └── data.csv      # 图片路径与标签
└── ResNetStruct/
    ├── Residual_Struct.png
    └── ResNet_Struct.png
```

## 模型

从零手写的 ResNet34，实现了：

- **BasicBlock** — 两个 3×3 卷积 + 残差连接，支持 stride 下采样和 shortcut 维度对齐
- **ResNet34** — 4 个 layer（[3, 4, 6, 3] 个 block），stem（7×7 卷积 + maxpool）+ avgpool + fc

模型结构图见 `ResNetStruct/`。

## 数据集

- **任务**: 176 类树叶分类
- **输入**: 3 × 224 × 224 RGB 图像

## 训练

```bash
python train.py
```

训练参数可在 `train.py` 中修改：

| 参数 | 默认值 |
|------|--------|
| epochs | 3 |
| learning_rate | 1e-3 |
| batch_size | 64 |
| optimizer | AdamW |
| loss | CrossEntropyLoss (label_smoothing=0.1) |

## 数据增强

训练时使用了：

- RandomHorizontalFlip (p=0.3)
- RandomVerticalFlip (p=0.3)
- RandomResizedCrop (224×224)
- RandomRotation (±30°)

## 依赖

- PyTorch >= 2.0
- torchvision
- pandas
- scikit-learn
