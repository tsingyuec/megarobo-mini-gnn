# 图神经网络简要实现（GCN）

基于 [Kipf & Welling, 2017](https://arxiv.org/abs/1609.02907) 的 **图卷积网络（GCN）** 纯 PyTorch 实现，在经典引文网络节点分类任务上训练。

## 结构

| 文件 | 说明 |
|------|------|
| `gnn/layers.py` | `GCNConv`：对称归一化邻接 + 邻居聚合 |
| `gnn/model.py` | 两层 GCN 分类器 |
| `train.py` | 在 Planetoid 数据集（Cora / CiteSeer / PubMed）上训练 |

## 环境

```bash
pip install -r requirements.txt
```

## 训练

默认在 **Cora** 上训练 200 轮：

```bash
python train.py
```

其他数据集与超参：

```bash
python train.py --dataset CiteSeer --epochs 300 --hidden 32
```

典型结果（单种子）：Cora 测试准确率约 **81%–82%**（与论文量级一致）。

## 任务说明

**节点分类**：每个节点是论文，边为引用关系；用节点词袋特征预测论文主题类别。仅使用 `train_mask` 上的标签训练，在 `val_mask` / `test_mask` 上评估。