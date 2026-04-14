# 病理统一模型
## 项目结构

```
├── dataset/              # 数据集目录
├── script2/              # 训练和测试脚本
│   ├── test.py           # 测试脚本
│   └── train.py          # 训练脚本
├── dataset.py            # 数据集处理模块
├── dataset2.py           
└── utils.py              
```

### 模型训练

运行训练脚本：

```bash
python script2/train.py
```

训练过程中，模型会自动：
- 加载数据集
- 进行数据增强
- 训练模型
- 验证模型性能
- 保存最佳模型

### 模型测试

运行测试脚本：

```bash
python script2/test.py
```
