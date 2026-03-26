客户流失预测 | Churn Prediction
基于 PyTorch 实现的结构化数据二分类项目，专为客户流失预测场景设计，完整覆盖数据预处理→模型训练→交叉验证→集成推理→提交文件生成全流程，既适配 Kaggle 等数据竞赛场景，也可直接用于企业级客户流失分析业务。
✨ 项目特性
🔧 全流程自动化：一站式完成数据清洗、特征工程、模型训练、验证与结果导出，开箱即用
🧠 优化的模型架构：带残差连接的 MLP 网络，缓解深层网络退化问题，大幅提升结构化数据的特征拟合能力
⚖️ 不平衡数据专项优化：针对客户流失场景正负样本不均衡问题，提供 Focal Loss 损失函数 + SMOTE 过采样双重解决方案
📊 稳健的验证策略：K 折分层交叉验证 + 多模型集成推理，显著提升结果的泛化性与稳定性，避免单模结果波动
🧹 业务级特征工程：自动特征类型识别、基于业务逻辑的缺失值填充、低方差特征过滤，适配各类结构化表格数据
📱 多环境兼容：原生支持命令行运行、Jupyter Notebook 运行，自动适配 CPU/GPU/MPS（Apple Silicon）设备
📝 完善的工程化设计：全流程日志记录、惰性导入避免依赖报错、早停机制防止过拟合、超参数全可配置
📁 项目目录结构
plaintext
churn-prediction/
├── churn_prediction.py    # 主程序代码（核心训练与推理逻辑）
├── .gitignore             # Git忽略文件配置（排除数据集、模型、环境文件）
├── README.md              # 项目说明文档（本文件）
├── requirements.txt       # 项目依赖清单
├── train.csv              # 训练数据集（可选，不上传Git）
├── test.csv               # 测试数据集（可选，不上传Git）
├── sample_submission.csv  # 提交结果模板（可选，不上传Git）
├── models/                # 训练好的模型保存目录（自动生成，不上传Git）
├── preprocessors/         # 数据预处理器保存目录（自动生成，不上传Git）
└── churn_prediction.log   # 训练过程日志文件（自动生成，不上传Git）
🛠️ 环境安装
1. 基础依赖安装
bash
运行
pip install -r requirements.txt
2. PyTorch 安装
根据你的设备环境，选择对应的 PyTorch 安装命令：
CPU 版本（无独立显卡）
bash
运行
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
GPU 版本（NVIDIA 显卡，CUDA 12.1）
bash
运行
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
其他版本请参考 PyTorch 官方安装指南
requirements.txt 内容
txt
pandas>=1.5.0
numpy>=1.21.0
scikit-learn>=1.0.0
joblib>=1.1.0
imbalanced-learn>=0.10.0
🚀 快速开始
方式 1：命令行运行（推荐）
基础运行（使用默认参数）
确保train.csv、test.csv、sample_submission.csv在项目根目录下，直接执行：
bash
运行
python churn_prediction.py
自定义参数运行
可通过命令行参数灵活调整训练配置，示例：
bash
运行
# 3折交叉验证，20轮训练，关闭SMOTE过采样，自定义输出文件名
python churn_prediction.py \
  --k_folds 3 \
  --epochs 20 \
  --no_smote \
  --output_csv submission_csv2.csv
方式 2：Jupyter Notebook 运行
python
运行
# 1. 导入主函数和配置类
from churn_prediction import main, Config

# 2. 自定义配置（按需修改，不修改的参数使用默认值）
my_config = Config(
    epochs=20,          # 训练轮次
    k_folds=3,          # 交叉验证折数
    learning_rate=5e-4, # 学习率
    output_csv="submission_csv2.csv", # 输出文件名
    use_smote=False     # 是否开启SMOTE过采样
)

# 3. 运行训练与推理
main(my_config)
⚙️ 核心配置说明
所有可配置参数均在Config类中定义，核心参数如下：
表格
参数分类	参数名	默认值	说明
数据路径	train_csv	train.csv	训练数据集路径
test_csv	test.csv	测试数据集路径
output_csv	submission.csv	最终提交文件路径
训练超参	epochs	50	最大训练轮次
batch_size	1024	批次大小
learning_rate	1e-3	学习率
hidden_dims	(256,128,64)	MLP 隐藏层维度
dropout	0.3	Dropout 概率
use_batchnorm	True	是否使用批归一化
验证策略	k_folds	5	交叉验证折数
early_stopping_patience	8	早停耐心值
不平衡优化	use_focal_loss	True	是否使用 Focal Loss
use_smote	True	是否使用 SMOTE 过采样
focal_gamma	2.0	Focal Loss 聚焦系数
📚 核心技术原理
1. 特征工程
自动特征类型识别：自动区分数值型与类别型特征，兼容任意结构化表格数据
业务级缺失值填充：针对TotalCharges总费用字段，使用「月费 × 在网时长」的业务逻辑填充，比通用中位数填充更贴合业务场景
低方差特征过滤：自动去除几乎无变化的冗余特征，降低维度，减少过拟合风险
标准化与独热编码：数值型特征标准化，类别型特征独热编码，适配神经网络输入要求
2. 模型架构
采用带残差连接的多层感知机（Residual MLP）：
基础结构：线性层 → 批归一化 → ReLU 激活 → Dropout
残差块：在维度一致的隐藏层间加入残差连接，解决深层网络梯度消失 / 退化问题
输出层：单神经元输出 logits，配合 Sigmoid 函数得到流失概率
3. 不平衡数据处理
针对客户流失场景中「流失客户占比低」的典型不平衡问题，采用双重优化：
算法层面：Focal Loss 损失函数，降低易分样本的权重，聚焦难分的流失客户样本
数据层面：SMOTE 过采样，对训练集中的少数类（流失客户）进行合成采样，平衡正负样本分布
4. 训练与验证策略
优化器：AdamW 优化器，带权重衰减，缓解过拟合
学习率调度：ReduceLROnPlateau 自适应学习率，验证集指标不提升时自动降低学习率
早停机制：验证集 AUC 连续多轮不提升时停止训练，保存最优模型，避免过拟合
K 折交叉验证：分层 K 折划分保证每折正负样本分布一致，最终集成多折模型的预测结果，提升泛化性
📊 结果输出
运行完成后，会自动生成以下内容：
提交文件：output_csv指定的 CSV 文件，格式为id,Churn，可直接用于竞赛提交
模型文件：models/目录下保存每折的最优模型权重
预处理器文件：preprocessors/目录下保存每折的数据预处理器
日志文件：churn_prediction.log记录完整的训练过程、配置参数与指标结果
🔮 后续优化方向
超参数自动化调优：集成 Optuna 框架，自动搜索最优超参数组合
模型架构扩展：支持 TabNet、FT-Transformer、GBDT 等更适配表格数据的模型
特征工程深化：新增特征交叉、分桶、特征重要性筛选等进阶操作
模型可解释性：集成 SHAP/LIME 工具，分析特征对流失预测的影响，输出业务洞察
多模型融合：实现神经网络与树模型（XGBoost/LightGBM）的 Stacking 融合，进一步提升精度
