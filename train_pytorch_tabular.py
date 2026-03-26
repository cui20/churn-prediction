import argparse
import os
import random
from dataclasses import dataclass, asdict
from typing import List, Tuple

import joblib
import numpy as np
import pandas as pd


def _try_import_torch():
    try:
        import torch  # noqa: F401
        import torch.nn as nn  # noqa: F401
        import torch.nn.functional as F  # noqa: F401
        from torch.utils.data import DataLoader, Dataset  # noqa: F401

        return True
    except Exception as e:
        raise RuntimeError(
            "导入 torch 失败。请先安装依赖：\n"
            "pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu\n"
            "或在你环境中按需安装 GPU 版本。\n"
            f"原始错误：{type(e).__name__}: {e}"
        )


def _select_device():
    import torch

    if torch.cuda.is_available():
        return torch.device("cuda")
    # Mac 上通常是 MPS
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    import torch

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def map_churn(series: pd.Series) -> pd.Series:
    # label: Yes -> 1, No -> 0
    return series.map({"No": 0, "Yes": 1}).astype(int)


def infer_feature_columns(train_df: pd.DataFrame, id_col: str, target_col: str) -> List[str]:
    return [c for c in train_df.columns if c not in [id_col, target_col]]


def split_train_val(
    X_df: pd.DataFrame,
    y: np.ndarray,
    val_ratio: float,
    seed: int,
) -> Tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray]:
    from sklearn.model_selection import train_test_split

    X_tr, X_val, y_tr, y_val = train_test_split(
        X_df,
        y,
        test_size=val_ratio,
        random_state=seed,
        shuffle=True,
        stratify=y,
    )
    return X_tr, X_val, y_tr, y_val


def build_preprocessor(
    numeric_cols: List[str],
    categorical_cols: List[str],
):
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    # 兼容新旧 sklearn：sparse_output / sparse
    try:
        ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        ohe = OneHotEncoder(handle_unknown="ignore", sparse=False)

    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", ohe),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, numeric_cols),
            ("cat", categorical_pipe, categorical_cols),
        ],
        remainder="drop",
        # 输出为 dense，便于直接喂给 MLP
        verbose_feature_names_out=False,
    )
    return preprocessor


def to_numpy_float32(x) -> np.ndarray:
    # sklearn transform 输出可能是 ndarray 或 sparse matrix
    if hasattr(x, "toarray"):
        x = x.toarray()
    return np.asarray(x, dtype=np.float32)


class TabularDataset:
    # 为避免引入 torch.utils.data 的 import 时机问题，Dataset 类在脚本里晚些导入 torch。
    pass


def build_torch_components():
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, Dataset

    return torch, nn, DataLoader, Dataset


class TabularDatasetImpl:
    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = X
        self.y = y


def build_datasets_and_loaders(
    torch_mod,
    DatasetClass,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    batch_size: int,
):
    class _DS(DatasetClass):
        def __init__(self, X, y):
            self.X = X
            self.y = y

        def __len__(self):
            return self.X.shape[0]

        def __getitem__(self, idx):
            return self.X[idx], self.y[idx]

    train_ds = _DS(X_tr, y_tr)
    val_ds = _DS(X_val, y_val)

    from torch.utils.data import DataLoader

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, drop_last=False)
    return train_loader, val_loader


class TabularMLP:
    pass


def build_model_class():
    import torch.nn as nn

    class TabularMLP(nn.Module):
        def __init__(self, input_dim: int, hidden_dims: List[int], dropout: float, use_batchnorm: bool):
            super().__init__()
            layers = []
            in_dim = input_dim
            for h in hidden_dims:
                layers.append(nn.Linear(in_dim, h))
                if use_batchnorm:
                    layers.append(nn.BatchNorm1d(h))
                layers.append(nn.ReLU())
                if dropout and dropout > 0:
                    layers.append(nn.Dropout(dropout))
                in_dim = h
            layers.append(nn.Linear(in_dim, 1))  # 输出 logits
            self.net = nn.Sequential(*layers)

        def forward(self, x):
            return self.net(x)  # [B, 1]

    return TabularMLP


def train_one_epoch(
    torch_mod,
    model,
    loader,
    optimizer,
    criterion,
    device,
):
    model.train()
    running_loss = 0.0
    n = 0

    import torch

    for xb, yb in loader:
        xb = xb.to(device=device, dtype=torch.float32)
        yb = yb.to(device=device, dtype=torch.float32)

        optimizer.zero_grad(set_to_none=True)
        logits = model(xb).squeeze(1)  # [B]
        loss = criterion(logits, yb)
        loss.backward()
        optimizer.step()

        bs = xb.size(0)
        running_loss += loss.item() * bs
        n += bs

    return running_loss / max(n, 1)


def evaluate(model, loader, criterion, device):
    model.eval()
    import torch
    from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

    losses = []
    all_y = []
    all_probs = []

    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device=device, dtype=torch.float32)
            yb = yb.to(device=device, dtype=torch.float32)

            logits = model(xb).squeeze(1)
            loss = criterion(logits, yb)
            losses.append(loss.item() * xb.size(0))

            probs = torch.sigmoid(logits).detach().cpu().numpy()
            all_probs.append(probs)
            all_y.append(yb.detach().cpu().numpy())

    total_loss = float(np.sum(losses) / max(len(loader.dataset), 1))
    y_true = np.concatenate(all_y).astype(int)
    probs = np.concatenate(all_probs)

    # AUC 在单一类别时会报错；这里做保护
    try:
        auc = float(roc_auc_score(y_true, probs))
    except Exception:
        auc = float("nan")

    preds = (probs >= 0.5).astype(int)
    acc = float(accuracy_score(y_true, preds))
    f1 = float(f1_score(y_true, preds, zero_division=0))
    return total_loss, auc, acc, f1


def export_submission(
    preprocessor,
    torch_mod,
    model,
    test_df: pd.DataFrame,
    feature_cols: List[str],
    id_col: str,
    template_submission_csv: str,
    output_csv: str,
    device,
    batch_size: int,
):
    import torch

    model.eval()

    test_ids = test_df[id_col].values
    X_test = test_df[feature_cols].copy()
    X_test_tr = to_numpy_float32(preprocessor.transform(X_test))

    # 分批推理避免占用过多内存
    preds_list = []
    with torch.no_grad():
        for start in range(0, X_test_tr.shape[0], batch_size):
            end = min(start + batch_size, X_test_tr.shape[0])
            xb = torch.tensor(X_test_tr[start:end], dtype=torch.float32, device=device)
            logits = model(xb).squeeze(1)
            probs = torch.sigmoid(logits).detach().cpu().numpy()
            preds = (probs >= 0.5).astype(int)
            preds_list.append(preds)

    churn_pred = np.concatenate(preds_list)
    sub = pd.DataFrame({id_col: test_ids, "Churn": churn_pred.astype(int)})
    # 如果评测脚本要求严格按样例顺序排列，按模板对齐 id 顺序
    if template_submission_csv and os.path.exists(template_submission_csv):
        tmpl = pd.read_csv(template_submission_csv)
        sub = sub.set_index(id_col).loc[tmpl[id_col]].reset_index()
    sub.to_csv(output_csv, index=False)


@dataclass
class Config:
    train_csv: str = "train.csv"
    test_csv: str = "test.csv"
    output_csv: str = "submission.csv"

    id_col: str = "id"
    target_col: str = "Churn"

    # 训练超参数
    learning_rate: float = 2e-3
    batch_size: int = 1024
    epochs: int = 30
    weight_decay: float = 1e-3
    hidden_dims: Tuple[int, ...] = (256, 128)
    dropout: float = 0.3
    use_batchnorm: bool = True

    # 评估与早停
    val_split_ratio: float = 0.2
    early_stopping_patience: int = 5
    early_stopping_min_delta: float = 1e-4

    # 数据处理
    seed: int = 42

    # 保存路径
    model_save_path: str = "best_model.pt"
    preprocessor_save_path: str = "preprocessor.joblib"

    # 性能相关
    batch_size_infer: int = 2048


def main():
    _try_import_torch()

    parser = argparse.ArgumentParser()
    parser.add_argument("--train_csv", type=str, default="train.csv")
    parser.add_argument("--test_csv", type=str, default="test.csv")
    parser.add_argument("--output_csv", type=str, default="submission.csv")
    parser.add_argument("--model_save_path", type=str, default="best_model.pt")
    parser.add_argument("--preprocessor_save_path", type=str, default="preprocessor.joblib")
    parser.add_argument(
        "--template_submission_csv",
        type=str,
        default="sample_submission.csv",
        help="用于对齐输出行顺序（如果评测要求）",
    )

    # 可按需覆盖训练超参
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=1024)
    parser.add_argument("--learning_rate", type=float, default=2e-3)
    parser.add_argument("--hidden_dims", type=str, default="256,128")
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--use_batchnorm", action="store_true")
    parser.add_argument("--no_batchnorm", action="store_true")

    parser.add_argument("--val_split_ratio", type=float, default=0.2)
    parser.add_argument("--early_stopping_patience", type=int, default=5)

    args = parser.parse_args()

    cfg = Config(
        train_csv=args.train_csv,
        test_csv=args.test_csv,
        output_csv=args.output_csv,
        model_save_path=args.model_save_path,
        preprocessor_save_path=args.preprocessor_save_path,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
    )
    hidden_dims = tuple(int(x.strip()) for x in args.hidden_dims.split(",") if x.strip())
    cfg = cfg.__class__(**{**asdict(cfg), "hidden_dims": hidden_dims})
    cfg.dropout = args.dropout
    if args.use_batchnorm:
        cfg.use_batchnorm = True
    if args.no_batchnorm:
        cfg.use_batchnorm = False
    cfg.val_split_ratio = args.val_split_ratio
    cfg.early_stopping_patience = args.early_stopping_patience

    print("Config:", cfg)
    seed_everything(cfg.seed)
    device = _select_device()
    print("Device:", device)

    # ========== 读取数据 ==========
    train_df = pd.read_csv(cfg.train_csv)
    test_df = pd.read_csv(cfg.test_csv)

    # ========== 选择列 ==========
    numeric_cols = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]
    all_feature_cols = infer_feature_columns(train_df, cfg.id_col, cfg.target_col)
    # 防御：如果数据里列顺序/列缺失，动态适配
    numeric_cols = [c for c in numeric_cols if c in all_feature_cols]
    categorical_cols = [c for c in all_feature_cols if c not in numeric_cols]

    # ========== 数值清洗 ==========
    for col in numeric_cols:
        train_df[col] = pd.to_numeric(train_df[col], errors="coerce")
        test_df[col] = pd.to_numeric(test_df[col], errors="coerce")

    y = map_churn(train_df[cfg.target_col]).values.astype(int)
    X_df = train_df.drop(columns=[cfg.id_col, cfg.target_col])

    feature_cols = list(X_df.columns)
    X_tr_df, X_val_df, y_tr, y_val = split_train_val(
        X_df,
        y,
        val_ratio=cfg.val_split_ratio,
        seed=cfg.seed,
    )

    # ========== 预处理器 ==========
    preprocessor = build_preprocessor(
        numeric_cols=[c for c in numeric_cols if c in feature_cols],
        categorical_cols=[c for c in categorical_cols if c in feature_cols],
    )

    # 仅在训练划分上 fit，避免验证泄漏
    preprocessor.fit(X_tr_df)

    X_tr = to_numpy_float32(preprocessor.transform(X_tr_df))
    X_val = to_numpy_float32(preprocessor.transform(X_val_df))

    # ========== PyTorch 训练 ==========
    torch, _, DataLoader, Dataset = build_torch_components()
    TabularMLPModel = build_model_class()
    model = TabularMLPModel(
        input_dim=X_tr.shape[1],
        hidden_dims=list(cfg.hidden_dims),
        dropout=cfg.dropout,
        use_batchnorm=cfg.use_batchnorm,
    ).to(device)

    # 损失函数（处理类别不均衡）
    pos = float(np.sum(y_tr == 1))
    neg = float(np.sum(y_tr == 0))
    if pos <= 0:
        pos_weight = 1.0
    else:
        pos_weight = neg / pos

    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight], device=device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)

    # 数据加载
    train_loader, val_loader = build_datasets_and_loaders(
        torch_mod=torch,
        DatasetClass=Dataset,
        X_tr=X_tr,
        y_tr=y_tr.astype(np.float32),
        X_val=X_val,
        y_val=y_val.astype(np.float32),
        batch_size=cfg.batch_size,
    )

    best_auc = -1e9
    best_epoch = -1
    bad_epochs = 0

    for epoch in range(1, cfg.epochs + 1):
        tr_loss = train_one_epoch(torch, model, train_loader, optimizer, criterion, device)
        val_loss, val_auc, val_acc, val_f1 = evaluate(model, val_loader, criterion, device)

        print(
            f"Epoch {epoch:02d} | train_loss={tr_loss:.5f} | val_loss={val_loss:.5f} | "
            f"val_auc={val_auc:.5f} | val_acc={val_acc:.5f} | val_f1={val_f1:.5f}"
        )

        # 早停与最佳模型保存：依据 val_auc
        improved = (val_auc == val_auc) and (val_auc > best_auc + cfg.early_stopping_min_delta)
        if improved:
            best_auc = val_auc
            best_epoch = epoch
            bad_epochs = 0
            payload = {
                "model_state_dict": model.state_dict(),
                "input_dim": X_tr.shape[1],
                "config": asdict(cfg),
            }
            torch.save(payload, cfg.model_save_path)
            joblib.dump(preprocessor, cfg.preprocessor_save_path)
        else:
            bad_epochs += 1
            if bad_epochs >= cfg.early_stopping_patience:
                print(f"Early stopping triggered. Best epoch={best_epoch}, best_auc={best_auc:.6f}")
                break

    # ========== 推理与导出 ==========
    print("Loading best model and preprocessor...")
    checkpoint = torch.load(cfg.model_save_path, map_location=device)
    preprocessor = joblib.load(cfg.preprocessor_save_path)

    model = TabularMLPModel(
        input_dim=checkpoint["input_dim"],
        hidden_dims=list(checkpoint["config"]["hidden_dims"]),
        dropout=checkpoint["config"]["dropout"],
        use_batchnorm=checkpoint["config"]["use_batchnorm"],
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])

    # 对齐列：test 特征必须和训练特征列一致
    for col in numeric_cols:
        if col in test_df.columns:
            test_df[col] = pd.to_numeric(test_df[col], errors="coerce")

    export_submission(
        preprocessor=preprocessor,
        torch_mod=torch,
        model=model,
        test_df=test_df,
        feature_cols=feature_cols,
        id_col=cfg.id_col,
        template_submission_csv=args.template_submission_csv,
        output_csv=cfg.output_csv,
        device=device,
        batch_size=cfg.batch_size_infer,
    )

    print(f"Saved submission to: {cfg.output_csv}")


if __name__ == "__main__":
    main()

