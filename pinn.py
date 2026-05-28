import argparse
import os
import random
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


FEATURE_COLUMNS = [
    "driving_voltage",
    "driving_frequency",
    "dielectric_constant",
    "dielectric_thickness_um",
    "plate_gap_um",
    "viscosity_mpa_s",
    "surface_tension_mn_m",
    "contact_angle_hysteresis_deg",
]

TARGET_COLUMNS = [
    "contact_angle_deg",
    "ewod_force_n",
    "droplet_speed_mm_s",
    "mixing_efficiency",
]

RAW_COLUMN_NAMES = FEATURE_COLUMNS + TARGET_COLUMNS


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class TensorScaler:
    def __init__(self, scaler: StandardScaler, device: torch.device):
        self.mean = torch.tensor(scaler.mean_, dtype=torch.float32, device=device)
        self.scale = torch.tensor(scaler.scale_, dtype=torch.float32, device=device)

    def transform(self, values: torch.Tensor) -> torch.Tensor:
        return (values - self.mean) / self.scale

    def inverse_transform(self, values: torch.Tensor) -> torch.Tensor:
        return values * self.scale + self.mean


class ForwardPINN(nn.Module):
    def __init__(self, input_dim: int, output_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
            nn.Dropout(0.03),
            nn.Linear(64, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
            nn.Linear(64, 32),
            nn.SiLU(),
            nn.Linear(32, output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)



def _xlsx_col_index(cell_ref: str) -> int:
    letters = "".join(ch for ch in cell_ref if ch.isalpha())
    index = 0
    for ch in letters:
        index = index * 26 + (ord(ch.upper()) - ord("A") + 1)
    return index - 1


def read_xlsx_without_openpyxl(path: Path) -> pd.DataFrame:
    ns = {"a": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with zipfile.ZipFile(path) as zf:
        shared = []
        if "xl/sharedStrings.xml" in zf.namelist():
            root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            for si in root.findall("a:si", ns):
                texts = [node.text or "" for node in si.findall(".//a:t", ns)]
                shared.append("".join(texts))

        sheet_name = "xl/worksheets/sheet1.xml"
        root = ET.fromstring(zf.read(sheet_name))
        rows = []
        for row in root.findall(".//a:sheetData/a:row", ns):
            values = []
            for cell in row.findall("a:c", ns):
                ref = cell.attrib.get("r", "A1")
                col_idx = _xlsx_col_index(ref)
                while len(values) <= col_idx:
                    values.append(None)

                cell_type = cell.attrib.get("t")
                value_node = cell.find("a:v", ns)
                inline_node = cell.find("a:is/a:t", ns)
                if cell_type == "s" and value_node is not None:
                    values[col_idx] = shared[int(value_node.text)]
                elif inline_node is not None:
                    values[col_idx] = inline_node.text
                elif value_node is not None:
                    values[col_idx] = value_node.text
                else:
                    values[col_idx] = None
            rows.append(values)
    return pd.DataFrame(rows)

def load_dataset(data_path: Path) -> pd.DataFrame:
    if not data_path.exists():
        raise FileNotFoundError(f"Data file not found: {data_path}")

    try:
        df = pd.read_excel(data_path)
    except ImportError:
        print("openpyxl is not installed; using built-in xlsx XML reader.")
        df = read_xlsx_without_openpyxl(data_path)
    df = df.iloc[:, : len(RAW_COLUMN_NAMES)].copy()
    df.columns = RAW_COLUMN_NAMES
    for col in RAW_COLUMN_NAMES:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=RAW_COLUMN_NAMES).reset_index(drop=True)

    if len(df) < 12:
        raise ValueError(f"Need at least 12 valid rows for a stable train/test split; got {len(df)}.")
    return df


def add_coupled_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    v = out["driving_voltage"].to_numpy(dtype=float)
    eps = out["dielectric_constant"].to_numpy(dtype=float)
    gamma = out["surface_tension_mn_m"].to_numpy(dtype=float)
    d = out["dielectric_thickness_um"].to_numpy(dtype=float)
    mu = out["viscosity_mpa_s"].to_numpy(dtype=float)
    h = out["plate_gap_um"].to_numpy(dtype=float)
    hys = out["contact_angle_hysteresis_deg"].to_numpy(dtype=float)

    out["ew_number"] = (v**2 * eps) / (gamma * d + 1e-8)
    out["viscous_ratio"] = mu / (h + 1e-8)
    out["hysteresis_factor"] = gamma * hys
    return out


def physics_loss(x_raw: torch.Tensor, y_scaled_pred: torch.Tensor, y_scaler: TensorScaler):
    y_pred = y_scaler.inverse_transform(y_scaled_pred)

    v = x_raw[:, 0]
    eps_r = x_raw[:, 2]
    d_m = x_raw[:, 3] * 1e-6
    h_m = x_raw[:, 4] * 1e-6
    mu_pa_s = x_raw[:, 5] * 1e-3
    gamma_n_m = x_raw[:, 6] * 1e-3
    delta_theta = x_raw[:, 7]

    theta_deg = y_pred[:, 0]
    force_n = y_pred[:, 1]
    speed_m_s = y_pred[:, 2] * 1e-3
    eta = y_pred[:, 3]

    eps0 = 8.854e-12
    electrode_length_m = 2e-3
    droplet_area_m2 = 4e-6
    theta0_deg = 110.0

    theta_rad = torch.deg2rad(theta_deg)
    theta0_rad = torch.deg2rad(torch.tensor(theta0_deg, dtype=torch.float32, device=x_raw.device))

    cos_theta_ly = torch.cos(theta0_rad) + (eps0 * eps_r * v**2) / (2.0 * gamma_n_m * d_m + 1e-12)
    cos_theta_ly = torch.clamp(cos_theta_ly, -0.999, 0.999)
    loss_ly = torch.mean((torch.cos(theta_rad) - cos_theta_ly) ** 2)

    force_ewod = (eps0 * eps_r * electrode_length_m * v**2) / (2.0 * d_m + 1e-12)
    force_scale = torch.mean(torch.abs(force_ewod)).detach().clamp_min(1e-8)
    loss_force = torch.mean(((force_n - force_ewod) / force_scale) ** 2)

    advance = theta0_deg + delta_theta / 2.0
    recede = theta0_deg - delta_theta / 2.0
    f_hys = gamma_n_m * electrode_length_m * (
        torch.cos(torch.deg2rad(recede)) - torch.cos(torch.deg2rad(advance))
    )
    f_drag = mu_pa_s * speed_m_s * droplet_area_m2 / (h_m + 1e-12)
    resistance = f_hys + f_drag
    resistance_scale = torch.mean(torch.abs(resistance)).detach().clamp_min(1e-8)
    loss_balance = torch.mean(((force_n - resistance) / resistance_scale) ** 2)

    lower = torch.tensor([80.0, 1.0e-4, 2.0, 0.80], dtype=torch.float32, device=x_raw.device)
    upper = torch.tensor([115.0, 3.0e-4, 8.0, 0.95], dtype=torch.float32, device=x_raw.device)
    loss_bounds = torch.mean(torch.relu(lower - y_pred) ** 2 + torch.relu(y_pred - upper) ** 2)

    return loss_ly + loss_force + loss_balance + 0.01 * loss_bounds, {
        "ly": loss_ly.detach().item(),
        "force": loss_force.detach().item(),
        "balance": loss_balance.detach().item(),
        "bounds": loss_bounds.detach().item(),
    }


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> pd.DataFrame:
    rows = []
    for idx, name in enumerate(TARGET_COLUMNS):
        err = y_pred[:, idx] - y_true[:, idx]
        mae = float(np.mean(np.abs(err)))
        rmse = float(np.sqrt(np.mean(err**2)))
        denom = float(np.sum((y_true[:, idx] - np.mean(y_true[:, idx])) ** 2))
        r2 = float(1.0 - np.sum(err**2) / denom) if denom > 1e-12 else float("nan")
        rows.append({"target": name, "MAE": mae, "RMSE": rmse, "R2": r2})
    return pd.DataFrame(rows)


def train(args):
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")

    data_path = Path(args.data) if args.data else Path(__file__).resolve().with_name("train date.xlsx")
    df = add_coupled_features(load_dataset(data_path))

    input_columns = FEATURE_COLUMNS + ["ew_number", "viscous_ratio", "hysteresis_factor"]
    x = df[input_columns].to_numpy(dtype=np.float32)
    x_raw = df[FEATURE_COLUMNS].to_numpy(dtype=np.float32)
    y = df[TARGET_COLUMNS].to_numpy(dtype=np.float32)

    indices = np.arange(len(df))
    train_idx, test_idx = train_test_split(indices, test_size=args.test_size, random_state=args.seed)

    x_scaler = StandardScaler().fit(x[train_idx])
    y_scaler = StandardScaler().fit(y[train_idx])
    y_tensor_scaler = TensorScaler(y_scaler, device)

    x_train = torch.tensor(x_scaler.transform(x[train_idx]), dtype=torch.float32, device=device)
    x_test = torch.tensor(x_scaler.transform(x[test_idx]), dtype=torch.float32, device=device)
    x_raw_train = torch.tensor(x_raw[train_idx], dtype=torch.float32, device=device)
    y_train = torch.tensor(y_scaler.transform(y[train_idx]), dtype=torch.float32, device=device)
    y_test = torch.tensor(y[test_idx], dtype=torch.float32, device=device)

    model = ForwardPINN(input_dim=x_train.shape[1], output_dim=y_train.shape[1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_state = None
    best_test_rmse = float("inf")
    patience_left = args.patience

    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad()
        pred_train = model(x_train)
        data_loss = torch.mean((pred_train - y_train) ** 2)
        phys, parts = physics_loss(x_raw_train, pred_train, y_tensor_scaler)
        loss = data_loss + args.lambda_phys * phys
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()
        scheduler.step()

        model.eval()
        with torch.no_grad():
            pred_test_scaled = model(x_test)
            pred_test = y_tensor_scaler.inverse_transform(pred_test_scaled)
            test_rmse = torch.sqrt(torch.mean((pred_test - y_test) ** 2)).item()

        if test_rmse < best_test_rmse - 1e-7:
            best_test_rmse = test_rmse
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            patience_left = args.patience
        else:
            patience_left -= 1

        if epoch == 1 or epoch % args.log_every == 0:
            print(
                f"epoch={epoch:05d} loss={loss.item():.6f} data={data_loss.item():.6f} "
                f"phys={phys.item():.6f} test_rmse={test_rmse:.6f} "
                f"ly={parts['ly']:.4f} force={parts['force']:.4f} balance={parts['balance']:.4f}"
            )

        if patience_left <= 0:
            print(f"Early stopping at epoch {epoch}; best test RMSE = {best_test_rmse:.6f}")
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    model.eval()
    with torch.no_grad():
        pred_train = y_tensor_scaler.inverse_transform(model(x_train)).cpu().numpy()
        pred_test = y_tensor_scaler.inverse_transform(model(x_test)).cpu().numpy()

    train_metrics = regression_metrics(y[train_idx], pred_train)
    test_metrics = regression_metrics(y[test_idx], pred_test)

    print("\nTrain metrics")
    print(train_metrics.to_string(index=False, float_format=lambda z: f"{z:.6f}"))
    print("\nTest metrics")
    print(test_metrics.to_string(index=False, float_format=lambda z: f"{z:.6f}"))

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    predictions = df.iloc[test_idx][FEATURE_COLUMNS + TARGET_COLUMNS].copy()
    for i, col in enumerate(TARGET_COLUMNS):
        predictions[f"pred_{col}"] = pred_test[:, i]
        predictions[f"error_{col}"] = pred_test[:, i] - y[test_idx, i]
    predictions.to_csv(output_dir / "pinn_test_predictions.csv", index=False, encoding="utf-8-sig")

    metrics = pd.concat(
        [
            train_metrics.assign(split="train"),
            test_metrics.assign(split="test"),
        ],
        ignore_index=True,
    )
    metrics.to_csv(output_dir / "pinn_metrics.csv", index=False, encoding="utf-8-sig")

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "input_columns": input_columns,
            "target_columns": TARGET_COLUMNS,
            "x_scaler_mean": x_scaler.mean_,
            "x_scaler_scale": x_scaler.scale_,
            "y_scaler_mean": y_scaler.mean_,
            "y_scaler_scale": y_scaler.scale_,
            "train_indices": train_idx,
            "test_indices": test_idx,
            "args": vars(args),
        },
        output_dir / "forward_pinn.pt",
    )

    print(f"\nSaved outputs to: {output_dir.resolve()}")
    return model


def parse_args():
    parser = argparse.ArgumentParser(description="Stable Forward PINN training for small-sample DMF data.")
    parser.add_argument("--data", type=str, default=None, help="Path to train date.xlsx")
    parser.add_argument("--output-dir", type=str, default="outputs")
    parser.add_argument("--epochs", type=int, default=5000)
    parser.add_argument("--patience", type=int, default=900)
    parser.add_argument("--log-every", type=int, default=500)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--lambda-phys", type=float, default=0.0001)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())




