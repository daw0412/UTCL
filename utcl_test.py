import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pandas as pd
import random
from sklearn.preprocessing import StandardScaler
from lifelines.utils import concordance_index
from captum.attr import IntegratedGradients
import matplotlib.pyplot as plt
import os



def set_seed(seed):
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")



def load_data(path):
    df = pd.read_csv(path, index_col=0)
    time = df.iloc[0].values.astype(float)
    status = df.iloc[1].values.astype(bool)
    expr = df.iloc[2:].values.astype(float).T
    feature_names = df.index[2:].tolist()
    expr = StandardScaler().fit_transform(expr)
    return expr, time, status, feature_names



class Model(nn.Module):
    def __init__(self, input_dim, hidden_layers=[256, 128], proj_dim=64):
        super().__init__()
        layers = []
        prev_dim = input_dim
        for h in hidden_layers:
            layers.append(nn.Linear(prev_dim, h))
            layers.append(nn.LeakyReLU(0.1))
            layers.append(nn.BatchNorm1d(h))
            prev_dim = h
        self.encoder = nn.Sequential(*layers)
        self.mu = nn.Linear(prev_dim, 1)
        self.log_var = nn.Linear(prev_dim, 1)
        self.proj = nn.Linear(prev_dim, proj_dim)

    def forward(self, x):
        z = self.encoder(x)
        mu = self.mu(z).squeeze()
        var = torch.exp(self.log_var(z).squeeze())
        z_proj = F.normalize(self.proj(z), dim=1)
        return mu, var, z_proj, z

    def forward_for_ig(self, x):

        z = self.encoder(x)
        mu = self.mu(z).squeeze()
        return mu



def cox_loss(risk, time, status):
    idx = torch.argsort(time, descending=True)
    risk = risk[idx]
    status = status[idx]
    hazard = torch.exp(risk)
    log_cumsum = torch.log(torch.cumsum(hazard, dim=0))
    return (-(risk - log_cumsum) * status).mean()


def evidential_loss(mu, var):
    return torch.mean((mu ** 2) / (var + 1e-6) + torch.log(var + 1e-6))


def contrastive_loss(z, time, status, uncertainty):
    dist = torch.cdist(z, z)
    status_bool = status.bool()
    mask = (time.unsqueeze(1) < time.unsqueeze(0)) & status_bool.unsqueeze(1)
    mask = mask.float()
    base = F.relu(1 + dist - dist.T)
    w = torch.exp(-uncertainty).detach()
    pair_w = w.unsqueeze(1) * w.unsqueeze(0)
    loss = base * pair_w * mask
    return loss.sum() / (mask.sum() + 1e-6)



def compute_metrics_stable(risk_train, risk_test, t_train, t_test, e_train, e_test):
    try:
        ci = concordance_index(t_test, -risk_test, e_test)
    except:
        ci = np.nan

    try:
        from lifelines.statistics import logrank_test
        median = np.median(risk_test)
        high = risk_test >= median
        low = risk_test < median

        if high.sum() < 3 or low.sum() < 3:
            p_value = np.nan
        elif np.sum(e_test[high]) == 0 or np.sum(e_test[low]) == 0:
            p_value = np.nan
        else:
            result = logrank_test(
                t_test[high], t_test[low],
                event_observed_A=e_test[high],
                event_observed_B=e_test[low]
            )
            p = result.p_value
            p_value = 10.0 if p < 1e-10 else -np.log10(p)
    except:
        p_value = np.nan

    max_train_time = np.max(t_train)
    valid_mask = t_test < max_train_time

    if valid_mask.sum() < 5:
        return ci, np.nan, p_value

    t_test_clip = t_test[valid_mask]
    e_test_clip = e_test[valid_mask]
    risk_test_clip = risk_test[valid_mask]

    t_min = max(t_train.min(), t_test_clip.min())
    t_max = min(t_train.max(), t_test_clip.max())

    if t_max <= t_min:
        return ci, np.nan, p_value

    times = np.linspace(t_min, t_max - 1e-6, 30)

    try:
        from sksurv.util import Surv
        from sksurv.metrics import integrated_brier_score

        y_train = Surv.from_arrays(e_train.astype(bool), t_train)
        y_test = Surv.from_arrays(e_test_clip.astype(bool), t_test_clip)

        surv_preds = np.exp(-np.outer(np.exp(risk_test_clip), times))

        ibs = integrated_brier_score(y_train, y_test, surv_preds, times)
    except:
        ibs = np.nan

    return ci, ibs, p_value



def compute_sample_level_ig(model, x_data, batch_size=32, n_steps=50):

    model.eval()
    model.to(device)


    x_tensor_test = torch.tensor(x_data[:5], dtype=torch.float32, device=device, requires_grad=True)
    output = model.forward_for_ig(x_tensor_test)
    output.mean().backward()
    grad_norm = x_tensor_test.grad.norm().item()
    print(f"Gradient check: {grad_norm:.6f}")

    if grad_norm < 1e-6:
        print("Warning: Gradient is close to zero！")

    ig = IntegratedGradients(model.forward_for_ig)
    x_tensor = torch.tensor(x_data, dtype=torch.float32, device=device)


    baseline = torch.ones_like(x_tensor) * x_tensor.mean(dim=0)

    all_attributions = []
    n_samples = x_tensor.shape[0]

    for i in range(0, n_samples, batch_size):
        batch_x = x_tensor[i:i + batch_size]
        batch_baseline = baseline[i:i + batch_size]

        try:
            attributions = ig.attribute(
                batch_x,
                baselines=batch_baseline,
                n_steps=n_steps,
                internal_batch_size=min(batch_size, 16)
            )
            all_attributions.append(attributions.cpu().detach().numpy())
        except Exception as e:
            print(f"IGCalculation failed: {e}")
            return None

    attributions = np.concatenate(all_attributions, axis=0)


    print(f"IG statistics: average={attributions.mean():.6f}, std={attributions.std():.6f}")


    return attributions



def plot_risk_vs_ig_scatter(risk_scores, attributions, feature_names,
                            top_k=20, save_path="risk_vs_ig_scatter.png"):

    if attributions is None:
        print("empty!")
        return None


    mean_importance = np.abs(attributions).mean(axis=0)
    top_features_idx = np.argsort(mean_importance)[-top_k:][::-1]


    n_cols = 5
    n_rows = (top_k + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(20, 4 * n_rows))
    if n_rows == 1:
        axes = axes.reshape(1, -1)

    correlations = []

    for idx, feat_idx in enumerate(top_features_idx):
        if idx >= top_k:
            break

        row = idx // n_cols
        col = idx % n_cols
        ax = axes[row, col]

        feature_name = feature_names[feat_idx]
        feature_ig = attributions[:, feat_idx]


        scatter = ax.scatter(risk_scores, feature_ig, c=risk_scores,
                             cmap='viridis', alpha=0.6, s=30, edgecolors='black', linewidth=0.5)


        corr = np.corrcoef(risk_scores, feature_ig)[0, 1]
        correlations.append({
            'feature': feature_name,
            'correlation': corr,
            'mean_ig': mean_importance[feat_idx]
        })


        if len(risk_scores) > 1:
            z = np.polyfit(risk_scores, feature_ig, 1)
            p = np.poly1d(z)
            x_sorted = np.sort(risk_scores)
            ax.plot(x_sorted, p(x_sorted), "r--", alpha=0.8, linewidth=2, label=f'r={corr:.3f}')

        ax.set_xlabel('Risk Score', fontsize=10)
        ax.set_ylabel('IG Attribution', fontsize=10)


        if len(feature_name) > 25:
            feature_name = feature_name[:22] + '...'
        ax.set_title(f'{feature_name}', fontsize=11)
        ax.legend(fontsize=8, loc='best')
        ax.grid(True, alpha=0.3)
        ax.axhline(y=0, color='gray', linestyle='-', alpha=0.3)





    corr_df = pd.DataFrame(correlations).sort_values('correlation', ascending=False)
    corr_file = save_path.replace('.png', '_correlations.csv')
    corr_df.to_csv(corr_file, index=False)


    return corr_df



def save_high_low_risk_values(risk_scores, time, status, save_dir="risk_analysis", prefix="training"):

    os.makedirs(save_dir, exist_ok=True)


    median_risk = np.median(risk_scores)
    high_risk_mask = risk_scores >= median_risk
    low_risk_mask = risk_scores < median_risk


    results_df = pd.DataFrame({
        'sample_id': np.arange(len(risk_scores)),
        'risk_score': risk_scores,
        'time': time,
        'status': status,
        'risk_group': np.where(high_risk_mask, 'High', 'Low')
    })


    full_path = os.path.join(save_dir, f"{prefix}_all_samples_with_risk.csv")
    results_df.to_csv(full_path, index=False)



    high_risk_df = results_df[high_risk_mask].copy()
    low_risk_df = results_df[low_risk_mask].copy()

    high_path = os.path.join(save_dir, f"{prefix}_high_risk_samples.csv")
    low_path = os.path.join(save_dir, f"{prefix}_low_risk_samples.csv")

    high_risk_df.to_csv(high_path, index=False)
    low_risk_df.to_csv(low_path, index=False)



    stats = {
        'median_risk': median_risk,
        'risk_range': [risk_scores.min(), risk_scores.max()],
        'high_risk_count': int(high_risk_mask.sum()),
        'low_risk_count': int(low_risk_mask.sum()),
        'high_risk_event_rate': float(status[high_risk_mask].mean()),
        'low_risk_event_rate': float(status[low_risk_mask].mean()),
        'high_risk_mean_time': float(time[high_risk_mask].mean()),
        'low_risk_mean_time': float(time[low_risk_mask].mean())
    }

    stats_df = pd.DataFrame([stats])
    stats_path = os.path.join(save_dir, f"{prefix}_risk_statistics.csv")
    stats_df.to_csv(stats_path, index=False)


def train_full_model(x_train, t_train, e_train, feature_names_train,
                     test_datasets,
                     hidden_layers=[128, 64], proj_dim=32,
                     lr=1e-3, contrastive_w=0.01, evidential_w=0.01,
                     epochs=20, batch_size=None, seed=42,
                     epoch_ci_csv="epoch_ci_records.csv",
                     feature_importance_dir="feature_importance"):
    os.makedirs(feature_importance_dir, exist_ok=True)

    set_seed(seed)
    model = Model(x_train.shape[1], hidden_layers=hidden_layers, proj_dim=proj_dim).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    n_samples = x_train.shape[0]
    batch_size = batch_size or n_samples

    first_write = not os.path.exists(epoch_ci_csv)

    for ep in range(epochs):
        perm = torch.randperm(n_samples)
        epoch_loss = 0
        for i in range(0, n_samples, batch_size):
            idx = perm[i:i + batch_size]
            xi = x_train[idx].to(device)
            ti = t_train[idx].to(device)
            ei = e_train[idx].float().to(device)

            mu, var, z_proj, _ = model(xi)
            loss = cox_loss(mu, ti, ei) \
                   + evidential_w * evidential_loss(mu, var) \
                   + contrastive_w * contrastive_loss(z_proj, ti, ei, var)

            opt.zero_grad()
            loss.backward()
            opt.step()
            epoch_loss += loss.item()


        model.eval()
        with torch.no_grad():
            risk_train, _, _, _ = model(x_train.to(device))
        risk_train = risk_train.cpu().numpy()

        for name, (x_test, t_test, e_test) in test_datasets.items():
            with torch.no_grad():
                risk_test, _, _, _ = model(x_test.to(device))
            risk_test = risk_test.cpu().numpy()
            ci, ibs, p = compute_metrics_stable(
                risk_train, risk_test,
                t_train.numpy(), t_test.numpy(),
                e_train.numpy(), e_test
            )
            print(
                f"[{name}] Epoch {ep + 1}/{epochs} => CI={ci:.4f}, Loss={epoch_loss / len(range(0, n_samples, batch_size)):.4f}")

        model.train()




    model.eval()
    with torch.no_grad():
        risk_train, _, _, _ = model(x_train.to(device))
    risk_train_np = risk_train.cpu().numpy()


    attributions = compute_sample_level_ig(model, x_train.cpu().numpy())

    if attributions is not None:

        mean_importance = np.abs(attributions).mean(axis=0)
        importance_df = pd.DataFrame({
            'feature': feature_names_train,
            'importance_mean': mean_importance,
            'importance_std': np.abs(attributions).std(axis=0)
        }).sort_values('importance_mean', ascending=False)

        importance_path = os.path.join(feature_importance_dir,
                                       f"feature_importance_seed{seed}_epoch{epochs}.csv")
        importance_df.to_csv(importance_path, index=False)
        print(f"Feature importance has been saved to: {importance_path}")


        scatter_path = os.path.join(feature_importance_dir,
                                    f"risk_vs_ig_scatter_seed{seed}_epoch{epochs}.png")
        corr_df = plot_risk_vs_ig_scatter(
            risk_train_np, attributions, feature_names_train,
            top_k=min(20, len(feature_names_train)), save_path=scatter_path
        )
    else:
        print("IG calculation failed")

    return model



if __name__ == "__main__":


    X_train, t_train, e_train, feature_names_train = load_data("data/test.csv")
    test_paths = {
        "D1": "data/test.csv",

    }

    test_datasets = {}
    for name, path in test_paths.items():
        X, t, e, _ = load_data(path)
        test_datasets[name] = (
            torch.tensor(X, dtype=torch.float32),
            torch.tensor(t, dtype=torch.float32),
            e
        )



    param_dict = {
        "hidden_layers": [[128, 64]],
        "proj_dim": [64],
        "learning_rate": [1e-7],
        "batch_size": [32],
        "contrastive_weight": [0.1],
        "evidential_weight": [0.1],
        "epochs": 42,
        "SEED": [1],
    }

    for seed in param_dict['SEED']:
        train_full_model(
            torch.tensor(X_train, dtype=torch.float32),
            torch.tensor(t_train, dtype=torch.float32),
            torch.tensor(e_train),
            feature_names_train,
            test_datasets,
            hidden_layers=[128, 64],
            proj_dim=64,
            lr=1e-5,
            contrastive_w=0.1,
            evidential_w=0.1,
            epochs=42,
            batch_size=32,
            seed=1
        )

    print("\nfinished！")