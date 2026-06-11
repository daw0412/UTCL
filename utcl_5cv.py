import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pandas as pd
import random
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from lifelines.utils import concordance_index
from sklearn.metrics import roc_auc_score
import os


def set_seed(seed):
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# ===============================
# load dataset
# ===============================
def load_data(path):
    df = pd.read_csv(path, index_col=0)
    time = df.iloc[0].values.astype(float)
    status = df.iloc[1].values.astype(bool)
    expr = df.iloc[2:].values.astype(float).T
    expr = StandardScaler().fit_transform(expr)
    return expr, time, status


class Model(nn.Module):
    def __init__(self, input_dim, hidden_layers=[256,128], proj_dim=64):
        super().__init__()
        layers = []
        dim = input_dim
        for h in hidden_layers:
            layers += [nn.Linear(dim,h), nn.ReLU()]
            dim = h
        self.encoder = nn.Sequential(*layers)
        self.mu = nn.Linear(dim,1)
        self.log_var = nn.Linear(dim,1)
        self.proj = nn.Linear(dim, proj_dim)

    def forward(self, x):
        z = self.encoder(x)
        mu = self.mu(z).squeeze()
        var = torch.exp(self.log_var(z).squeeze())
        z_proj = F.normalize(self.proj(z), dim=1)
        return mu, var, z_proj, z


def cox_loss(risk, time, status):
    idx = torch.argsort(time, descending=True)
    risk, status = risk[idx], status[idx]
    hazard = torch.exp(risk)
    log_cumsum = torch.log(torch.cumsum(hazard, dim=0))
    return (-(risk - log_cumsum) * status).mean()

def evidential_loss(mu, var):
    return torch.mean((mu**2)/(var+1e-6) + torch.log(var+1e-6))

def contrastive_loss(z, time, status, uncertainty):
    mask = ((time.unsqueeze(1) < time.unsqueeze(0)) & status.unsqueeze(1).bool()).float()
    dist = torch.cdist(z,z)
    base = F.relu(1 + dist - dist.T)
    w = torch.exp(-uncertainty).detach()
    pair_w = w.unsqueeze(1) * w.unsqueeze(0)
    return (base * pair_w * mask).sum() / (mask.sum() + 1e-6)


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

            if p < 1e-10:
                p_value = 10.0
            else:
                p_value = -np.log10(p)

    except Exception as e:
        print("⚠️ log-rank失败:", e)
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

        surv_preds = np.exp(
            -np.outer(np.exp(risk_test_clip), times)
        )

        ibs = integrated_brier_score(
            y_train,
            y_test,
            surv_preds,
            times
        )

    except Exception as e:
        print("⚠️ IBS失败:", e)
        ibs = np.nan

    return ci, ibs, p_value


def compute_ibs_km(risk, t, e, t_train, e_train):
    surv_prob = 1 / (1 + np.exp(risk))
    km = KaplanMeierFitter()
    km.fit(t_train, event_observed=e_train)
    times = np.unique(np.sort(t))
    brier_scores = []
    for time in times:
        ipcw = np.clip(1 / km.predict(time), 0, 10)
        g_t = (t <= time) & (e == 1)
        surv_gt = 1.0 - g_t.astype(float)
        brier = np.mean(ipcw * (surv_prob - surv_gt) ** 2)
        brier_scores.append(brier)
    ibs = np.trapz(brier_scores, times) / (times[-1] - times[0] + 1e-8)
    return ibs


def train_model(x_train, t_train, e_train,
                x_val, t_val, e_val,
                hidden_layers, proj_dim,
                lr, epochs,
                contrastive_w, evidential_w,
                batch_size, seed):
    set_seed(seed)
    model = Model(x_train.shape[1], hidden_layers, proj_dim).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    n = x_train.shape[0]
    batch_size = batch_size or n

    ci_list, p_value_list, ibs_list = [], [], []

    for ep in range(epochs):
        perm = torch.randperm(n)
        for i in range(0, n, batch_size):
            idx = perm[i:i+batch_size]
            xi = x_train[idx].to(device)
            ti = t_train[idx].to(device)
            ei = e_train[idx].to(device)

            mu, var, z_proj, _ = model(xi)
            loss = cox_loss(mu, ti, ei) \
                   + evidential_w * evidential_loss(mu, var) \
                   + contrastive_w * contrastive_loss(z_proj, ti, ei, var)
            opt.zero_grad()
            loss.backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            r_train, _, _, _ = model(x_train.to(device))
            r_val, _, _, _ = model(x_val.to(device))
        r_train = r_train.cpu().numpy()
        r_val = r_val.cpu().numpy()

        t_train_np = t_train.cpu().numpy()
        t_val_np = t_val.cpu().numpy()
        e_train_np = e_train.cpu().numpy()
        e_val_np = e_val.cpu().numpy()

        ci, p_value, ibs = compute_metrics_stable(
            r_train, r_val,
            t_train_np, t_val_np,
            e_train_np, e_val_np
        )

        ci_list.append(ci)
        p_value_list.append(p_value)
        ibs_list.append(ibs)

        print(f"Epoch {ep+1}: CI={ci:.4f}, p_value={p_value:.4f}, ibs={ibs:.4f}")
        model.train()

    model.eval()
    with torch.no_grad():
        risk_val, _, _, _ = model(x_val.to(device))
    risk_val = risk_val.cpu().numpy()
    t_val_np = t_val.cpu().numpy()
    e_val_np = e_val.cpu().numpy()

    return ci_list, p_value_list, ibs_list, risk_val, t_val_np, e_val_np


def cross_validation(X, time, status, param_dict):
    if os.path.exists("epoch_metrics.csv"):
        os.remove("epoch_metrics.csv")
    if os.path.exists("best_avg_results.csv"):
        os.remove("best_avg_results.csv")
    if os.path.exists("predictions.csv"):
        os.remove("predictions.csv")

    first_write = True
    best_results = []

    for seed in param_dict['SEED']:
        kf = KFold(n_splits=5, shuffle=True, random_state=seed)

        for hl in param_dict['hidden_layers']:
            for proj in param_dict['proj_dim']:
                for lr in param_dict['learning_rate']:
                    for bs in param_dict['batch_size']:
                        for cw in param_dict['contrastive_weight']:
                            for ew in param_dict['evidential_weight']:

                                fold_ci, fold_p_value, fold_ibs = [], [], []
                                pred_list = []

                                for fold, (tr, te) in enumerate(kf.split(X),1):
                                    x_tr = torch.tensor(X[tr], dtype=torch.float32)
                                    x_te = torch.tensor(X[te], dtype=torch.float32)
                                    t_tr = torch.tensor(time[tr], dtype=torch.float32)
                                    t_te = torch.tensor(time[te], dtype=torch.float32)
                                    e_tr = torch.tensor(status[tr], dtype=torch.float32)
                                    e_te = torch.tensor(status[te], dtype=torch.float32)

                                    ci_list, p_value_list, ibs_list, risk_v, t_v, e_v = train_model(
                                        x_tr, t_tr, e_tr,
                                        x_te, t_te, e_te,
                                        hl, proj, lr,
                                        param_dict['epochs'],
                                        cw, ew,
                                        bs, seed
                                    )

                                    fold_ci.append(ci_list)
                                    fold_p_value.append(p_value_list)
                                    fold_ibs.append(ibs_list)

                                    df = pd.DataFrame({
                                        "epoch": np.arange(1, len(ci_list)+1),
                                        "CI": ci_list,
                                        "p_value": p_value_list,
                                        "ibs": ibs_list,
                                        "fold": fold,
                                        "seed": seed
                                    })
                                    df.to_csv("epoch_metrics.csv",
                                              mode='a',
                                              header=first_write,
                                              index=False)
                                    first_write = False

                                    for r, t, e in zip(risk_v, t_v, e_v):
                                        pred_list.append({
                                            "fold": fold,
                                            "risk": r,
                                            "time": t,
                                            "event": e
                                        })

                                pd.DataFrame(pred_list).to_csv("predictions.csv", index=False)

                                mean_ci = np.mean(fold_ci, axis=0)
                                mean_p_value = np.mean(fold_p_value, axis=0)
                                mean_ibs = np.mean(fold_ibs, axis=0)
                                best_idx = np.argmax(mean_ci)

                                result = {
                                    "SEED": seed,
                                    "hidden_layers": str(hl),
                                    "proj_dim": proj,
                                    "lr": lr,
                                    "batch_size": bs,
                                    "contrastive_w": cw,
                                    "evidential_w": ew,
                                    "best_epoch": best_idx + 1,
                                    "best_CI": mean_ci[best_idx],
                                    "best_p_value": mean_p_value[best_idx],
                                    "best_ibs": mean_ibs[best_idx]
                                }

                                best_results.append(result)
                                pd.DataFrame([result]).to_csv(
                                    "best_avg_results.csv",
                                    mode='a',
                                    header=not os.path.exists("best_avg_results.csv"),
                                    index=False
                                )
                                print("\n>>> PARAM RESULT:", result)

    return best_results

# ===============================
# hyper-parameters
# ===============================
param_dict = {
    "SEED": [1],
    "hidden_layers": [[256,128]],
    "proj_dim": [64],
    "learning_rate": [1e-5],
    "batch_size": [32],
    "contrastive_weight": [0.1],
    "evidential_weight": [0.1],
    "epochs": 50
}


if __name__ == "__main__":
    X, time, status = load_data("data/test.csv")
    results = cross_validation(X, time, status, param_dict)
    print(pd.DataFrame(results))