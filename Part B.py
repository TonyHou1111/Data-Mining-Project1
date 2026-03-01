import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


# =========================
# 1. Load Data
# =========================
df = pd.read_csv("Concrete_Data.csv")
df.columns = df.columns.str.strip()

target_col = "Concrete compressive strength(MPa, megapascals)"

# Train / Test split (per assignment)
test_df = df.iloc[500:630].copy()
train_df = df.drop(df.index[500:630]).copy()

feature_names = list(train_df.drop(columns=[target_col]).columns)

X_train = train_df.drop(columns=[target_col]).values
y_train = train_df[target_col].values

X_test = test_df.drop(columns=[target_col]).values
y_test = test_df[target_col].values


# =========================
# 2. Metrics
# =========================
def mse(y_true, y_pred):
    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)
    return float(np.mean((y_true - y_pred) ** 2))


def r_squared(y_true, y_pred):
    # variance explained: 1 - MSE / Var(observed)
    denom = np.var(y_true)
    if denom == 0:
        return np.nan
    return float(1 - mse(y_true, y_pred) / denom)


# =========================
# 3. Standardization
# =========================
def standardize(X_train, X_test):
    mu = X_train.mean(axis=0)
    sigma = X_train.std(axis=0)
    sigma[sigma == 0] = 1.0  # safety
    return (X_train - mu) / sigma, (X_test - mu) / sigma


# =========================
# 4. Gradient Descent (with loss_history)
# =========================
def gradient_descent(
    X, y, lr=1e-9, iterations=50000,
    record_history=True, record_every=50
):
    """
    Linear regression with intercept:
      y_pred = X @ w + b

    Returns:
      w, b, loss_history
    """
    X = np.asarray(X)
    y = np.asarray(y).reshape(-1)

    n, p = X.shape
    w = np.zeros(p, dtype=float)
    b = 0.0

    loss_history = []
    for t in range(iterations):
        y_pred = X @ w + b

        # gradients of MSE
        dw = (-2.0 / n) * (X.T @ (y - y_pred))
        db = (-2.0 / n) * np.sum(y - y_pred)

        w -= lr * dw
        b -= lr * db

        if record_history and (t % record_every == 0 or t == iterations - 1):
            loss_history.append(mse(y, y_pred))

    return w, b, loss_history


# =========================
# 5. Helper to evaluate & store results
# =========================
results = []

def add_result(model_type, set_name, feature, w, b, lr, iters,
               Xtr, ytr, Xte, yte):
    y_pred_tr = Xtr @ w + b
    y_pred_te = Xte @ w + b

    row = {
        "model_type": model_type,     # "univariate" / "multivariate"
        "set": set_name,              # "Set 1 (Standardized)" etc.
        "feature": feature,           # feature name or "ALL"
        "lr": lr,
        "iterations": iters,
        "b_intercept": float(b),
        "w_coefficients": w.tolist() if np.ndim(w) > 0 else [float(w)],
        "train_mse": mse(ytr, y_pred_tr),
        "train_r2": r_squared(ytr, y_pred_tr),
        "test_mse": mse(yte, y_pred_te),
        "test_r2": r_squared(yte, y_pred_te),
    }
    results.append(row)

    # Pretty console print
    print(f"\nModel: {model_type} | {set_name} | {feature}")
    print(f"  lr={lr}, iterations={iters}")
    print(f"  Train: MSE={row['train_mse']:.4f}, R²={row['train_r2']:.4f}")
    print(f"  Test : MSE={row['test_mse']:.4f}, R²={row['test_r2']:.4f}")


# =========================
# 6. Part B Runs
# =========================

# ---- Univariate Set 1 (Standardized) ----
print("\n===== UNIVARIATE (Standardized) | Set 1 =====")
X_train_std, X_test_std = standardize(X_train, X_test)

for i, col in enumerate(feature_names):
    X_uni_train = X_train_std[:, i].reshape(-1, 1)
    X_uni_test  = X_test_std[:, i].reshape(-1, 1)

    lr = 0.01
    iters = 8000
    w, b, _ = gradient_descent(X_uni_train, y_train, lr=lr, iterations=iters)

    add_result(
        model_type="univariate",
        set_name="Set 1 (Standardized)",
        feature=col,
        w=w.reshape(-1),
        b=b,
        lr=lr,
        iters=iters,
        Xtr=X_uni_train, ytr=y_train,
        Xte=X_uni_test,  yte=y_test
    )


# ---- Univariate Set 2 (No Standardization) with LR search ----
print("\n===== UNIVARIATE (No Standardization) | Set 2 =====")
lr_candidates = [1e-6, 3e-7, 1e-7, 5e-8, 1e-8]
iter_candidates = [10000, 50000, 100000]

for i, col in enumerate(feature_names):
    X_uni_train = X_train[:, i].reshape(-1, 1)
    X_uni_test  = X_test[:, i].reshape(-1, 1)

    best = None  # (train_r2, test_r2, train_mse, lr, iters, w, b)

    for iters in iter_candidates:
        for lr in lr_candidates:
            w_tmp, b_tmp, _ = gradient_descent(X_uni_train, y_train, lr=lr, iterations=iters, record_history=False)
            y_pred_tr = X_uni_train @ w_tmp + b_tmp
            y_pred_te = X_uni_test @ w_tmp + b_tmp
            r2_tr = r_squared(y_train, y_pred_tr)
            r2_te = r_squared(y_test, y_pred_te)

            if not np.isfinite(r2_tr) or not np.isfinite(r2_te):
                continue

            mse_tr = mse(y_train, y_pred_tr)

            if (best is None) or (r2_tr > best[0]):
                best = (r2_tr, r2_te, mse_tr, lr, iters, w_tmp, b_tmp)

    if best is None:
        print(f"\nFeature: {col}")
        print("  No stable result (nan/inf).")
        continue

    r2_tr, r2_te, mse_tr, lr_best, iters_best, w_best, b_best = best

    add_result(
        model_type="univariate",
        set_name="Set 2 (No Standardization)",
        feature=col,
        w=w_best.reshape(-1),
        b=b_best,
        lr=lr_best,
        iters=iters_best,
        Xtr=X_uni_train, ytr=y_train,
        Xte=X_uni_test,  yte=y_test
    )


# ---- Multivariate Set 2 (No Standardization) ----
print("\n===== MULTIVARIATE (No Standardization) | Set 2 =====")
lr = 1e-9
iters = 50000
w_raw, b_raw, _ = gradient_descent(X_train, y_train, lr=lr, iterations=iters)

add_result(
    model_type="multivariate",
    set_name="Set 2 (No Standardization)",
    feature="ALL",
    w=w_raw.reshape(-1),
    b=b_raw,
    lr=lr,
    iters=iters,
    Xtr=X_train, ytr=y_train,
    Xte=X_test,  yte=y_test
)


# ---- Multivariate Set 1 (Standardized) + loss curve ----
print("\n===== MULTIVARIATE (Standardized) | Set 1 =====")
X_train_std, X_test_std = standardize(X_train, X_test)

lr = 0.01
iters = 50000
w_std, b_std, loss_hist = gradient_descent(
    X_train_std, y_train, lr=lr, iterations=iters,
    record_history=True, record_every=50
)

add_result(
    model_type="multivariate",
    set_name="Set 1 (Standardized)",
    feature="ALL",
    w=w_std.reshape(-1),
    b=b_std,
    lr=lr,
    iters=iters,
    Xtr=X_train_std, ytr=y_train,
    Xte=X_test_std,  yte=y_test
)

# Plot one loss curve (required figure)
record_every = 50
x = np.arange(len(loss_hist)) * record_every

plt.figure()
plt.plot(x[:2000//50], loss_hist[:2000//50])
plt.xlabel("Iteration")
plt.ylabel("Training MSE")
plt.title("Loss Curve (First 2000 Iterations)")
plt.tight_layout()
plt.savefig("loss_curve_tail.png", dpi=200)
plt.close()

# =========================
# 7. Save summary table (CSV) - CLEAN COLUMN NAMES
# =========================

results_df = pd.DataFrame(results)

# Expand coefficient columns nicely
max_p = max(len(x) for x in results_df["w_coefficients"])
coef_cols = [f"Coef_{i+1}" for i in range(max_p)]
coef_df = pd.DataFrame(results_df["w_coefficients"].tolist(), columns=coef_cols)

# Combine main table + coefficients
out_df = pd.concat(
    [results_df.drop(columns=["w_coefficients"]), coef_df],
    axis=1
)

# Rename columns to professional report format
out_df = out_df.rename(columns={
    "model_type": "Model Type",
    "set": "Preprocessing",
    "feature": "Feature",
    "lr": "Learning Rate",
    "iterations": "Iterations",
    "b_intercept": "Intercept",
    "train_mse": "Train MSE",
    "train_r2": "Train R²",
    "test_mse": "Test MSE",
    "test_r2": "Test R²"
})

# Save
out_df.to_csv("partB_results.csv", index=False)

print("Saved results table to: partB_results.csv")
print("\n===== SUMMARY (first 10 rows) =====")
print(out_df.head(10).to_string(index=False))