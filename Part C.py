import pandas as pd
import numpy as np
import statsmodels.api as sm

# =========================
# 1) Load Data + Split
# =========================
df = pd.read_csv("Concrete_Data.csv")
df.columns = df.columns.str.strip()

target_col = "Concrete compressive strength(MPa, megapascals)"

test_df = df.iloc[500:630].copy()
train_df = df.drop(df.index[500:630]).copy()

X_train_raw = train_df.drop(columns=[target_col]).values
y_train = train_df[target_col].values

feature_names = list(train_df.drop(columns=[target_col]).columns)


# =========================
# 2) Preprocessing helpers
# =========================
def standardize_fit_transform(X_train: np.ndarray, X: np.ndarray) -> np.ndarray:
    mu = X_train.mean(axis=0)
    sigma = X_train.std(axis=0)
    sigma[sigma == 0] = 1
    return (X - mu) / sigma


def log1p_transform(X: np.ndarray) -> np.ndarray:
    return np.log1p(X)


# =========================
# 3) OLS function
# =========================
def fit_ols(X: np.ndarray, y: np.ndarray, names: list[str]):
    X_df = pd.DataFrame(X, columns=names)
    X_df = sm.add_constant(X_df)

    model = sm.OLS(y, X_df)
    result = model.fit()

    return result


# =========================
# 4) Run 3 Sets
# =========================

# Set 1: Standardized
X_set1 = standardize_fit_transform(X_train_raw, X_train_raw)
res1 = fit_ols(X_set1, y_train, feature_names)

# Set 2: Raw
X_set2 = X_train_raw
res2 = fit_ols(X_set2, y_train, feature_names)

# Set 3: Log(x+1)
X_set3 = log1p_transform(X_train_raw)
res3 = fit_ols(X_set3, y_train, feature_names)


# =========================
# 5) Build full summary table
# =========================

summary_df = pd.DataFrame({
    "Feature": feature_names,

    "Coef_Set1_Standardized": res1.params.drop("const").values,
    "Pvalue_Set1_Standardized": res1.pvalues.drop("const").values,

    "Coef_Set2_Raw": res2.params.drop("const").values,
    "Pvalue_Set2_Raw": res2.pvalues.drop("const").values,

    "Coef_Set3_Log1p": res3.params.drop("const").values,
    "Pvalue_Set3_Log1p": res3.pvalues.drop("const").values,
})

summary_df.to_csv("partC_coef_pvalues.csv", index=False)

print("\n===== Part C: Coefficients and P-values (All Sets) =====")
print(summary_df.to_string(index=False))

print("\nR² comparison:")
print("Set 1 (Standardized):", res1.rsquared)
print("Set 2 (Raw):", res2.rsquared)
print("Set 3 (Log1p):", res3.rsquared)

print("\nSaved file: partC_coef_pvalues.csv")