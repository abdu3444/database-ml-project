"""Feature definitions + preprocessing pipeline shared by training and the API."""
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# SQL used by the model: the *only* way training data enters the model.
FEATURE_SQL = """
SELECT customer_id, gender, senior_citizen, partner, dependents, tenure_months,
       contract_type, payment_method, paperless_billing, monthly_charges, total_charges,
       phone_service, multiple_lines, internet_service, online_security, online_backup,
       device_protection, tech_support, streaming_tv, streaming_movies, churned
FROM v_customer_features
"""

NUMERIC = ["tenure_months", "monthly_charges", "total_charges"]
BINARY = ["senior_citizen", "partner", "dependents", "paperless_billing", "phone_service"]
# Tri-state service flags: True / False / NULL (= service not available)
TRISTATE = ["multiple_lines", "online_security", "online_backup", "device_protection",
            "tech_support", "streaming_tv", "streaming_movies"]
CATEGORICAL = ["gender", "contract_type", "payment_method", "internet_service"]

FEATURES = NUMERIC + BINARY + TRISTATE + CATEGORICAL


def prepare_frame(df):
    """Cleaning step applied to rows coming from PostgreSQL."""
    df = df.copy()
    for c in NUMERIC:
        df[c] = df[c].astype(float)
    # total_charges is NULL for tenure=0 customers -> 0 is the true value
    df["total_charges"] = df["total_charges"].fillna(0.0)
    for c in BINARY:
        df[c] = df[c].astype(int)
    for c in TRISTATE:  # NULL means "service not available" -> its own category
        df[c] = df[c].map({True: "Yes", False: "No"}).fillna("NoService")
    return df


def build_preprocessor():
    return ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                          ("scale", StandardScaler())]), NUMERIC),
        ("bin", "passthrough", BINARY),
        ("cat", OneHotEncoder(handle_unknown="ignore"), TRISTATE + CATEGORICAL),
    ])


def risk_segment(p):
    if p >= 0.6:
        return "High"
    if p >= 0.3:
        return "Medium"
    return "Low"
