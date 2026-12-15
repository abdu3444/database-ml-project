-- =====================================================================
--  Customer Churn Risk Classification - PostgreSQL schema
--  Normalised (3NF) relational model + ML integration tables
--  + a JSONB "document" table used only for the structure benchmark.
-- =====================================================================

-- ---------- Lookup (dimension) tables --------------------------------
CREATE TABLE IF NOT EXISTS contract_types (
    contract_type_id SMALLSERIAL PRIMARY KEY,
    name             VARCHAR(30) NOT NULL UNIQUE          -- Month-to-month / One year / Two year
);

CREATE TABLE IF NOT EXISTS payment_methods (
    payment_method_id SMALLSERIAL PRIMARY KEY,
    name              VARCHAR(40) NOT NULL UNIQUE,         -- Electronic check, ...
    is_automatic      BOOLEAN     NOT NULL DEFAULT FALSE
);

CREATE TABLE IF NOT EXISTS internet_service_types (
    internet_service_id SMALLSERIAL PRIMARY KEY,
    name                VARCHAR(20) NOT NULL UNIQUE        -- DSL / Fiber optic / No
);

-- ---------- Core entity ------------------------------------------------
CREATE TABLE IF NOT EXISTS customers (
    customer_id     VARCHAR(20) PRIMARY KEY,               -- e.g. 7590-VHVEG
    gender          VARCHAR(10) NOT NULL CHECK (gender IN ('Male','Female')),
    senior_citizen  BOOLEAN     NOT NULL,
    partner         BOOLEAN     NOT NULL,
    dependents      BOOLEAN     NOT NULL,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- 1:1 with customers - the commercial contract
CREATE TABLE IF NOT EXISTS accounts (
    customer_id        VARCHAR(20) PRIMARY KEY
                       REFERENCES customers(customer_id) ON DELETE CASCADE,
    tenure_months      SMALLINT     NOT NULL CHECK (tenure_months >= 0),
    contract_type_id   SMALLINT     NOT NULL REFERENCES contract_types(contract_type_id),
    payment_method_id  SMALLINT     NOT NULL REFERENCES payment_methods(payment_method_id),
    paperless_billing  BOOLEAN      NOT NULL,
    monthly_charges    NUMERIC(8,2) NOT NULL CHECK (monthly_charges >= 0),
    total_charges      NUMERIC(10,2)          -- NULL for brand-new customers (tenure = 0)
);

-- 1:1 with customers - subscribed services
CREATE TABLE IF NOT EXISTS services (
    customer_id         VARCHAR(20) PRIMARY KEY
                        REFERENCES customers(customer_id) ON DELETE CASCADE,
    phone_service       BOOLEAN  NOT NULL,
    multiple_lines      BOOLEAN,                 -- NULL = no phone service
    internet_service_id SMALLINT NOT NULL REFERENCES internet_service_types(internet_service_id),
    online_security     BOOLEAN,                 -- NULL = no internet service
    online_backup       BOOLEAN,
    device_protection   BOOLEAN,
    tech_support        BOOLEAN,
    streaming_tv        BOOLEAN,
    streaming_movies    BOOLEAN
);

-- Ground-truth label (kept separate so new, unlabeled customers can exist)
CREATE TABLE IF NOT EXISTS churn_labels (
    customer_id  VARCHAR(20) PRIMARY KEY
                 REFERENCES customers(customer_id) ON DELETE CASCADE,
    churned      BOOLEAN     NOT NULL,
    observed_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- ---------- Machine-learning integration tables ------------------------
CREATE TABLE IF NOT EXISTS model_runs (
    run_id          SERIAL PRIMARY KEY,
    algorithm       VARCHAR(50)  NOT NULL,
    hyperparameters JSONB        NOT NULL DEFAULT '{}'::jsonb,
    train_size      INTEGER      NOT NULL,
    test_size       INTEGER      NOT NULL,
    accuracy        NUMERIC(6,4),
    precision_score NUMERIC(6,4),
    recall          NUMERIC(6,4),
    f1_score        NUMERIC(6,4),
    roc_auc         NUMERIC(6,4),
    confusion_matrix JSONB,
    feature_importance JSONB,
    fetch_time_ms   NUMERIC(10,2),               -- time to pull training data from DB
    train_time_ms   NUMERIC(10,2),
    is_active       BOOLEAN      NOT NULL DEFAULT FALSE,  -- model used by the API
    model_path      TEXT,
    trained_at      TIMESTAMPTZ  NOT NULL DEFAULT now(),
    cv_scores          JSONB,                    -- 5-fold CV: mean/std per metric
    decision_threshold NUMERIC(4,3) NOT NULL DEFAULT 0.5,  -- tuned on out-of-fold data
    metrics_at_default JSONB,                    -- test metrics at threshold 0.5
    training_reason    VARCHAR(30) NOT NULL DEFAULT 'initial'
);

-- Columns added after the first release: keep older databases upgradeable
ALTER TABLE model_runs ADD COLUMN IF NOT EXISTS cv_scores JSONB;
ALTER TABLE model_runs ADD COLUMN IF NOT EXISTS decision_threshold NUMERIC(4,3) NOT NULL DEFAULT 0.5;
ALTER TABLE model_runs ADD COLUMN IF NOT EXISTS metrics_at_default JSONB;
ALTER TABLE model_runs ADD COLUMN IF NOT EXISTS training_reason VARCHAR(30) NOT NULL DEFAULT 'initial';

-- Only one active model at a time
CREATE UNIQUE INDEX IF NOT EXISTS ux_model_runs_one_active
    ON model_runs (is_active) WHERE is_active;

CREATE TABLE IF NOT EXISTS predictions (
    prediction_id     BIGSERIAL PRIMARY KEY,
    customer_id       VARCHAR(20) NOT NULL REFERENCES customers(customer_id) ON DELETE CASCADE,
    run_id            INTEGER     NOT NULL REFERENCES model_runs(run_id) ON DELETE CASCADE,
    churn_probability NUMERIC(5,4) NOT NULL CHECK (churn_probability BETWEEN 0 AND 1),
    predicted_churn   BOOLEAN     NOT NULL,
    risk_segment      VARCHAR(10) NOT NULL CHECK (risk_segment IN ('Low','Medium','High')),
    data_split        VARCHAR(10) NOT NULL DEFAULT 'scoring'
                      CHECK (data_split IN ('train','test','scoring','live')),
    predicted_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (customer_id, run_id)
);

-- Model monitoring log: one row per health check of the active model.
-- Written by ml/monitor.py (and ml/retrain.py, which acts on the result).
CREATE TABLE IF NOT EXISTS model_monitoring (
    check_id          SERIAL PRIMARY KEY,
    run_id            INTEGER     NOT NULL REFERENCES model_runs(run_id) ON DELETE CASCADE,
    checked_at        TIMESTAMPTZ NOT NULL DEFAULT now(),
    reference_rows    INTEGER     NOT NULL,     -- customers the model was trained on
    current_rows      INTEGER     NOT NULL,     -- customers added after training
    new_labels        INTEGER     NOT NULL,     -- outcomes observed after training
    psi               JSONB       NOT NULL,     -- Population Stability Index per feature
    max_psi           NUMERIC(6,4),
    current_f1        NUMERIC(6,4),             -- F1 on newly labelled customers
    model_age_days    NUMERIC(6,1) NOT NULL,
    status            VARCHAR(10) NOT NULL CHECK (status IN ('OK','WARNING','RETRAIN')),
    reasons           JSONB       NOT NULL DEFAULT '[]'::jsonb,
    action            VARCHAR(20) NOT NULL DEFAULT 'none'
                      CHECK (action IN ('none','retrained','kept_champion')),
    new_run_id        INTEGER     REFERENCES model_runs(run_id) ON DELETE SET NULL
);

-- ---------- Indexes -----------------------------------------------------
CREATE INDEX IF NOT EXISTS ix_monitoring_run ON model_monitoring (run_id, checked_at DESC);
CREATE INDEX IF NOT EXISTS ix_accounts_contract   ON accounts (contract_type_id);
CREATE INDEX IF NOT EXISTS ix_accounts_payment    ON accounts (payment_method_id);
CREATE INDEX IF NOT EXISTS ix_services_internet   ON services (internet_service_id);
CREATE INDEX IF NOT EXISTS ix_pred_run_prob       ON predictions (run_id, churn_probability DESC);
CREATE INDEX IF NOT EXISTS ix_pred_run_segment    ON predictions (run_id, risk_segment);

-- ---------- Feature view: the single SQL source for the ML model --------
CREATE OR REPLACE VIEW v_customer_features AS
SELECT c.customer_id,
       c.gender,
       c.senior_citizen,
       c.partner,
       c.dependents,
       a.tenure_months,
       ct.name  AS contract_type,
       pm.name  AS payment_method,
       a.paperless_billing,
       a.monthly_charges,
       a.total_charges,
       s.phone_service,
       s.multiple_lines,
       ist.name AS internet_service,
       s.online_security,
       s.online_backup,
       s.device_protection,
       s.tech_support,
       s.streaming_tv,
       s.streaming_movies,
       cl.churned
FROM customers c
JOIN accounts               a   ON a.customer_id = c.customer_id
JOIN services               s   ON s.customer_id = c.customer_id
JOIN contract_types         ct  ON ct.contract_type_id = a.contract_type_id
JOIN payment_methods        pm  ON pm.payment_method_id = a.payment_method_id
JOIN internet_service_types ist ON ist.internet_service_id = s.internet_service_id
LEFT JOIN churn_labels      cl  ON cl.customer_id = c.customer_id;

-- Latest prediction of the active model, joined with customer data (for the UI)
CREATE OR REPLACE VIEW v_latest_predictions AS
SELECT p.prediction_id, p.customer_id, p.run_id, p.churn_probability,
       p.predicted_churn, p.risk_segment, p.data_split, p.predicted_at,
       f.tenure_months, f.contract_type, f.monthly_charges, f.internet_service,
       f.payment_method, f.churned AS actual_churn
FROM predictions p
JOIN model_runs mr ON mr.run_id = p.run_id AND mr.is_active
JOIN v_customer_features f ON f.customer_id = p.customer_id;

-- ---------- Document-style table (benchmark only) ----------------------
-- Same data stored as one JSONB document per customer, to compare the
-- relational (normalised + JOIN) structure against a document structure.
CREATE TABLE IF NOT EXISTS customer_documents (
    customer_id VARCHAR(20) PRIMARY KEY,
    doc         JSONB NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_customer_documents_gin ON customer_documents USING GIN (doc);

-- ---------- Cache layer: materialized views for the dashboard -----------
-- The dashboard's KPI and segment queries aggregate every prediction of the
-- active model through two views and a 6-way join. Their results only change
-- when data changes, so they are stored as materialized views (a cache inside
-- the database). Statement-level triggers mark the cache as stale whenever the
-- underlying tables change; the API calls refresh_dashboard_cache() before
-- reading, which refreshes the views only if they are stale.

CREATE TABLE IF NOT EXISTS cache_state (
    cache_name      VARCHAR(40) PRIMARY KEY,
    is_stale        BOOLEAN     NOT NULL DEFAULT TRUE,
    invalidated_at  TIMESTAMPTZ,
    refreshed_at    TIMESTAMPTZ,
    refresh_count   INTEGER     NOT NULL DEFAULT 0,
    last_refresh_ms NUMERIC(10,2)
);
INSERT INTO cache_state (cache_name) VALUES ('dashboard') ON CONFLICT DO NOTHING;

CREATE MATERIALIZED VIEW IF NOT EXISTS mv_dashboard_summary AS
SELECT mr.run_id, mr.algorithm, mr.accuracy, mr.precision_score, mr.recall,
       mr.f1_score, mr.roc_auc, mr.trained_at, mr.decision_threshold, mr.cv_scores,
       (SELECT count(*) FROM customers)                    AS total_customers,
       (SELECT count(*) FROM churn_labels WHERE churned)   AS actual_churned,
       count(p.*)                                          AS scored,
       count(*) FILTER (WHERE p.risk_segment = 'High')     AS high_risk,
       round(avg(p.churn_probability)::numeric, 4)         AS avg_probability
FROM model_runs mr
LEFT JOIN predictions p ON p.run_id = mr.run_id
WHERE mr.is_active
GROUP BY mr.run_id;
CREATE UNIQUE INDEX IF NOT EXISTS ux_mv_dashboard_summary ON mv_dashboard_summary (run_id);

CREATE MATERIALIZED VIEW IF NOT EXISTS mv_segment_stats AS
SELECT risk_segment,
       count(*)                                                         AS customers,
       round(avg(churn_probability)::numeric, 4)                        AS avg_probability,
       round(avg(monthly_charges)::numeric, 2)                          AS avg_monthly_charges,
       round(avg(CASE WHEN actual_churn THEN 1 ELSE 0 END)::numeric, 4) AS actual_churn_rate
FROM v_latest_predictions
GROUP BY risk_segment;
CREATE UNIQUE INDEX IF NOT EXISTS ux_mv_segment_stats ON mv_segment_stats (risk_segment);

-- Invalidation: any change to the source tables marks the cache as stale
CREATE OR REPLACE FUNCTION invalidate_dashboard_cache() RETURNS trigger
LANGUAGE plpgsql AS $$
BEGIN
    UPDATE cache_state SET is_stale = TRUE, invalidated_at = now()
    WHERE cache_name = 'dashboard' AND NOT is_stale;
    RETURN NULL;
END $$;

CREATE OR REPLACE TRIGGER trg_cache_predictions
    AFTER INSERT OR UPDATE OR DELETE OR TRUNCATE ON predictions
    FOR EACH STATEMENT EXECUTE FUNCTION invalidate_dashboard_cache();
CREATE OR REPLACE TRIGGER trg_cache_model_runs
    AFTER INSERT OR UPDATE OR DELETE OR TRUNCATE ON model_runs
    FOR EACH STATEMENT EXECUTE FUNCTION invalidate_dashboard_cache();
CREATE OR REPLACE TRIGGER trg_cache_customers
    AFTER INSERT OR UPDATE OR DELETE OR TRUNCATE ON customers
    FOR EACH STATEMENT EXECUTE FUNCTION invalidate_dashboard_cache();
CREATE OR REPLACE TRIGGER trg_cache_churn_labels
    AFTER INSERT OR UPDATE OR DELETE OR TRUNCATE ON churn_labels
    FOR EACH STATEMENT EXECUTE FUNCTION invalidate_dashboard_cache();

-- Refresh on read: refresh only if stale (or when forced). The row lock on
-- cache_state makes concurrent requests wait instead of refreshing twice.
CREATE OR REPLACE FUNCTION refresh_dashboard_cache(force BOOLEAN DEFAULT FALSE)
RETURNS BOOLEAN LANGUAGE plpgsql AS $$
DECLARE
    stale BOOLEAN;
    t0    TIMESTAMPTZ;
BEGIN
    SELECT is_stale INTO stale FROM cache_state WHERE cache_name = 'dashboard' FOR UPDATE;
    IF NOT stale AND NOT force THEN
        RETURN FALSE;                       -- cache hit
    END IF;
    t0 := clock_timestamp();
    REFRESH MATERIALIZED VIEW mv_dashboard_summary;
    REFRESH MATERIALIZED VIEW mv_segment_stats;
    UPDATE cache_state
    SET is_stale = FALSE, refreshed_at = now(), refresh_count = refresh_count + 1,
        last_refresh_ms = round((extract(epoch FROM clock_timestamp() - t0) * 1000)::numeric, 2)
    WHERE cache_name = 'dashboard';
    RETURN TRUE;                            -- cache miss, refreshed
END $$;
