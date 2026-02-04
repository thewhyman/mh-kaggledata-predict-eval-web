from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DATA_PATH = BASE_DIR / "data" / "mental_health_2016.csv"
MODEL_ARTIFACT_PATH = BASE_DIR / "model" / "model_pipeline.joblib"
FEATURE_COLS_PATH = BASE_DIR / "model" / "feature_columns.joblib"

# ---------------------------------------------------------------------------
# Target
# ---------------------------------------------------------------------------
TARGET_COL = "treatment"

# ---------------------------------------------------------------------------
# Train / test split
# ---------------------------------------------------------------------------
TEST_SIZE = 0.2
RANDOM_STATE = 42

# ---------------------------------------------------------------------------
# Columns to drop (previous-employer details, free-text, >50 % missing)
# ---------------------------------------------------------------------------
COLS_TO_DROP = [
    "mh_productivity_pct",
    "prev_mh_benefits",
    "prev_mh_options_known",
    "prev_mh_discussed",
    "prev_mh_resources",
    "prev_mh_anonymity",
    "prev_mh_neg_consequences",
    "prev_ph_neg_consequences",
    "prev_mh_comfortable_coworkers",
    "prev_mh_comfortable_supervisor",
    "prev_mh_as_serious_as_ph",
    "prev_mh_observed_neg_consequences",
    "ph_interview_why",
    "mh_interview_why",
    "mh_current_conditions",
    "mh_maybe_conditions",
    "mh_diagnosed_conditions",
]

# ---------------------------------------------------------------------------
# Feature-column buckets (used by the sklearn ColumnTransformer)
# ---------------------------------------------------------------------------
NUMERIC_COLS = ["age"]

# High-cardinality categoricals  →  OrdinalEncoder
HIGH_CARDINALITY_CATS = [
    "work_country",
    "resident_country",
    "work_state",
    "resident_state",
    "work_position",
]

# Low-cardinality categoricals  →  OneHotEncoder
# (everything that is kept and is not numeric and is not high-cardinality)
LOW_CARDINALITY_CATS = [
    "self_employed",
    "company_size",
    "tech_company",
    "mh_benefits",
    "mh_options_known",
    "mh_discussed",
    "mh_resources",
    "mh_anonymity",
    "mh_medical_leave",
    "mh_neg_consequences_employer",
    "ph_neg_consequences_employer",
    "mh_comfortable_coworkers",
    "mh_comfortable_supervisor",
    "mh_as_serious_as_ph",
    "mh_observed_neg_consequences",
    "previous_employers",
    "ph_interview",
    "mh_interview",
    "mh_career_hurt",
    "mh_viewed_negatively",
    "mh_share_friends_family",
    "mh_unsupportive_response",
    "mh_family_history",
    "mh_past",
    "mh_current",
    "mh_diagnosed",
    "mh_interfere_treated",
    "mh_interfere_not_treated",
    "gender",
    "work_remote",
]

# ---------------------------------------------------------------------------
# Gender normalisation map  (applied after .lower().strip())
# ---------------------------------------------------------------------------
GENDER_MAP = {
    "male": "Male",
    "m": "Male",
    "man": "Male",
    "female": "Female",
    "f": "Female",
    "woman": "Female",
    "non-binary": "Non-Binary",
    "nonbinary": "Non-Binary",
    "non binary": "Non-Binary",
    "other": "Other",
    "": "Other",
}

# ---------------------------------------------------------------------------
# Company-size normalisation map  (applied after .lower().strip())
# ---------------------------------------------------------------------------
COMPANY_SIZE_MAP = {
    "1-25": "1-25",
    "26-100": "26-100",
    "101-500": "101-500",
    "500+": "500+",
    "more than 1000": "500+",
    "1000+": "500+",
}
