import numpy as np
import pandas as pd
import pytest

from src.cleaning import (
    binarise_target,
    clip_age,
    consolidate_company_size,
    consolidate_geography,
    drop_low_info_columns,
    standardise_gender,
)
from src.config import COLS_TO_DROP, TARGET_COL


# ---------------------------------------------------------------------------
# Gender standardisation
# ---------------------------------------------------------------------------
class TestStandardiseGender:
    def _make(self, values):
        return pd.DataFrame({"gender": values})

    def test_known_mappings(self):
        df = self._make(["Male", "Female", "Woman", "MALE", "f", "Man"])
        result = standardise_gender(df)["gender"].tolist()
        assert result == ["Male", "Female", "Female", "Male", "Female", "Male"]

    def test_non_binary_variants(self):
        df = self._make(["non-binary", "Non-Binary", "nonbinary", "non binary"])
        result = standardise_gender(df)["gender"].tolist()
        assert all(v == "Non-Binary" for v in result)

    def test_unknown_becomes_other(self):
        df = self._make(["alien", "xyzzy", ""])
        result = standardise_gender(df)["gender"].tolist()
        assert all(v == "Other" for v in result)


# ---------------------------------------------------------------------------
# Age clipping
# ---------------------------------------------------------------------------
class TestClipAge:
    def _make(self, ages):
        return pd.DataFrame({"age": ages})

    def test_valid_ages_unchanged(self):
        df = self._make([18, 25, 50, 90])
        result = clip_age(df)["age"].tolist()
        assert result == [18.0, 25.0, 50.0, 90.0]

    def test_outliers_become_nan(self):
        df = self._make([0, 15, 95, 150, 999])
        result = clip_age(df)["age"]
        assert result.isna().all()

    def test_non_numeric_becomes_nan(self):
        df = self._make(["thirty", "abc"])
        result = clip_age(df)["age"]
        assert result.isna().all()


# ---------------------------------------------------------------------------
# Company size consolidation
# ---------------------------------------------------------------------------
class TestConsolidateCompanySize:
    def _make(self, values):
        return pd.DataFrame({"company_size": values})

    def test_canonical_values_unchanged(self):
        df = self._make(["1-25", "26-100", "101-500", "500+"])
        result = consolidate_company_size(df)["company_size"].tolist()
        assert result == ["1-25", "26-100", "101-500", "500+"]

    def test_large_variants_map_to_500_plus(self):
        df = self._make(["more than 1000", "1000+"])
        result = consolidate_company_size(df)["company_size"].tolist()
        assert all(v == "500+" for v in result)

    def test_unknown_maps_to_unknown(self):
        df = self._make(["huge", "tiny", "???"])
        result = consolidate_company_size(df)["company_size"].tolist()
        assert all(v == "Unknown" for v in result)


# ---------------------------------------------------------------------------
# Target binarisation
# ---------------------------------------------------------------------------
class TestBinariseTarget:
    def _make(self, values):
        return pd.DataFrame({TARGET_COL: values})

    def test_yes_no(self):
        df = self._make(["Yes", "No", "yes", "NO", " Yes "])
        result = binarise_target(df)[TARGET_COL].tolist()
        assert result == [1, 0, 1, 0, 1]


# ---------------------------------------------------------------------------
# Drop columns
# ---------------------------------------------------------------------------
class TestDropLowInfoColumns:
    def test_explicit_drops_removed(self):
        # Create a df with all drop-listed columns present (plus one keeper)
        cols = COLS_TO_DROP + ["age", TARGET_COL]
        df = pd.DataFrame(np.zeros((5, len(cols))), columns=cols)
        result = drop_low_info_columns(df)
        for c in COLS_TO_DROP:
            assert c not in result.columns

    def test_dynamic_high_null_drop(self):
        # Column "mostly_null" has 90 % nulls → should be dropped
        df = pd.DataFrame({
            "age": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
            "mostly_null": [None] * 9 + [1],
        })
        result = drop_low_info_columns(df)
        assert "mostly_null" not in result.columns
        assert "age" in result.columns


# ---------------------------------------------------------------------------
# Geography consolidation
# ---------------------------------------------------------------------------
class TestConsolidateGeography:
    def test_rare_countries_become_other(self):
        # 6 US, 3 UK, 1 each of DE, FR, IT  →  DE/FR/IT are rare (<3)
        countries = ["US"] * 6 + ["UK"] * 3 + ["DE", "FR", "IT"]
        df = pd.DataFrame({"work_country": countries})
        result = consolidate_geography(df, min_country=3)
        assert set(result["work_country"].unique()) == {"US", "UK", "Other"}
