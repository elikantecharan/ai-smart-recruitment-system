import os
import pandas as pd
import pytest

from src.ranker import SmartRecruitmentSystem

DATA_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "candidates.csv")
SAMPLE_QUERY = (
    "Seeking Python Machine Learning Engineer with Scikit-Learn, SQL, "
    "and Data Analytics experience."
)


def test_top_candidate_and_exact_score():
    system = SmartRecruitmentSystem(DATA_PATH)
    ranked = system.rank_candidates(SAMPLE_QUERY, top_n=5)

    assert len(ranked) == 5
    assert list(ranked["candidate_id"]) == [101, 105, 107, 103, 108]
    assert ranked.iloc[0]["name"] == "Aarav Sharma"
    assert ranked.iloc[0]["final_match_score"] == pytest.approx(77.523335, abs=1e-5)


def test_scores_sorted_descending():
    system = SmartRecruitmentSystem(DATA_PATH)
    ranked = system.rank_candidates(SAMPLE_QUERY, top_n=8)
    scores = list(ranked["final_match_score"])

    assert scores == sorted(scores, reverse=True)
    assert all(0.0 <= s <= 100.0 for s in scores)


def test_include_breakdown_matches_formula():
    system = SmartRecruitmentSystem(DATA_PATH)
    ranked = system.rank_candidates(SAMPLE_QUERY, top_n=3, include_breakdown=True)

    assert "relevance_similarity" in ranked.columns
    assert "suitability_score" in ranked.columns
    for _, row in ranked.iterrows():
        expected = ((row["relevance_similarity"] * 0.6) + (row["suitability_score"] * 0.4)) * 100
        assert row["final_match_score"] == pytest.approx(expected, abs=1e-9)


@pytest.mark.parametrize("bad_query", ["", "   ", "\n\t"])
def test_empty_query_raises_value_error(bad_query):
    system = SmartRecruitmentSystem(DATA_PATH)
    with pytest.raises(ValueError):
        system.rank_candidates(bad_query)


@pytest.mark.parametrize("bad_top_n", [0, -1])
def test_invalid_top_n_raises_value_error(bad_top_n):
    system = SmartRecruitmentSystem(DATA_PATH)
    with pytest.raises(ValueError):
        system.rank_candidates(SAMPLE_QUERY, top_n=bad_top_n)


def test_missing_columns_raises_value_error(tmp_path):
    bad_csv = tmp_path / "bad.csv"
    pd.DataFrame({"candidate_id": [1], "name": ["Test"]}).to_csv(bad_csv, index=False)

    with pytest.raises(ValueError, match="missing required columns"):
        SmartRecruitmentSystem(str(bad_csv))


def test_missing_file_raises_file_not_found(tmp_path):
    with pytest.raises(FileNotFoundError):
        SmartRecruitmentSystem(str(tmp_path / "does_not_exist.csv"))
