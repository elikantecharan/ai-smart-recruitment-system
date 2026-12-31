import os
from typing import Set

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

REQUIRED_COLUMNS: Set[str] = {
    "candidate_id",
    "name",
    "experience_years",
    "education",
    "skills",
    "domain",
    "previous_role",
    "suitability_score",
}


class SmartRecruitmentSystem:
    """Rank candidates against a job description using TF-IDF similarity and weighted scoring."""

    def __init__(
        self,
        dataset_path: str,
        similarity_weight: float = 0.6,
        suitability_weight: float = 0.4,
    ) -> None:
        if not os.path.exists(dataset_path):
            raise FileNotFoundError(f"Dataset not found: {dataset_path}")

        self.dataset_path = dataset_path
        self.similarity_weight = similarity_weight
        self.suitability_weight = suitability_weight
        self.df = self._load_and_validate_dataset(dataset_path)
        self.vectorizer = TfidfVectorizer(stop_words="english")
        self.candidate_vectors = self.vectorizer.fit_transform(self.df["combined_features"])

    def _load_and_validate_dataset(self, dataset_path: str) -> pd.DataFrame:
        df = pd.read_csv(dataset_path)
        missing = REQUIRED_COLUMNS - set(df.columns)
        if missing:
            raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")
        if df.empty:
            raise ValueError("Dataset cannot be empty.")

        df = df.copy()
        text_cols = ["skills", "education", "domain", "previous_role"]
        for col in text_cols:
            df[col] = df[col].fillna("").astype(str)

        df["combined_features"] = (
            df["skills"] + " " + df["education"] + " " + df["domain"] + " " + df["previous_role"]
        )
        return df

    def rank_candidates(
        self,
        job_description: str,
        top_n: int = 5,
        include_breakdown: bool = False,
    ) -> pd.DataFrame:
        """Rank candidates using TF-IDF cosine similarity and the dataset suitability score.

        final_match_score = ((relevance_similarity * similarity_weight)
                             + (suitability_score * suitability_weight)) * 100
        """
        if not isinstance(job_description, str) or not job_description.strip():
            raise ValueError("job_description must be a non-empty string.")
        if top_n < 1:
            raise ValueError("top_n must be at least 1.")

        job_vector = self.vectorizer.transform([job_description])
        similarity_scores = cosine_similarity(job_vector, self.candidate_vectors).flatten()

        results = self.df.copy()
        results["relevance_similarity"] = similarity_scores
        results["final_match_score"] = (
            (results["relevance_similarity"] * self.similarity_weight)
            + (results["suitability_score"] * self.suitability_weight)
        ) * 100

        ranked = results.sort_values(by="final_match_score", ascending=False)
        columns = ["candidate_id", "name", "experience_years", "skills"]
        if include_breakdown:
            columns.extend(["relevance_similarity", "suitability_score"])
        columns.append("final_match_score")

        return ranked[columns].head(top_n)


if __name__ == "__main__":
    current_dir = os.path.dirname(os.path.abspath(__file__))
    data_path = os.path.join(os.path.dirname(current_dir), "data", "candidates.csv")

    system = SmartRecruitmentSystem(data_path)
    job_req = (
        "Seeking Python Machine Learning Engineer with Scikit-Learn, SQL, "
        "and Data Analytics experience."
    )

    print("\n--- JOB REQUIREMENTS ---")
    print(job_req)
    print("\n--- TOP RANKED CANDIDATES ---")
    top_candidates = system.rank_candidates(job_req)
    print(top_candidates.to_string(index=False))
