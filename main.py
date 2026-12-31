import argparse
import os
import sys

from src.ranker import SmartRecruitmentSystem

DEFAULT_QUERIES = [
    "Python Machine Learning Engineer with Scikit-Learn, Pandas, and SQL skills.",
    "Full-Stack Web Developer with React, Node.js, and MongoDB experience.",
    "Deep Learning AI Researcher proficient in PyTorch, Computer Vision, and NLP.",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Rank candidates against job descriptions using TF-IDF and weighted scoring."
    )
    parser.add_argument(
        "--query",
        type=str,
        help="Custom job description query. If omitted, runs 3 sample queries.",
    )
    parser.add_argument(
        "--top",
        type=int,
        default=3,
        help="Number of top candidates to display per query (default: 3).",
    )
    parser.add_argument(
        "--data",
        type=str,
        default=os.path.join(os.path.dirname(__file__), "data", "candidates.csv"),
        help="Path to candidate CSV dataset.",
    )
    parser.add_argument(
        "--breakdown",
        action="store_true",
        help="Show TF-IDF similarity and CSV suitability score components.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    print("=" * 60)
    print("      AI-POWERED SMART RECRUITMENT & RANKING SYSTEM")
    print("=" * 60)

    try:
        print("[+] Loading candidate dataset and fitting TF-IDF vectorizer...")
        system = SmartRecruitmentSystem(args.data)
        print(f"[+] Loaded {len(system.df)} candidates successfully.\n")

        queries = [args.query] if args.query else DEFAULT_QUERIES
        for i, job in enumerate(queries, 1):
            print(f"\nQuery #{i}: \"{job}\"")
            print("-" * 60)
            ranked = system.rank_candidates(
                job,
                top_n=args.top,
                include_breakdown=args.breakdown,
            )
            for _, row in ranked.iterrows():
                base = (
                    f"  Score: {row['final_match_score']:.2f}% | "
                    f"ID: {row['candidate_id']} | "
                    f"{row['name']} ({row['experience_years']} yrs exp) | "
                    f"Skills: {row['skills']}"
                )
                if args.breakdown:
                    base += (
                        f" | TF-IDF: {row['relevance_similarity']:.3f}"
                        f" | Suitability: {row['suitability_score']:.2f}"
                    )
                print(base)
            print("-" * 60)

        print("\nScreening completed successfully.")
        return 0
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
