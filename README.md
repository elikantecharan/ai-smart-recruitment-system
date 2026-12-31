# AI-Powered Smart Recruitment System

[![CI](https://github.com/elikantecharan/ai-smart-recruitment-system/actions/workflows/ci.yml/badge.svg)](https://github.com/elikantecharan/ai-smart-recruitment-system/actions/workflows/ci.yml)
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/machine--learning-Scikit--Learn-orange.svg)](https://scikit-learn.org/)

An automated candidate screening and ranking system built using **Python**, **Scikit-Learn**, **TF-IDF Vectorization**, and cosine similarity. It compares candidate profiles against job descriptions and produces ranked candidate recommendations and summary reports.

---

## Key Features

- **TF-IDF Keyword Matching:** Vectorizes combined candidate fields (`skills`, `education`, `domain`, `previous_role`) with `TfidfVectorizer(stop_words='english')` and computes cosine similarity against job descriptions.
- **Weighted Ranking Score:** Ranks candidates using:
  `final_match_score = ((relevance_similarity * 0.6) + (suitability_score * 0.4)) * 100`
  (`suitability_score` comes from the sample dataset of 8 candidates).
- **CLI with Score Breakdown:** Supports custom `--query`, `--top`, `--data`, and `--breakdown` flags via `main.py` with input and dataset validation.
- **Report Export Scripts:** Generates formatted text (`output/ranking_report.txt`) and JSON (`output/ranking_summary.json`) ranking summaries via `generate_sample_output.py`.
- **Unit Tests & CI:** Includes `pytest` tests in `tests/test_ranker.py` run automatically on every push via GitHub Actions.

---

## Project Structure

```text
ai-smart-recruitment-system/
├── .github/workflows/ci.yml     # Automated pytest & CLI smoke-test workflow
├── data/
│   └── candidates.csv           # Candidate dataset
├── src/
│   └── ranker.py                # SmartRecruitmentSystem (TF-IDF + weighted ranking)
├── tests/
│   └── test_ranker.py           # Unit tests for ranking, breakdown, and validation
├── output/
│   ├── ranking_report.txt       # Generated text ranking report
│   └── ranking_summary.json     # Generated JSON ranking summary
├── main.py                      # CLI demo with --query, --top, --data, --breakdown
├── generate_sample_output.py    # Exports TXT and JSON reports to output/
├── requirements.txt             # Python dependencies
└── README.md                    # Documentation and usage guide
```

---

## Quick Start & Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/elikantecharan/ai-smart-recruitment-system.git
   cd ai-smart-recruitment-system
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the CLI demo (3 sample job queries):**
   ```bash
   python main.py
   ```

4. **Run a custom query with score breakdown:**
   ```bash
   python main.py --query "React Node.js developer" --top 5 --breakdown
   ```

5. **Generate report files (`output/ranking_report.txt` and `output/ranking_summary.json`):**
   ```bash
   python generate_sample_output.py
   ```

6. **Run the unit tests:**
   ```bash
   pip install pytest
   pytest -v
   ```

---

## Sample Output

Output of `python src/ranker.py` for query:
`"Seeking Python Machine Learning Engineer with Scikit-Learn, SQL, and Data Analytics experience."`

```text
 candidate_id         name  experience_years                                           skills  final_match_score
          101 Aarav Sharma                 4   Python Machine Learning Scikit-Learn SQL Pandas          77.523335
          105 Vikram Singh                 3 Python Scikit-Learn Data Analytics SQL Statistics          72.017152
          107  Karan Joshi                 6    Python PyTorch TensorFlow Machine Learning NLP          55.377335
          103  Rohan Verma                 5  Python PyTorch Deep Learning Computer Vision NLP          44.738184
          108  Pooja Reddy                 1                  Java Python SQL Data Structures          43.925326
```

---

## Author

**Elikante Charan**
- GitHub: [@elikantecharan](https://github.com/elikantecharan)
- Email: [elikantecharan@gmail.com](mailto:elikantecharan@gmail.com)
- Portfolio: [https://elikantecharan.github.io/portfolio/](https://elikantecharan.github.io/portfolio/)
