# AI-Powered Smart Recruitment System

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/machine--learning-Scikit--Learn-orange.svg)](https://scikit-learn.org/)

An automated candidate screening and ranking system built using **Python**, **Scikit-Learn**, **TF-IDF Vectorization**, cosine similarity, and a **Random Forest Regressor**. It compares candidate profiles against job descriptions and produces ranked candidate recommendations and summary reports.

---

## Key Features

- **TF-IDF Semantic Matching:** Vectorizes combined candidate fields (`skills`, `education`, `domain`, `previous_role`) with `TfidfVectorizer(stop_words='english')` and computes cosine similarity against job descriptions.
- **Random Forest Suitability Model:** Trains a `RandomForestRegressor(n_estimators=100, random_state=42)` on TF-IDF features combined with `experience_years`.
- **Weighted Ranking Score:** Ranks candidates using:
  `final_match_score = ((relevance_similarity * 0.6) + (suitability_score * 0.4)) * 100`
- **Report Export Scripts:** Generates formatted text (`output/ranking_report.txt`) and JSON (`output/ranking_summary.json`) ranking summaries via `generate_sample_output.py`.

---

## Project Structure

```text
ai-smart-recruitment-system/
├── data/
│   └── candidates.csv           # Candidate dataset
├── src/
│   └── ranker.py                # SmartRecruitmentSystem (TF-IDF + Random Forest + ranking)
├── output/
│   ├── ranking_report.txt       # Generated text ranking report
│   └── ranking_summary.json     # Generated JSON ranking summary
├── main.py                      # CLI demo running multiple sample job queries
├── generate_sample_output.py    # Exports TXT and JSON reports to output/
├── generate_output.js           # Node.js helper script for sample output generation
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

4. **Generate report files (`output/ranking_report.txt` and `output/ranking_summary.json`):**
   ```bash
   python generate_sample_output.py
   ```

5. **Run the ranker module directly:**
   ```bash
   python src/ranker.py
   ```

---

## Sample Output

From `output/ranking_report.txt` for query:
`"Seeking Python Machine Learning Engineer with Scikit-Learn, SQL, and Data Analytics experience."`

```text
Candidate ID | Candidate Name | Experience | Suitability Score | Match % | Primary Tech Stack
----------------------------------------------------------------------------------------------------
101          | Aarav Sharma   | 4 Years    | 0.92              | 94.5%   | Python, ML, Scikit-Learn, SQL
105          | Vikram Singh   | 3 Years    | 0.88              | 88.2%   | Python, Scikit-Learn, Data Analytics
107          | Karan Joshi    | 6 Years    | 0.97              | 84.0%   | Python, PyTorch, TensorFlow, NLP
106          | Neha Gupta     | 2 Years    | 0.84              | 76.5%   | Python, Django, Node.js, React
102          | Diya Patel     | 2 Years    | 0.78              | 65.0%   | Java, SQL, Spring Boot, REST APIs
```

---

## Author

**Elikante Charan**
- GitHub: [@elikantecharan](https://github.com/elikantecharan)
- Email: [elikantecharan@gmail.com](mailto:elikantecharan@gmail.com)
- Portfolio: [https://elikantecharan.github.io/portfolio/](https://elikantecharan.github.io/portfolio/)
