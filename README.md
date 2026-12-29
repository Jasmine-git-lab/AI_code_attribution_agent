# AI Code Attribution Agent

A local, read-only Python application with a **Streamlit** dashboard that analyses an already completed Python project and estimates whether files exhibit **human-like**, **AI-like**, or **uncertain/inconclusive** coding signals.

> **Honest Limitation Notice:** Static source code alone **cannot prove** whether code was written by an AI or a human with 100% accuracy. No validated labelled ML training dataset is bundled with this app, so all classifications are **transparent heuristic estimates**, never verified authorship measurements.

---

## Features

- **No Git / No API Keys / No Database Required:** Works completely locally and never modifies or deletes your project files.
- **Recursive File Scanning:** Discovers `.py` files while skipping `.venv`, `venv`, `__pycache__`, `site-packages`, `node_modules`, `build`, `dist`, `.git`, and cache/metadata directories.
- **Safe Code Parsing:** Uses Python's `ast` and `tokenize` modules to extract functions, classes, docstrings, comments, line counts, and handle syntax/encoding errors gracefully.
- **5-Category Feature Extraction:**
  - **A. Structural:** functions, classes, methods, avg/max function length, loops, conditionals, nesting depth, imports, returns, try/except, comprehensions, type annotations.
  - **B. Documentation:** comment-to-code ratio, docstring frequency, avg docstring length, structured docstring ratio, documentation consistency, `TODO`/`FIXME` notes.
  - **C. Naming & Formatting:** variable/identifier lengths, naming consistency (`snake_case`/`PascalCase`), indentation/quote/whitespace consistency, line-length stats.
  - **D. Complexity & Repetition:** cyclomatic complexity (via **Radon** if available, otherwise AST McCabe fallback), maintainability index (Radon), normalized line repetition, AST n-gram structural similarity between functions.
  - **E. Statistical:** token diversity (TTR), Shannon token entropy, identifier frequencies, keyword/operator/literal ratios, function-length coefficient of variation.
- **Balanced Heuristic Attribution Engine:**
  - Separates evidence into **AI-like**, **Human-like**, and **Uncertain/Neutral** signals.
  - Does **not** treat clean code as AI, messy code as human, long comments as AI, or repeated code as AI.
  - Marks small files, syntax-error files, and mixed-signal files as **Uncertain / Inconclusive**.
  - Caps heuristic confidence at `Low–Moderate` and avoids misleading line-based "AI % written" claims.
  - Ready for future ML integration (`evaluate_with_labelled_dataset()` in `analyzer/attribution_engine.py`) when a real labelled dataset is supplied.
- **Interactive Streamlit Dashboard:**
  1. Project Overview
  2. Attribution Summary
  3. File-wise Analysis (filterable & sortable)
  4. Code Features (A–E + per-function table)
  5. Visual Charts (Plotly, with Streamlit native fallback)
  6. Detailed Evidence & read-only source preview
  7. Export Report (JSON, CSV, Text Summary, plus local bundle save to `./reports/`)

---

## Project Structure

```text
AI_code_attribution_agent/
├── app.py                     # Streamlit dashboard application
├── requirements.txt           # Python dependencies
├── README.md                  # Setup, usage, and methodology guide
├── analyzer/
│   ├── __init__.py
│   ├── file_scanner.py        # Recursive read-only .py file discovery
│   ├── code_parser.py         # Safe AST + tokenize parser
│   ├── feature_extractor.py   # Categories A–E + Radon/AST complexity
│   ├── attribution_engine.py  # Transparent heuristic engine + ML hook
│   └── report_generator.py    # JSON, CSV, and TXT report generators
├── utils/
│   ├── __init__.py
│   └── helpers.py             # Naming checks, entropy, folder picker, validation
├── sample_projects/
│   └── demo_mixed_project/    # Bundled demo project (safe for quick testing)
├── reports/                   # Saved report bundles
└── tests/
    └── test_analyzer.py       # Automated unittest suite
```

---

## Setup & Launch

1. **Install dependencies:**

```bash
pip install -r requirements.txt
```

*(Note: `radon` and `plotly` are optional — the app falls back to AST McCabe complexity and Streamlit charts if either is unavailable.)*

2. **Run the unit tests:**

```bash
python -m unittest discover -s tests -v
```

3. **Launch the Streamlit app:**

```bash
streamlit run app.py
```

4. In the browser sidebar:
   - Enter any local Python project folder path (or click **Browse Folder** / **Load Demo**).
   - Click **Analyse Project**.

---

## How the Attribution Engine Works

Each file with at least `min_code_lines` (default: 15) parseable code lines is evaluated against weighted heuristic rules across documentation template uniformity, informal developer markers (`TODO`/`FIXME`/`HACK`), type annotation uniformity, formatting/quote variance, naming style/shorthand, function-size variance, defensive `try/except` patterns, and branching complexity.

- **AI-like & Human-like scores (0–100)** measure *observable signal strength*, **not** probability of authorship.
- **Net balance** = `AI signal score - Human signal score`.
- If total signals are weak or `|net balance| < decision_margin` (default ±16), the file is reported as **Uncertain / Inconclusive**.
- Code repetition and structural similarity are logged explicitly as **neutral/uncertain** because CRUD code, tests, copy-paste, and generated code all exhibit repetition.

---

## Real Machine Learning Integration (`AggressiveBag/VKR_Dataset`)

The app integrates a **real scikit-learn `RandomForestClassifier` pipeline** (`SimpleImputer(strategy="median")` + `RandomForestClassifier`) trained on the public Hugging Face dataset [`AggressiveBag/VKR_Dataset`](https://huggingface.co/datasets/AggressiveBag/VKR_Dataset), while keeping the original balanced heuristic engine available as a separate fallback mode.

### Dataset Inspection & Leakage Prevention
- **Source schema:** `id`, `question_id`, `language`, `code`, `label` (`0` = Human, `1` = AI), single `train` split (`80,958` Python rows, `8,765` unique `question_id`s).
- **Cleaning (`analyzer/dataset_loader.py`):**
  - Dropped 25 extreme outlier snippets (`>30,000` chars; max raw row was 654,744 chars) and 16 very short snippets (`<20` chars).
  - Removed **125 rows** across normalized code hashes with **conflicting labels** (`0` and `1`).
  - Deduplicated **9,801 exact duplicate** code rows before splitting (77 duplicates spanned multiple `question_id`s).
  - Cleaned pool: `70,991` unique samples (`39,674` Human, `31,317` AI).
- **Leakage-free splitting:** Uses **`GroupShuffleSplit` by `question_id`** (not random row splits) and asserts both `question_id_disjoint=True` and `code_hash_disjoint=True` between train and test splits.
- **Exact train/predict parity:** Both training (`train_model.py`) and live project scanning reuse `analyzer.code_parser.parse_python_source` and `analyzer.feature_extractor.extract_file_features` identically (`78` numeric features).

### Train / Retrain the Model

```bash
# Train on 1,500 complete question_id groups (~12k rows, fast ~2 min on 4 cores)
python train_model.py --max-groups 1500 --workers 3 --n-estimators 250 --cv-folds 5

# Train on all 8,765 question_id groups (~71k rows)
python train_model.py

# Train on a custom local CSV (columns: code, label [, question_id, id])
python train_model.py --csv path/to/your_dataset.csv
```

### Actual Held-Out Evaluation (`v1.0.0`, 1,500 `question_id` groups / 12,106 valid AST rows)
- **Train / Test split:** `9,710` train rows (`1,200` `question_id`s) / `2,396` test rows (`300` `question_id`s)
- **Test Accuracy:** `0.9324` | **Precision (AI):** `0.9486` | **Recall (AI):** `0.8945` | **F1 (AI):** `0.9207` | **ROC-AUC:** `0.9763`
- **Confusion Matrix:** `[[1293, 51], [111, 941]]` (rows = True `[Human, AI]`, cols = Pred `[Human, AI]`)
- **5-Fold `GroupKFold` CV (train split):** F1 = `0.9134 ± 0.0057`, Accuracy = `0.9255 ± 0.0046`

### Crucial Domain-Shift Limitation
`AggressiveBag/VKR_Dataset` consists of **single-file competitive programming / Q&A solutions**, NOT complete multi-file software projects. Its top predictive features (`num_imported_names`, `num_imports`, `avg_identifier_length`, `avg_variable_name_length`, `blank_line_ratio`) strongly separate terse competitive-programming human solutions from verbose LLM solutions — **they do NOT generalize cleanly to professional software repositories**, where human code also uses imports, descriptive names, and blank lines. Always treat probabilities and code-line-weighted scores as statistical indicators, **never** as verified authorship percentages.

---

## Known Limitations & Future Improvements

- **False positives:** Clean, well-typed human code formatted with Black/Ruff and Google-style docstrings can look identical to AI-generated code.
- **False negatives:** AI code prompted to be concise, or later edited by humans, often resembles human-written code.
- **No ground-truth authorship:** Without development provenance or a validated training benchmark, heuristic scores cannot establish exact authorship percentages.
- **Future improvements (P2):**
  - Integrate a validated, real-world labelled dataset into `evaluate_with_labelled_dataset()`.
  - Add cross-file code clone detection.
  - Extend parsing to additional languages (JS/TS, Java, Go).
  - Optional local/opt-in LLM qualitative review (never required).
