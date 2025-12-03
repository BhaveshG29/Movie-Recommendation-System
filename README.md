# ALS vs SGD for Movie Recommendation Systems

## 📌 Project Overview

A comprehensive empirical comparison of **Alternating Least Squares (ALS)** and **Stochastic Gradient Descent (SGD)** for matrix factorization-based movie recommendations on the **MovieLens 100K dataset**. Both algorithms are implemented from scratch using NumPy, SciPy, and Pandas.

**Key Finding:** ALS achieves 5.1× better RMSE, 1.9× faster convergence, and 51.6% higher Recall@10 compared to SGD, while producing highly personalized recommendations with only 10% overlap in top-10 lists.

---

## 🗂️ Project Structure

```
.
├── codes/                          # Algorithm implementations
│   ├── ALS.py                     # Alternating Least Squares
│   ├── SGD.py                     # Stochastic Gradient Descent
│   └── error.py                   # Error handling utilities
│
├── notebooks/                      # Jupyter analysis
│   └── Analysis.ipynb             # Data preprocessing & exploration
│
├── metrics/                        # Evaluation & metrics
│   ├── Metrics.py                 # Metric computation (RMSE, MAE, Precision@10 ,Recall@10, NDCG@10)
│   └── figs/                      # Rank comparisons of recommended movies
│       ├── RANK_ALS.jpg
│       ├── RANK_SGD.jpg
│       └── RANK.jpg
│
├── data/                          # Dataset directory
│   ├── ml-100k/                   # MovieLens 100K dataset
│   │   ├── u.item                 # Movie metadata
│   │   ├── u.info                 # Dataset info
│   │   ├── u.data                 # Ratings data
│   │   └── ...
│   ├── u1/, u2/, u3/, u4/, u5/   # 5 standard train-test splits
│   ├── ua/, ub/                   # Combined train-test splits
│   └── (each contains *.base and *.test files)
│
├── output/                        # Experiment results
│   ├── ALS/                       # ALS convergence curves (Cost vs Iterations)
│   ├── SGD/                       # SGD convergence curves (Cost vs Iterations)
│   └── Metrics/                   # Comparative bar graphs (ALS vs SGD)
│
├── report.pdf                     # Full technical report (20+ pages)
├── requirements.txt               # Python dependencies
└── README.md                      # This file
```

---

## 🚀 Quick Start

### 1. Install Dependencies
```bash
pip3 install -r requirements.txt
```

### 2. Run Individual Algorithms
```bash
# Run ALS implementation
python3 codes/ALS.py

# Run SGD implementation
python3 codes/SGD.py

# Run error analysis
python3 codes/error.py

# Compute all metrics
python3 metrics/Metrics.py
```

### 3. Explore Results
```bash
# View convergence curves
open output/ALS/          # ALS cost function vs iterations
open output/SGD/          # SGD cost function vs iterations
open output/Metrics/      # Comparative performance bar graphs

# View rank comparisons
open metrics/figs/        # Top-10 movie rankings

# Read full report
open report.pdf
```

### 4. Data Analysis (Jupyter)
```bash
jupyter lab notebooks/Analysis.ipynb
```

---

## 📊 Key Metrics Comparison

| Metric | ALS | SGD |
|--------|-----|-----|
| **Time (s)** | 5.708 | 10.896 |
| **RMSE** | 0.009 | 0.047 |
| **MAE** | 0.003 | 0.030 |
|**Precision@10**| 0.285 | 0.264 |
| **Recall@10** | 0.564 | 0.372 |
| **NDCG@10** | 0.484 | 0.432 |

---

## 📁 Dataset Details

- **MovieLens 100K:** 100,000 ratings from 943 users on 1,682 movies (1995-1998)
- **Sparsity:** 95% to 99.4% sparse matrix
- **Splits:** 7 standard train-test splits (u1-u5, ua, ub)
- **Rating Scale:** 1-5 integer scale
- **Genres:** 19 binary genre indicators per movie

---

## 🔧 Usage Examples

### Run ALS on all splits:
```bash
python codes/ALS.py
# Output: Convergence curves in output/ALS/
```

### Run SGD on all splits:
```bash
python codes/SGD.py
# Output: Convergence curves in output/SGD/
```

### Generate all metrics:
```bash
python metrics/Metrics.py
# Output: Comparisons in output/Metrics/
```

### Explore data:
```bash
jupyter lab notebooks/Analysis.ipynb
```

---

## 📈 Results Summary

**Strengths of ALS:**
- ✅ 5.1× better RMSE (0.009 vs 0.047)
- ✅ 1.9× faster (5.708s vs 10.896s)
- ✅ High personalization (diverse recommendations)
- ✅ Strong long-tail coverage

**Strengths of SGD:**
- ✅ Global stability & robustness
- ✅ Fewer hyperparameters sensitive
- ✅ Better for cold-start problems
- ✅ More popular/canonical recommendations

**Complementary:** Only 10% overlap in top-10 lists → both methods explore different recommendation spaces.

---

## 📄 Report & References

For detailed mathematical exposition, convergence analysis, and algorithmic pseudocode, see **`report.pdf`** (20+ pages with:
- Matrix factorization theory
- ALS & SGD formulations
- Comprehensive experimental results
- Qualitative recommendation differences
- Future directions

---

## 💡 Quick Notes

- Implementations use **only NumPy, SciPy, Pandas, Matplotlib** (no scikit-learn)
- Both algorithms are implemented from scratch
- Reproducible across 7 dataset splits with 5 independent runs each
- All metrics computed on held-out test sets

---

## 👤 Author

Bhavesh Gaikwad
GitHub: @BhaveshG29
LinkedIn: https://www.linkedin.com/in/bhavesh-gaikwad-663a34257/
For questions or improvements, feel free to reach out!
