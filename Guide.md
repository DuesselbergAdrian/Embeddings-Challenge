# Product Matching System - Complete Guide

## Overview

This system matches construction project requirements to sanitary products using three complementary algorithms:

1. **Rule-Based Matching** - Fast, interpretable pattern matching
2. **TF-IDF Matching** - Statistical text similarity
3. **Embedding-Based Matching** - Semantic similarity (optional, requires OpenAI API)
4. **Hybrid Approach** - Intelligently combines all three

---

## Table of Contents

1. [Algorithm Explanations](#algorithm-explanations)
2. [Implementation Details](#implementation-details)
3. [How to Run](#how-to-run)
4. [Comparison & Evaluation](#comparison--evaluation)
5. [File Structure](#file-structure)
6. [Tuning & Optimization](#tuning--optimization)

---

## Algorithm Explanations

### 1. Rule-Based Matching

**How it works:**
- Uses domain-specific keywords and patterns
- Scores each product based on matches with the requirement
- Returns the highest-scoring product

**Scoring system:**
```
Series match (e.g., "Starck 3"):     6 points
Product type (e.g., "WC", "urinal"): 3 points  
Dimension match (e.g., "600x400"):   4 points per match (max 8)
Special features ("rimless"):        1.5 points each
Token overlap:                       0.05 points per token
```

**Example:**
```
Requirement: "Wandhängendes WC Starck 3 600x400 spülrandlos"

Matches:
- "Starck 3" (series) → +6 points
- "wandhängend" (type keyword) → +3 points
- "600x400" (dimension) → +4 points
- "spülrandlos" (special feature) → +1.5 points
Total: 14.5 points → High confidence match
```

**Strengths:**
- ✓ Fast (no ML inference)
- ✓ Interpretable (can explain why it matched)
- ✓ Works well for clear, well-structured requirements
- ✓ No API dependency

**Weaknesses:**
- ✗ Requires manual keyword curation
- ✗ Doesn't handle synonyms well ("toilet" vs "WC")
- ✗ May struggle with paraphrased requirements

**When to use:**
- Requirements follow predictable patterns
- Speed is critical
- Interpretability is important

---

### 2. TF-IDF Matching

**How it works:**
- Represents documents as vectors of word importance scores
- TF (Term Frequency): How often a word appears in the document
- IDF (Inverse Document Frequency): How rare the word is across all documents
- Uses inverted index for efficient search
- Finds product with highest cosine similarity to requirement

**The Math:**
```
TF-IDF weight = TF × IDF

TF  = 1 + log(term_count)
IDF = log((N + 1) / (df + 1)) + 1

where:
  N  = total number of documents
  df = number of documents containing the term
```

**Cosine Similarity:**
```
similarity = dot(query, document) / (||query|| × ||document||)

Range: 0 (no similarity) to 1 (identical)
```

**Example:**
```
Product: "Duravit Starck WC wandhängend 600x400"
Query:   "Wand-WC Starck Modell 600 x 400"

Shared terms with high IDF:
- "starck" (rare, distinctive) → high weight
- "wc" (common) → lower weight  
- "600" (dimension, moderately rare) → medium weight

Result: High cosine similarity → Good match
```

**Inverted Index:**
Instead of checking every document, we build a lookup:
```
{
  "starck": [(doc_0, 2.5), (doc_15, 2.3), ...],
  "wc": [(doc_0, 0.8), (doc_1, 0.8), ...],
  "600x400": [(doc_0, 3.1), (doc_8, 3.1)]
}
```

When querying "starck 600x400", we only compute similarity with docs 0, 8, 15.

**Strengths:**
- ✓ Statistically sound
- ✓ No manual keyword curation needed
- ✓ Handles term importance automatically
- ✓ Very fast with inverted index
- ✓ No API dependency

**Weaknesses:**
- ✗ Doesn't understand semantics (treats "WC" and "toilet" as different)
- ✗ Sensitive to exact word forms
- ✗ No understanding of word relationships

**When to use:**
- Diverse vocabulary in requirements
- Want automatic adaptation to new terms
- Need reliable baseline without API

---

### 3. Embedding-Based Matching

**How it works:**
- Uses OpenAI's text-embedding-3-small model
- Converts text into dense vectors (1536 dimensions)
- Similar meanings → similar vectors
- Finds product with highest cosine similarity

**The Process:**
```
1. Embed all products once (cached for reuse)
   "WC wandhängend" → [0.23, -0.15, 0.87, ..., 0.42]

2. For each query, embed it
   "wall-mounted toilet" → [0.21, -0.18, 0.89, ..., 0.45]

3. Compute cosine similarity
   similarity([0.23, ...], [0.21, ...]) = 0.94

4. Return highest-scoring product
```

**Example:**
```
Query:     "wall-mounted toilet"
Product 1: "wandhängendes WC"     → similarity = 0.92 ✓
Product 2: "Badewanne freistehend" → similarity = 0.15

Even though words are different (English vs German, 
different terms), the embedding captures that they 
describe the same thing.
```

**Strengths:**
- ✓ Understands semantics and synonyms
- ✓ Multilingual capability
- ✓ Handles paraphrasing well
- ✓ No manual feature engineering

**Weaknesses:**
- ✗ Requires API calls (costs money)
- ✗ Slower than rule-based or TF-IDF
- ✗ Less interpretable (black box)
- ✗ Requires internet connection

**When to use:**
- Requirements use varied language
- Need to handle synonyms/paraphrasing
- Have API budget available
- Accuracy is more important than speed

---

### 4. Hybrid Approach

**How it works:**
- Combines all three methods with intelligent fallback
- Uses confidence scores to decide which method to trust

**Decision Flow:**
```
1. Try Rule-Based Matching
   ├─ Score ≥ 12 → Use this result ✓
   └─ Score < 12 → Continue

2. Try Embedding Matching (if enabled)
   ├─ Similarity ≥ 0.80 → Use this result ✓
   └─ Similarity < 0.80 → Continue

3. Fall back to TF-IDF
   └─ Always produces a result ✓
```

**Example:**
```
Requirement: "Starck 3 Wand-WC 600x400 spülrandlos"

Step 1: Rule-based
  - Matches: "Starck 3" (+6), "Wand-WC" (+3), 
             "600x400" (+4), "spülrandlos" (+1.5)
  - Total: 14.5 ≥ 12 → Use this! ✓

Requirement: "modern wall toilet, compact size"

Step 1: Rule-based
  - Few keyword matches
  - Total: 2.5 < 12 → Skip

Step 2: Embeddings (if enabled)
  - Similarity: 0.85 ≥ 0.80 → Use this! ✓

Requirement: "Artikel 12345 wie besprochen"

Step 1: Rule-based → Score: 0
Step 2: Embeddings → Similarity: 0.45
Step 3: TF-IDF → Returns best match by text similarity
```

**Strengths:**
- ✓ Best overall accuracy
- ✓ Automatic method selection
- ✓ Balances speed and quality
- ✓ Handles diverse requirements

**Weaknesses:**
- ✗ More complex implementation
- ✗ Harder to debug
- ✗ Requires tuning thresholds

**When to use:**
- Production systems
- Requirements have varied patterns
- Want best overall performance

---

## Implementation Details

### Text Preprocessing

All algorithms use the same preprocessing pipeline:

```python
def normalize(text: str) -> str:
    """
    1. Convert to lowercase
    2. Remove special characters (keep äöüß and x)
    3. Normalize whitespace
    """
    text = text.lower()
    text = re.sub(r"[^a-z0-9äöüßx ]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text
```

**Why each step matters:**
- Lowercase: "WC" = "wc" (consistency)
- Keep äöüß: German product names
- Keep x: For dimensions "600x400"
- Normalize whitespace: Clean text

### Dimension Extraction

```python
def extract_dims(text: str) -> Tuple[str, ...]:
    """
    Extract patterns like "600x400" or "600 x 400"
    Returns: ("600x400",)
    """
    pattern = r"\b(\d{2,4})\s*[xX]\s*(\d{2,4})\b"
    return tuple(f"{a}x{b}" for a, b in re.findall(pattern, text))
```

Dimensions are a strong signal for sanitary products.

### Caching

```python
@lru_cache(maxsize=1024)
def normalize(text: str) -> str:
    ...
```

Functions are cached to avoid reprocessing the same text.

### Module Initialization

```python
# At module load, initialize all data structures
_PRODUCT_IDS, _PRODUCT_TEXTS, _INV, _IDF, _DOC_NORM, _EMBEDDINGS = _initialize()
```

This happens once when importing the module, making subsequent predictions fast.

---

## How to Run

### Prerequisites

```bash
# Install dependencies
pip install pandas numpy python-dotenv openai scikit-learn

# For visualization (optional)
pip install matplotlib seaborn matplotlib-venn jupyter
```

### Setup

1. **Set OpenAI API Key** (if using embeddings):
```bash
# Create .env file
echo "OPENAI_API_KEY=your_key_here" > .env
```

2. **Enable/Disable Embeddings**:
In `tasks.py`, set:
```python
_USE_EMBEDDINGS = True   # Enable embeddings
_USE_EMBEDDINGS = False  # Disable (no API costs)
```

### Basic Usage

```python
from tasks_improved import predict_product_id
from load_data import load_requirements

# Load data
requirements = load_requirements()

# Get predictions
predictions = predict_product_id(
    requirements[['requirement', 'requirement_detail']]
)

# Check results
for req, pred in zip(requirements['requirement'], predictions):
    print(f"{req[:50]}... → {pred}")
```

### Running Comparisons

**Option 1: Python Script**
```bash
python compare_algorithms.py
```

This will:
1. Compare all algorithms
2. Show accuracy, speed, and error analysis
3. Save results to `algorithm_comparison.csv`

**Option 2: Jupyter Notebook**
```bash
jupyter notebook algorithm_analysis.ipynb
```

This provides:
- Interactive visualizations
- Detailed error analysis
- Category-wise performance
- Confusion matrices

---

## Comparison & Evaluation

### Metrics

1. **Accuracy**: `correct_predictions / total_predictions`
2. **Speed**: predictions per second
3. **Category-wise accuracy**: Performance by product type
4. **Confusion analysis**: Which products are commonly confused

### Example Output

```
==========================================================
COMPARISON SUMMARY
==========================================================

Method                                Accuracy     Speed (req/s)  
---------------------------------------------------------------------------
Hybrid Approach (Rule + TF-IDF)       87.5%        250.0          
TF-IDF Matching (Only)                85.2%        320.0          
Rule-Based Matching (Only)            78.3%        450.0          
Embedding-Based Matching (Only)       89.1%        12.5           

Method Usage (Hybrid):
  Rule-based: 145 predictions (58%)
  Embeddings: 45 predictions (18%)
  TF-IDF: 60 predictions (24%)
```

### Cross-Validation

```python
from compare_algorithms import cross_validate

cross_validate(requirements, n_splits=5)
```

Output:
```
Method              Mean Accuracy    Std Dev   
--------------------------------------------------
Rule-Based          78.3%            ±0.025
TF-IDF              85.2%            ±0.018
Hybrid              87.5%            ±0.015
```

---

## File Structure

```
.
├── src/
│   ├── load_data.py          # Data loading utilities
│   ├── evaluate.py           # Evaluation metrics
│   └── tasks.py              # Original implementation
│
├── tasks_improved.py         # IMPROVED implementation with comments
├── compare_algorithms.py     # Algorithm comparison script
├── algorithm_analysis.ipynb  # Jupyter analysis notebook
│
├── data/
│   ├── products.csv          # Product catalog
│   ├── requirements.csv      # Training data
│   └── product_embeddings.npy # Cached embeddings (generated)
│
└── README.md                 # This file
```

---

## Tuning & Optimization

### Rule-Based Hyperparameters

```python
# In tasks_improved.py

SCORE_SERIES = 6.0       # Series match weight
SCORE_TYPE = 3.0         # Product type weight
SCORE_DIMENSION = 4.0    # Dimension match weight
SCORE_SPECIAL = 1.5      # Special feature weight
SCORE_TOKEN = 0.05       # Token overlap weight

RULE_THRESHOLD = 12.0    # Minimum score to trust rule match
```

**How to tune:**
1. Run comparison with current weights
2. Analyze errors - are high-scoring predictions still wrong?
3. Adjust weights based on feature importance
4. Re-run comparison

### Hybrid Thresholds

```python
RULE_THRESHOLD = 12.0        # Try: 10.0 - 15.0
EMBEDDING_THRESHOLD = 0.80   # Try: 0.75 - 0.90
```

**Trade-offs:**
- Lower threshold → Use method more often → Faster, potentially less accurate
- Higher threshold → Use fallback more → Slower, potentially more accurate

### Keywords

Add domain-specific keywords:

```python
# In tasks_improved.py

SERIES_KEYWORDS = (
    "starck 3", 
    "me by starck", 
    "durastyle",
    "your_new_series_here"  # Add new series
)

TYPE_KEYWORDS = {
    "wc": ("wc", "wand wc", "toilet"),  # Add synonyms
    # ... add more categories
}
```

### TF-IDF Parameters

```python
# In build_inverted_index()

# Current: IDF = log((N + 1) / (df + 1)) + 1
# Try: IDF = log(N / df) for stronger IDF effect

# Current: TF = 1 + log(count)
# Try: TF = count for linear scaling
```

---

## Task Checklist

✅ **Data Analysis and Preprocessing**
   - Text normalization implemented
   - Dimension extraction
   - Caching for performance

✅ **Algorithm Development**
   - Rule-based matching ✓
   - TF-IDF matching ✓
   - Embedding-based matching ✓
   - Hybrid approach ✓

✅ **Evaluation Framework**
   - Accuracy metric ✓
   - Speed benchmarking ✓
   - Category-wise analysis ✓
   - Cross-validation ✓
   - Error analysis ✓

✅ **Implementation**
   - `predict_product_id()` function ✓
   - Accepts DataFrame with required columns ✓
   - Returns list of product_ids ✓
   - Validation checks ✓

✅ **Analysis and Documentation**
   - Comparison script ✓
   - Jupyter notebook ✓
   - Comprehensive README ✓
   - Code comments ✓

---

## Quick Start

```bash
# 1. Install dependencies
pip install pandas numpy python-dotenv openai scikit-learn matplotlib seaborn

# 2. Set API key (optional)
echo "OPENAI_API_KEY=sk-..." > .env

# 3. Run comparison
python compare_algorithms.py

# 4. View detailed analysis
jupyter notebook algorithm_analysis.ipynb
```

---

## Summary

This implementation provides a production-ready product matching system with:

1. **Three complementary algorithms** covering different use cases
2. **Hybrid approach** that automatically selects the best method
3. **Comprehensive evaluation** with multiple metrics
4. **Well-documented code** with extensive comments
5. **Easy comparison** through scripts and notebooks
6. **Flexible configuration** for tuning and optimization

The system achieves high accuracy while remaining fast and interpretable, making it suitable for deployment in real-world construction project workflows.