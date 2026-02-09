"""
Product Matching System - Improved Implementation

This module implements a hybrid product matching system that combines three approaches:
1. Rule-based matching: Fast, interpretable pattern matching using keywords and features
2. TF-IDF matching: Statistical text similarity using term frequency-inverse document frequency
3. Embedding-based matching: Semantic similarity using OpenAI embeddings (optional)

The system automatically selects the best approach for each query based on confidence scores.
"""

from __future__ import annotations

import os
import re
from typing import Iterable, List, Tuple, Dict, Set
from functools import lru_cache

import numpy as np
import pandas as pd
from dotenv import load_dotenv
import math
from collections import defaultdict

from src.load_data import load_products

# ============================================================================
# CONFIGURATION
# ============================================================================

load_dotenv()

# Toggle embeddings on/off (disable to avoid API costs during development)
_USE_EMBEDDINGS = True

# Path to cache embeddings to avoid re-computing
_EMB_CACHE_PATH = os.path.join(
    os.path.dirname(__file__), "..", "data", "product_embeddings.npy"
)

# ============================================================================
# REGEX PATTERNS (compiled once for performance)
# ============================================================================

# Remove special characters, keep German umlauts and 'x' for dimensions
_CLEAN_RE = re.compile(r"[^a-z0-9äöüßx ]")

# Normalize whitespace
_WS_RE = re.compile(r"\s+")

# Extract dimensions like "600x400" or "600 x 400"
_DIM_RE = re.compile(r"\b(\d{2,4})\s*[xX]\s*(\d{2,4})\b")

# ============================================================================
# DOMAIN-SPECIFIC KEYWORDS
# ============================================================================

# Product series names (strong matching signal)
SERIES_KEYWORDS = (
    "starck 3", "starck3", "me by starck",
    "vero air", "vero",           # Lines 24-25 in your data
    "d-neo", "dneo",              # Lines 22-23
    "p3 comforts", "p3",          # Line 13
    "happy d", "happy d.2",       # Common in WC-Sitze
    "duravit no.1", "no.1",       # Lines 15-16
    "d-code", "dcode",            # Line 32
    "scola",                      # Line 41
)


# Product type keywords grouped by category
TYPE_KEYWORDS = {
    "wc": ("wc", "wand wc", "wand-wc", "tiefspül", "tiefspüler", "wandhängend", "wandwc", "wandhängend", "klosett", "toilette"),
    "wc_sitz": ("wc-sitz", "wc sitz", "sitz", "deckel"),
    "urinal": ("urinal", "absaugend", "absauger"),
    "waschtisch": ("waschtisch", "einbauwaschtisch", "handwaschbecken"),
    "badewanne": ("badewanne", "brausewanne", "wanne"),
}

# Special features/properties
SPECIAL_KEYWORDS = (
    "absenkautomatik",            # Very common! (soft-close)
    "abnehmbar",                  # Removable
    "höhenverstellbar",           # Height adjustable
    "chrom", "chrome",
    "edelstahl",                  # Stainless steel
    "hochglanz",                  # High gloss
    "seidenmatt",                 # Silk matte
    "compact", "kompakt",
    "rimless", "spülrandlos",
    "überlauf", "hahnloch",
)

# ============================================================================
# SCORING WEIGHTS (tunable hyperparameters)
# ============================================================================

# Weight for matching product series (strongest signal)
SCORE_SERIES = 6.0

# Weight for matching product type
SCORE_TYPE = 3.0

# Weight for matching dimensions (per match, up to 2x)
SCORE_DIMENSION = 4.0

# Weight for matching special features
SCORE_SPECIAL = 1.5

# Weight for general token overlap (minor signal)
SCORE_TOKEN = 0.05

# Minimum score to trust rule-based match
RULE_THRESHOLD = 6.0

# Minimum cosine similarity to trust embedding match
EMBEDDING_THRESHOLD = 0.75


# ============================================================================
# TEXT PROCESSING UTILITIES
# ============================================================================

@lru_cache(maxsize=1024)
def normalize(text: str) -> str:
    """
    Normalize text for consistent matching.
    
    Steps:
    1. Convert to lowercase
    2. Remove special characters (keep German umlauts and 'x')
    3. Normalize whitespace
    
    Caching improves performance for repeated queries.
    
    Args:
        text: Raw text string
        
    Returns:
        Normalized text string
    """
    if not text:
        return ""
    
    s = str(text).lower()
    s = _CLEAN_RE.sub(" ", s)  # Remove unwanted characters
    s = _WS_RE.sub(" ", s)      # Normalize whitespace
    
    return s.strip()


@lru_cache(maxsize=512)
def word_tokens(text: str) -> Tuple[str, ...]:
    """
    Extract word tokens from text.
    
    Filters out single-character tokens (usually not meaningful).
    Returns tuple instead of list for caching compatibility.
    
    Args:
        text: Input text
        
    Returns:
        Tuple of word tokens
    """
    normalized = normalize(text)
    return tuple(w for w in normalized.split() if len(w) > 1)


@lru_cache(maxsize=512)
def extract_dims(text: str) -> Tuple[str, ...]:
    """
    Extract dimension patterns from text (e.g., "600x400").
    
    Dimensions are a strong matching signal for sanitary products.
    
    Args:
        text: Input text
        
    Returns:
        Tuple of dimension strings in format "WIDTHxHEIGHT"
    """
    normalized = normalize(text)
    return tuple(f"{a}x{b}" for a, b in _DIM_RE.findall(normalized))


# ============================================================================
# TF-IDF IMPLEMENTATION
# ============================================================================

def build_inverted_index(
    texts: List[str]
) -> Tuple[Dict[str, List[Tuple[int, float]]], Dict[str, float], List[float]]:
    """
    Build an inverted index with TF-IDF weights for efficient search.
    
    TF-IDF (Term Frequency-Inverse Document Frequency) measures how important
    a word is to a document in a collection:
    - TF: How often the word appears in this document
    - IDF: How rare the word is across all documents
    
    The inverted index maps: word -> [(doc_id, weight), ...]
    This allows O(query_words) lookup instead of O(all_docs).
    
    Args:
        texts: List of document texts (product descriptions)
        
    Returns:
        inv: Inverted index {word: [(doc_id, tfidf_weight), ...]}
        idf: IDF scores {word: idf_score}
        doc_norm: L2 norms for each document (for cosine similarity)
    """
    N = len(texts)
    
    # Step 1: Count document frequencies (how many docs contain each word)
    df = defaultdict(int)  # document frequency
    docs_counts = []        # term counts per document
    
    for text in texts:
        tokens = word_tokens(text)
        counts = defaultdict(int)
        
        for word in tokens:
            counts[word] += 1
        
        docs_counts.append(counts)
        
        # Count documents containing this word (not term frequency)
        for word in counts:
            df[word] += 1
    
    # Step 2: Compute IDF scores
    # IDF = log((N + 1) / (df + 1)) + 1
    # Higher IDF = rarer word = more distinctive
    idf = {
        word: math.log((N + 1) / (count + 1)) + 1.0 
        for word, count in df.items()
    }
    
    # Step 3: Build inverted index with TF-IDF weights
    inv = defaultdict(list)
    doc_norm = []  # Store document norms for cosine similarity
    
    for doc_id, counts in enumerate(docs_counts):
        norm_sq = 0.0  # Sum of squared weights
        
        for word, term_count in counts.items():
            # TF = 1 + log(term_count) for sublinear scaling
            tf = 1.0 + math.log(term_count)
            
            # TF-IDF weight
            weight = tf * idf[word]
            
            # Add to inverted index
            inv[word].append((doc_id, weight))
            
            # Accumulate for L2 norm
            norm_sq += weight * weight
        
        # Store document norm (for cosine similarity normalization)
        doc_norm.append(math.sqrt(norm_sq) if norm_sq > 0 else 1.0)
    
    return dict(inv), idf, doc_norm


def tfidf_match(
    query: str,
    inv: Dict[str, List[Tuple[int, float]]],
    idf: Dict[str, float],
    doc_norm: List[float],
    product_ids: List[str],
    top_k: int = 50
) -> str:
    """
    Find best matching product using TF-IDF similarity.
    
    Computes cosine similarity between query and all products efficiently
    using the inverted index (only processes products containing query words).
    
    Algorithm:
    1. Compute TF-IDF vector for query
    2. Use inverted index to find candidate documents
    3. Compute cosine similarity: dot(query, doc) / (||query|| * ||doc||)
    4. Return product with highest similarity
    
    Args:
        query: Requirement text
        inv: Inverted index from build_inverted_index()
        idf: IDF scores from build_inverted_index()
        doc_norm: Document norms from build_inverted_index()
        product_ids: List of product IDs (parallel to documents)
        top_k: Number of top results to consider (unused, for future use)
        
    Returns:
        Best matching product_id
    """
    # Count query term frequencies
    q_counts = defaultdict(int)
    for word in word_tokens(query):
        q_counts[word] += 1
    
    # Build query TF-IDF vector
    q_weights = {}
    q_norm_sq = 0.0
    
    for word, count in q_counts.items():
        if word not in idf:
            continue  # Skip words not in vocabulary
        
        tf = 1.0 + math.log(count)
        qw = tf * idf[word]
        
        q_weights[word] = qw
        q_norm_sq += qw * qw
    
    # Handle empty query
    if q_norm_sq == 0:
        return product_ids[0]
    
    q_norm = math.sqrt(q_norm_sq)
    
    # Compute dot products using inverted index
    # Only processes documents that share at least one word with query
    scores = defaultdict(float)
    
    for word, qw in q_weights.items():
        # Get all documents containing this word
        for doc_id, pw in inv.get(word, []):
            scores[doc_id] += qw * pw  # Accumulate dot product
    
    # Handle no matches
    if not scores:
        return product_ids[0]
    
    # Find document with highest cosine similarity
    # cosine_sim = dot_product / (query_norm * doc_norm)
    best_doc = max(
        scores.items(),
        key=lambda x: x[1] / (q_norm * doc_norm[x[0]] + 1e-9)
    )[0]
    
    return product_ids[best_doc]


# ============================================================================
# RULE-BASED MATCHING
# ============================================================================

def rule_match(
    query: str,
    product_ids: List[str],
    product_texts: List[str]
) -> Tuple[str, float]:
    """
    Match products using hand-crafted rules and domain knowledge.
    
    This approach is:
    - Fast: No ML inference, just string matching
    - Interpretable: Clear why a match was made
    - Effective: Leverages domain expertise
    
    Scoring factors (in order of importance):
    1. Product series (Starck 3, DuraStyle, etc.) - 6 pts
    2. Dimensions (600x400, etc.) - 4 pts per match (max 8)
    3. Product type (WC, urinal, etc.) - 3 pts
    4. Special features (rimless, overflow, etc.) - 1.5 pts each
    5. General token overlap - 0.05 pts per token
    
    Args:
        query: Requirement text
        product_ids: List of product IDs
        product_texts: List of product descriptions (parallel to IDs)
        
    Returns:
        (best_product_id, confidence_score)
    """
    q_normalized = normalize(query)
    q_dims = set(extract_dims(query))
    
    best_pid = product_ids[0]
    best_score = -1.0
    
    for pid, ptext in zip(product_ids, product_texts):
        score = 0.0
        
        # 1. Series match (strongest signal)
        # E.g., "Starck 3" is highly distinctive
        for series in SERIES_KEYWORDS:
            if series in q_normalized and series in ptext:
                score += SCORE_SERIES
        
        # 2. Product type match
        # Only count once even if multiple keywords match
        for type_name, keywords in TYPE_KEYWORDS.items():
            query_has_type = any(k in q_normalized for k in keywords)
            product_has_type = any(k in ptext for k in keywords)
            
            if query_has_type and product_has_type:
                score += SCORE_TYPE
                break  # Only count once
        
        # 3. Dimension match
        # Exact dimension matches are very strong signals
        if q_dims:
            p_dims = set(extract_dims(ptext))
            matches = len(q_dims & p_dims)
            
            if matches:
                # Cap at 2 dimension matches to avoid over-weighting
                score += SCORE_DIMENSION * min(2, matches)
        
        # 4. Special keywords
        # Features like "rimless", "overflow", etc.
        for keyword in SPECIAL_KEYWORDS:
            if keyword in q_normalized and keyword in ptext:
                score += SCORE_SPECIAL
        
        # 5. General token overlap (minor contribution)
        # Provides baseline similarity even without specific matches
        q_tokens = set(q_normalized.split())
        p_tokens = set(ptext.split())
        overlap = len(q_tokens & p_tokens)
        score += SCORE_TOKEN * overlap
        
        # Update best match
        if score > best_score:
            best_score = score
            best_pid = pid
    
    return best_pid, best_score


# ============================================================================
# EMBEDDING-BASED MATCHING (Optional)
# ============================================================================

if _USE_EMBEDDINGS:
    from openai import OpenAI
    _client = OpenAI()

    def _embed_batch(texts: List[str], batch_size: int = 128) -> np.ndarray:
        """
        Generate embeddings for texts using OpenAI API.
        
        Embeddings capture semantic meaning, so similar texts have similar
        vectors even if they use different words.
        
        Args:
            texts: List of texts to embed
            batch_size: Process this many texts per API call
            
        Returns:
            numpy array of shape (len(texts), embedding_dim)
        """
        # Ensure all texts are non-empty (API requirement)
        clean = [str(t).strip() or " " for t in texts]
        embeddings = []
        
        # Process in batches to avoid API limits
        for i in range(0, len(clean), batch_size):
            chunk = clean[i:i + batch_size]
            
            response = _client.embeddings.create(
                model="text-embedding-3-small",  # Fast, cheap, good quality
                input=chunk
            )
            
            embeddings.extend([d.embedding for d in response.data])
        
        return np.array(embeddings, dtype=np.float32)

    def _cosine_similarity(P: np.ndarray, q: np.ndarray) -> np.ndarray:
        """
        Compute cosine similarity between query and all products.
        
        Cosine similarity measures angle between vectors:
        - 1.0 = identical direction (perfect match)
        - 0.0 = orthogonal (no similarity)
        - -1.0 = opposite direction (rare in practice)
        
        Args:
            P: Product embeddings matrix (N x D)
            q: Query embedding vector (D,)
            
        Returns:
            Similarity scores (N,)
        """
        # Normalize to avoid numerical issues
        norms = np.linalg.norm(P, axis=1) * np.linalg.norm(q) + 1e-9
        return (P @ q) / norms

    def embedding_match(
        query: str,
        product_ids: List[str],
        product_embeddings: np.ndarray
    ) -> Tuple[str, float]:
        """
        Match products using semantic embeddings.
        
        Embeddings can match:
        - Synonyms ("toilet" vs "WC")
        - Paraphrases ("wall-mounted" vs "wall hung")
        - Conceptual similarity ("modern" vs "contemporary")
        
        Args:
            query: Requirement text
            product_ids: List of product IDs
            product_embeddings: Pre-computed product embeddings
            
        Returns:
            (best_product_id, similarity_score)
        """
        # Embed the query
        q_emb = _embed_batch([normalize(query)])[0]
        
        # Compute similarities
        sims = _cosine_similarity(product_embeddings, q_emb)
        
        # Find best match
        idx = int(np.argmax(sims))
        
        return product_ids[idx], float(sims[idx])

    def load_or_build_embeddings(product_texts: List[str]) -> np.ndarray:
        """
        Load cached embeddings or generate new ones.
        
        Caching saves time and API costs when re-running the system.
        
        Args:
            product_texts: Product descriptions to embed
            
        Returns:
            Embeddings matrix (N x embedding_dim)
        """
        # Try to load from cache
        if os.path.exists(_EMB_CACHE_PATH):
            print(f"Loading cached embeddings from {_EMB_CACHE_PATH}")
            return np.load(_EMB_CACHE_PATH)
        
        # Generate new embeddings
        print(f"Generating embeddings for {len(product_texts)} products...")
        embeddings = _embed_batch(product_texts)
        
        # Save to cache
        os.makedirs(os.path.dirname(_EMB_CACHE_PATH), exist_ok=True)
        np.save(_EMB_CACHE_PATH, embeddings)
        print(f"Embeddings cached to {_EMB_CACHE_PATH}")
        
        return embeddings


# ============================================================================
# INITIALIZATION
# ============================================================================

def _initialize():
    """
    Initialize all global data structures at module load time.
    
    This happens once when the module is imported, making subsequent
    predictions fast.
    
    Returns:
        Tuple of initialized data structures
    """
    # Load product catalog
    products = load_products().fillna("")
    
    # Combine name and description for matching
    # Name often contains key properties, description adds detail
    product_texts = (
        products["name"].astype(str) + " " + 
        products["description"].astype(str)
    ).apply(normalize).tolist()
    
    product_ids = products["product_id"].astype(str).tolist()
    
    # Build TF-IDF index
    print("Building TF-IDF index...")
    inv, idf, doc_norm = build_inverted_index(product_texts)
    print(f"Indexed {len(product_ids)} products with {len(idf)} unique terms")
    
    # Load embeddings if enabled
    embeddings = None
    if _USE_EMBEDDINGS:
        embeddings = load_or_build_embeddings(product_texts)
    
    return product_ids, product_texts, inv, idf, doc_norm, embeddings


# Initialize once at module load
_PRODUCT_IDS, _PRODUCT_TEXTS, _INV, _IDF, _DOC_NORM, _EMBEDDINGS = _initialize()


# ============================================================================
# MAIN PREDICTION FUNCTION
# ============================================================================

def predict_product_id(df: pd.DataFrame) -> Iterable[str]:
    """
    Predict product IDs for requirements using hybrid approach.
    
    Strategy (cascade with early exit):
    1. Try rule-based matching first (fast, interpretable)
       - If confidence >= threshold, use it
    2. Try embedding-based matching (if enabled)
       - If similarity >= threshold, use it
    3. Fall back to TF-IDF matching
       - Always produces a result
    
    This combines the strengths of each approach:
    - Rules: Fast, interpretable, works for clear patterns
    - Embeddings: Handles semantic similarity, synonyms
    - TF-IDF: Reliable fallback, no API dependency
    
    Args:
        df: DataFrame with columns 'requirement' and 'requirement_detail'
        
    Returns:
        List of predicted product_ids (one per row)
    """
    df = df.fillna("")
    predictions = []
    
    # Track which method was used (for debugging/analysis)
    method_counts = {"rule": 0, "embedding": 0, "tfidf": 0}
    
    for idx, row in df.iterrows():
        # Combine both requirement fields
        query = f"{row.get('requirement', '')} {row.get('requirement_detail', '')}".strip()
        
        # Strategy 1: Rule-based matching
        pid_rule, score_rule = rule_match(query, _PRODUCT_IDS, _PRODUCT_TEXTS)
        
        if score_rule >= RULE_THRESHOLD:
            predictions.append(pid_rule)
            method_counts["rule"] += 1
            continue
        
        # Strategy 2: Embedding-based matching (if available)
        if _USE_EMBEDDINGS and _EMBEDDINGS is not None:
            try:
                pid_emb, score_emb = embedding_match(
                    query, _PRODUCT_IDS, _EMBEDDINGS
                )
                
                if score_emb >= EMBEDDING_THRESHOLD:
                    predictions.append(pid_emb)
                    method_counts["embedding"] += 1
                    continue
                    
            except Exception as e:
                # If embeddings fail, fall through to TF-IDF
                print(f"Warning: Embedding failed for row {idx}: {e}")
        
        # Strategy 3: TF-IDF fallback
        predictions.append(
            tfidf_match(query, _INV, _IDF, _DOC_NORM, _PRODUCT_IDS)
        )
        method_counts["tfidf"] += 1
    
    # Print method distribution
    print(f"\nMethod usage: {method_counts}")
    
    # Validate output
    if len(predictions) != len(df):
        raise ValueError(
            f"predict_product_id returned {len(predictions)} predictions "
            f"for {len(df)} rows"
        )
    
    return predictions


# ============================================================================
# STANDALONE PREDICTION FUNCTIONS (for comparison)
# ============================================================================

def predict_product_id_rules_only(df: pd.DataFrame) -> Iterable[str]:
    """
    Predict using ONLY rule-based matching (no fallback).
    
    This is useful for:
    - Understanding rule coverage
    - Comparing against hybrid approach
    - Scenarios where interpretability is critical
    """
    df = df.fillna("")
    predictions = []
    
    for _, row in df.iterrows():
        query = f"{row.get('requirement', '')} {row.get('requirement_detail', '')}".strip()
        pid, score = rule_match(query, _PRODUCT_IDS, _PRODUCT_TEXTS)
        predictions.append(pid)
    
    return predictions


def predict_product_id_tfidf_only(df: pd.DataFrame) -> Iterable[str]:
    """
    Predict using ONLY TF-IDF matching.
    
    This is useful for:
    - Baseline comparison
    - Understanding TF-IDF performance
    - Scenarios where rules are unavailable
    """
    df = df.fillna("")
    predictions = []
    
    for _, row in df.iterrows():
        query = f"{row.get('requirement', '')} {row.get('requirement_detail', '')}".strip()
        pid = tfidf_match(query, _INV, _IDF, _DOC_NORM, _PRODUCT_IDS)
        predictions.append(pid)
    
    return predictions


def predict_product_id_embeddings_only(df: pd.DataFrame) -> Iterable[str]:
    """
    Predict using ONLY embedding-based matching.
    
    Requires _USE_EMBEDDINGS = True and valid OpenAI API key.
    
    This is useful for:
    - Understanding embedding performance
    - Comparing against rule-based approach
    - Scenarios with diverse/paraphrased queries
    """
    if not _USE_EMBEDDINGS or _EMBEDDINGS is None:
        raise ValueError("Embeddings not enabled. Set _USE_EMBEDDINGS = True")
    
    df = df.fillna("")
    predictions = []
    
    for _, row in df.iterrows():
        query = f"{row.get('requirement', '')} {row.get('requirement_detail', '')}".strip()
        pid, score = embedding_match(query, _PRODUCT_IDS, _EMBEDDINGS)
        predictions.append(pid)
    
    return predictions