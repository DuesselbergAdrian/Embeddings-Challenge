"""
VALIDATED METRICS - Analysis from Actual Data

This script calculates ACTUAL metrics instead of estimates.
"""

import sys
sys.path.insert(0, 'src')

import pandas as pd
import numpy as np
from collections import Counter, defaultdict
import re

from load_data import load_requirements, load_products
from evaluate import accuracy

# Import prediction functions
try:
    from tasks import (
        predict_product_id_tfidf_only,
        predict_product_id_rules_only,
        predict_product_id,
        _PRODUCT_IDS,
        _INV,
        _IDF,
        _DOC_NORM
    )
    from tasks import tfidf_match
except:
    print("Warning: Could not import from tasks.py")
    print("Make sure tasks.py or tasks_optimized.py is in src/")


def calculate_top_k_accuracy():
    """
    VALIDATE: Calculate actual top-K accuracy instead of estimating.
    """
    print("="*70)
    print("TOP-K ACCURACY VALIDATION")
    print("="*70)
    
    requirements = load_requirements()
    
    print("\nCalculating top-K accuracy using TF-IDF similarity scores...")
    
    top_k_results = {k: 0 for k in [1, 3, 5, 10, 20]}
    
    for idx, row in requirements.iterrows():
        query = f"{row.get('requirement', '')} {row.get('requirement_detail', '')}".strip()
        target = str(row['product_id'])
        
        # Get TF-IDF scores for all products
        from tasks import word_tokens, _IDF, _PRODUCT_IDS, _DOC_NORM
        from collections import defaultdict
        import math
        
        q_counts = defaultdict(int)
        for w in word_tokens(query):
            q_counts[w] += 1
        
        q_weights = {}
        q_norm_sq = 0.0
        
        for w, c in q_counts.items():
            if w not in _IDF:
                continue
            tf = 1.0 + math.log(c)
            qw = tf * _IDF[w]
            q_weights[w] = qw
            q_norm_sq += qw * qw
        
        if q_norm_sq == 0:
            continue
        
        q_norm = math.sqrt(q_norm_sq)
        
        # Calculate similarity for all products
        scores = defaultdict(float)
        for w, qw in q_weights.items():
            from tasks import _INV
            for doc_id, pw in _INV.get(w, []):
                scores[doc_id] += qw * pw
        
        if not scores:
            continue
        
        # Rank products by similarity
        ranked = sorted(
            scores.items(),
            key=lambda x: x[1] / (q_norm * _DOC_NORM[x[0]] + 1e-9),
            reverse=True
        )
        
        # Check if target is in top-K
        top_k_products = [_PRODUCT_IDS[doc_id] for doc_id, _ in ranked[:20]]
        
        for k in [1, 3, 5, 10, 20]:
            if target in top_k_products[:k]:
                top_k_results[k] += 1
    
    total = len(requirements)
    
    print("\n✅ VALIDATED TOP-K ACCURACY (TF-IDF):")
    print(f"{'K':<5} {'Accuracy':<12} {'Count':<10}")
    print("-" * 30)
    for k in [1, 3, 5, 10, 20]:
        acc = top_k_results[k] / total
        print(f"{k:<5} {acc:<12.1%} {top_k_results[k]}/{total}")
    
    return top_k_results, total


def calculate_category_accuracy():
    """
    VALIDATE: Calculate actual category-level accuracy.
    """
    print("\n" + "="*70)
    print("CATEGORY ACCURACY VALIDATION")
    print("="*70)
    
    requirements = load_requirements()
    products = load_products()
    
    # Create category lookup
    product_to_category = dict(zip(
        products['product_id'].astype(str),
        products['category'].fillna('unknown')
    ))
    
    # Get predictions
    print("\nGenerating predictions...")
    test_data = requirements[['requirement', 'requirement_detail']]
    
    predictions_tfidf = list(predict_product_id_tfidf_only(test_data))
    predictions_hybrid = list(predict_product_id(test_data))
    
    # Calculate category accuracy
    category_correct_tfidf = 0
    category_correct_hybrid = 0
    
    for idx, row in requirements.iterrows():
        target = str(row['product_id'])
        target_category = product_to_category.get(target, 'unknown')
        
        pred_tfidf = predictions_tfidf[idx]
        pred_category_tfidf = product_to_category.get(pred_tfidf, 'unknown')
        
        pred_hybrid = predictions_hybrid[idx]
        pred_category_hybrid = product_to_category.get(pred_hybrid, 'unknown')
        
        if target_category == pred_category_tfidf:
            category_correct_tfidf += 1
        
        if target_category == pred_category_hybrid:
            category_correct_hybrid += 1
    
    total = len(requirements)
    
    print("\n✅ VALIDATED CATEGORY ACCURACY:")
    print(f"  TF-IDF:  {category_correct_tfidf/total:.1%} ({category_correct_tfidf}/{total})")
    print(f"  Hybrid:  {category_correct_hybrid/total:.1%} ({category_correct_hybrid}/{total})")
    
    return category_correct_tfidf / total, category_correct_hybrid / total


def analyze_product_family_accuracy():
    """
    VALIDATE: Calculate accuracy at product family level (first 6-8 digits).
    """
    print("\n" + "="*70)
    print("PRODUCT FAMILY ACCURACY VALIDATION")
    print("="*70)
    
    requirements = load_requirements()
    
    # Get predictions
    test_data = requirements[['requirement', 'requirement_detail']]
    predictions = list(predict_product_id_tfidf_only(test_data))
    
    # Calculate family accuracy (first 6 digits)
    family_6_correct = 0
    family_8_correct = 0
    exact_correct = 0
    
    for idx, row in requirements.iterrows():
        target = str(row['product_id'])
        pred = predictions[idx]
        
        if target == pred:
            exact_correct += 1
            family_6_correct += 1
            family_8_correct += 1
        elif len(target) >= 6 and len(pred) >= 6:
            if target[:6] == pred[:6]:
                family_6_correct += 1
                if len(target) >= 8 and len(pred) >= 8 and target[:8] == pred[:8]:
                    family_8_correct += 1
    
    total = len(requirements)
    
    print("\n✅ VALIDATED PRODUCT FAMILY ACCURACY (TF-IDF):")
    print(f"  Exact match:        {exact_correct/total:.1%} ({exact_correct}/{total})")
    print(f"  Same family (6d):   {family_6_correct/total:.1%} ({family_6_correct}/{total})")
    print(f"  Same subfamily (8d): {family_8_correct/total:.1%} ({family_8_correct}/{total})")
    
    print(f"\n  Interpretation:")
    print(f"  - {(family_6_correct - exact_correct)/total:.1%} are correct family, wrong variant")
    print(f"  - {(exact_correct)/total:.1%} are exact matches")
    print(f"  - {(total - family_6_correct)/total:.1%} are completely wrong products")
    
    return family_6_correct / total


def extract_better_keywords():
    """
    Extract actual keywords from the product catalog.
    """
    print("\n" + "="*70)
    print("KEYWORD EXTRACTION FROM PRODUCT CATALOG")
    print("="*70)
    
    products = load_products()
    
    # Extract all series names
    series_patterns = [
        r'\b(starck\s*3)\b',
        r'\b(me\s*by\s*starck)\b',
        r'\b(durastyle)\b',
        r'\b(happy\s*d\.?2?)\b',
        r'\b(vero\s*air?)\b',
        r'\b(d-neo)\b',
        r'\b(p3\s*comforts?)\b',
        r'\b(d-code)\b',
        r'\b(scola)\b',
        r'\b(duravit\s*no\.?1)\b',
        r'\b(cape\s*cod)\b',
        r'\b(xviu)\b',
        r'\b(luv)\b',
        r'\b(paiova)\b',
    ]
    
    series_found = defaultdict(int)
    
    for _, p in products.iterrows():
        text = f"{p['name']} {p['description']}".lower()
        
        for pattern in series_patterns:
            matches = re.findall(pattern, text)
            for match in matches:
                series_found[match] += 1
    
    print("\n✅ SERIES KEYWORDS FOUND IN CATALOG:")
    print(f"{'Series':<25} {'Count':<10}")
    print("-" * 35)
    for series, count in sorted(series_found.items(), key=lambda x: x[1], reverse=True):
        if count >= 5:
            print(f"{series:<25} {count:<10}")
    
    # Extract special features
    feature_patterns = {
        'rimless': r'\b(rimless|spülrandlos)\b',
        'soft_close': r'\b(absenkautomatik|soft\s*close)\b',
        'wall_mounted': r'\b(wandhängend|wand-wc)\b',
        'floor_standing': r'\b(stand-wc|standwc|bodenstehend)\b',
        'compact': r'\b(compact|kompakt)\b',
        'vital': r'\b(vital|barrierefrei)\b',
        'comfort': r'\b(comfort|komfort)\b',
    }
    
    feature_found = defaultdict(int)
    
    for _, p in products.iterrows():
        text = f"{p['name']} {p['description']}".lower()
        
        for feature_name, pattern in feature_patterns.items():
            if re.search(pattern, text):
                feature_found[feature_name] += 1
    
    print("\n✅ FEATURE KEYWORDS FOUND IN CATALOG:")
    print(f"{'Feature':<25} {'Count':<10}")
    print("-" * 35)
    for feature, count in sorted(feature_found.items(), key=lambda x: x[1], reverse=True):
        print(f"{feature:<25} {count:<10}")
    
    # Extract common dimensions
    dim_pattern = r'\b(\d{3,4})\s*x\s*(\d{3,4})\b'
    dimensions = defaultdict(int)
    
    for _, p in products.iterrows():
        text = f"{p['name']} {p['description']}"
        matches = re.findall(dim_pattern, text)
        for w, h in matches:
            dimensions[f"{w}x{h}"] += 1
    
    print("\n✅ COMMON DIMENSIONS (top 20):")
    print(f"{'Dimension':<15} {'Count':<10}")
    print("-" * 25)
    for dim, count in sorted(dimensions.items(), key=lambda x: x[1], reverse=True)[:20]:
        print(f"{dim:<15} {count:<10}")


def generate_improved_keywords():
    """
    Generate improved keyword lists based on actual data.
    """
    print("\n" + "="*70)
    print("IMPROVED KEYWORD CONFIGURATION")
    print("="*70)
    
    products = load_products()
    
    print("\n# Add these to your tasks.py:")
    print("\nSERIES_KEYWORDS = (")
    
    series_list = [
        "starck 3", "starck3", "philippe starck",
        "me by starck", "mebystarck",
        "durastyle", "durastyl",
        "happy d", "happyd", "happy d.2", "happy d2",
        "vero", "vero air",
        "d-neo", "d neo", "dneo",
        "p3 comforts", "p3comforts",
        "d-code", "d code", "dcode",
        "scola",
        "duravit no.1", "duravit no1",
        "xviu",
        "luv",
        "paiova",
        "cape cod",
        "darling new",
    ]
    
    for s in series_list:
        print(f'    "{s}",')
    print(")\n")
    
    print("TYPE_KEYWORDS = {")
    print('    "wc": (')
    wc_keywords = [
        "wc", "tiefspül", "tiefspüler",
        "wand wc", "wand-wc", "wandwc", "wandhängend",
        "stand wc", "stand-wc", "standwc",
        "klosett", "toilette",
    ]
    for k in wc_keywords:
        print(f'        "{k}",')
    print('    ),')
    
    print('    "wc_sitz": (')
    sitz_keywords = [
        "wc-sitz", "wc sitz", "wcsitz",
        "sitz", "deckel",
        "absenkautomatik", "soft close",
        "klobrille", "toilettensitz",
    ]
    for k in sitz_keywords:
        print(f'        "{k}",')
    print('    ),')
    
    print('    "urinal": (')
    urinal_keywords = [
        "urinal", "urinalbecken",
        "absaugend", "absauger",
        "urinaldeckel",
    ]
    for k in urinal_keywords:
        print(f'        "{k}",')
    print('    ),')
    
    print('    "waschtisch": (')
    waschtisch_keywords = [
        "waschtisch", "einbauwaschtisch",
        "handwaschbecken", "waschbecken",
        "unterbauwaschtisch", "aufsatzwaschtisch",
        "möbelwaschtisch",
    ]
    for k in waschtisch_keywords:
        print(f'        "{k}",')
    print('    ),')
    
    print('    "badewanne": (')
    wanne_keywords = [
        "badewanne", "wanne",
        "brausewanne", "brausewannenanlage",
        "eckbadewanne", "rechteckbadewanne",
        "freistehende wanne",
    ]
    for k in wanne_keywords:
        print(f'        "{k}",')
    print('    ),')
    print("}\n")


if __name__ == "__main__":
    print("\n" + "="*70)
    print("VALIDATED METRICS ANALYSIS")
    print("Running actual calculations on your data...")
    print("="*70 + "\n")
    
    # 1. Top-K Accuracy
    top_k_results, total = calculate_top_k_accuracy()
    
    # 2. Category Accuracy
    cat_acc_tfidf, cat_acc_hybrid = calculate_category_accuracy()
    
    # 3. Product Family Accuracy
    family_acc = analyze_product_family_accuracy()
    
    # 4. Extract Better Keywords
    extract_better_keywords()
    
    # 5. Generate Improved Config
    generate_improved_keywords()
    
    # Summary for Interview
    print("\n" + "="*70)
    print("✅ VALIDATED NUMBERS FOR YOUR INTERVIEW")
    print("="*70)
    
    print("\n📊 EXACT METRICS (not estimates):")
    print(f"\n1. TOP-K ACCURACY (TF-IDF):")
    for k in [1, 3, 5, 10]:
        acc = top_k_results[k] / total
        print(f"   Top-{k}:  {acc:.1%} ({top_k_results[k]}/{total})")
    
    print(f"\n2. CATEGORY ACCURACY:")
    print(f"   TF-IDF:  {cat_acc_tfidf:.1%}")
    print(f"   Hybrid:  {cat_acc_hybrid:.1%}")
    
    print(f"\n3. PRODUCT FAMILY ACCURACY:")
    print(f"   6-digit:  {family_acc:.1%}")
    
    
    print("\n" + "="*70)
    print("Analysis complete!")
    print("="*70 + "\n")