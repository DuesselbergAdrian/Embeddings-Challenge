"""
Algorithm Comparison Script

This script compares the three matching algorithms:
1. Rule-based matching only
2. TF-IDF matching only
3. Embedding-based matching only
4. Hybrid approach (combining all three)

Usage:
    python compare_algorithms.py
"""

import os
import sys
import pandas as pd
import numpy as np
from typing import Callable, Iterable, Dict, List
import time

# Add src directory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from load_data import load_requirements, load_products
from evaluate import evaluate_product_prediction, accuracy

# Import the different prediction functions
# NOTE: You'll need to adjust this import based on your actual file structure
# For now, assuming tasks_improved.py is in the same directory
import tasks as tasks

# ============================================================================
# EVALUATION FUNCTIONS
# ============================================================================

def evaluate_with_details(
    data: pd.DataFrame,
    predict_fn: Callable[[pd.DataFrame], Iterable[str]],
    method_name: str
) -> Dict:
    """
    Evaluate a prediction function with detailed metrics.
    
    Args:
        data: Requirements DataFrame with 'product_id' column
        predict_fn: Function to generate predictions
        method_name: Name of the method (for logging)
        
    Returns:
        Dictionary with evaluation metrics
    """
    print(f"\n{'='*60}")
    print(f"Evaluating: {method_name}")
    print(f"{'='*60}")
    
    # Time the prediction
    start_time = time.time()
    predictions = list(predict_fn(data[['requirement', 'requirement_detail']]))
    elapsed_time = time.time() - start_time
    
    # Compute accuracy
    targets = data['product_id'].tolist()
    acc = accuracy(predictions, targets)
    
    # Compute per-category accuracy (if category info available)
    products = load_products()
    product_to_category = dict(zip(
        products['product_id'].astype(str),
        products['category'].fillna('unknown')
    ))
    
    category_stats = {}
    for target, pred in zip(targets, predictions):
        category = product_to_category.get(str(target), 'unknown')
        
        if category not in category_stats:
            category_stats[category] = {'correct': 0, 'total': 0}
        
        category_stats[category]['total'] += 1
        if target == pred:
            category_stats[category]['correct'] += 1
    
    # Print results
    print(f"\nOverall Accuracy: {acc:.2%} ({int(acc * len(predictions))}/{len(predictions)} correct)")
    print(f"Time taken: {elapsed_time:.2f} seconds")
    print(f"Speed: {len(predictions) / elapsed_time:.1f} predictions/second")
    
    print(f"\nAccuracy by Category:")
    for category, stats in sorted(category_stats.items()):
        cat_acc = stats['correct'] / stats['total'] if stats['total'] > 0 else 0
        print(f"  {category:20s}: {cat_acc:.2%} ({stats['correct']}/{stats['total']})")
    
    # Analyze errors
    print(f"\nError Analysis (first 5 errors):")
    error_count = 0
    for idx, (target, pred) in enumerate(zip(targets, predictions)):
        if target != pred and error_count < 5:
            requirement = data.iloc[idx]['requirement']
            req_detail = data.iloc[idx]['requirement_detail']
            
            print(f"\n  Error {error_count + 1}:")
            print(f"    Requirement: {requirement[:80]}...")
            if pd.notna(req_detail) and req_detail:
                print(f"    Detail: {req_detail[:80]}...")
            print(f"    Expected: {target}")
            print(f"    Predicted: {pred}")
            
            error_count += 1
    
    return {
        'method': method_name,
        'accuracy': acc,
        'time_seconds': elapsed_time,
        'speed_per_sec': len(predictions) / elapsed_time,
        'category_accuracy': {
            cat: stats['correct'] / stats['total'] if stats['total'] > 0 else 0
            for cat, stats in category_stats.items()
        }
    }


def compare_algorithms(data: pd.DataFrame, use_embeddings: bool = False):
    """
    Compare all available algorithms.
    
    Args:
        data: Requirements DataFrame
        use_embeddings: Whether to test embedding-based methods
    """
    results = []
    
    # 1. Rule-based only
    results.append(evaluate_with_details(
        data,
        tasks.predict_product_id_rules_only,
        "Rule-Based Matching (Only)"
    ))
    
    # 2. TF-IDF only
    results.append(evaluate_with_details(
        data,
        tasks.predict_product_id_tfidf_only,
        "TF-IDF Matching (Only)"
    ))
    
    # 3. Embeddings only (if enabled)
    if use_embeddings:
        try:
            results.append(evaluate_with_details(
                data,
                tasks.predict_product_id_embeddings_only,
                "Embedding-Based Matching (Only)"
            ))
        except ValueError as e:
            print(f"\nSkipping embeddings: {e}")
    
    # 4. Hybrid approach
    results.append(evaluate_with_details(
        data,
        tasks.predict_product_id,
        "Hybrid Approach (Rule + Embedding + TF-IDF)"
    ))
    
    # Print comparison summary
    print(f"\n{'='*60}")
    print("COMPARISON SUMMARY")
    print(f"{'='*60}\n")
    
    # Sort by accuracy
    results_sorted = sorted(results, key=lambda x: x['accuracy'], reverse=True)
    
    print(f"{'Method':<45s} {'Accuracy':<12s} {'Speed (req/s)':<15s}")
    print(f"{'-'*75}")
    
    for r in results_sorted:
        print(f"{r['method']:<45s} {r['accuracy']:<12.2%} {r['speed_per_sec']:<15.1f}")
    
    # Save results to CSV
    results_df = pd.DataFrame([
        {
            'Method': r['method'],
            'Accuracy': r['accuracy'],
            'Time (seconds)': r['time_seconds'],
            'Speed (req/sec)': r['speed_per_sec']
        }
        for r in results
    ])
    
    output_path = 'algorithm_comparison.csv'
    results_df.to_csv(output_path, index=False)
    print(f"\nResults saved to {output_path}")
    
    return results


# ============================================================================
# CROSS-VALIDATION ANALYSIS
# ============================================================================

def cross_validate(data: pd.DataFrame, n_splits: int = 5):
    """
    Perform k-fold cross-validation to get more robust accuracy estimates.
    
    Args:
        data: Requirements DataFrame
        n_splits: Number of folds
    """
    from sklearn.model_selection import KFold
    
    print(f"\n{'='*60}")
    print(f"Cross-Validation ({n_splits} folds)")
    print(f"{'='*60}\n")
    
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    
    methods = {
        'Rule-Based': tasks.predict_product_id_rules_only,
        'TF-IDF': tasks.predict_product_id_tfidf_only,
        'Hybrid': tasks.predict_product_id,
    }
    
    results = {name: [] for name in methods}
    
    for fold_idx, (train_idx, test_idx) in enumerate(kf.split(data)):
        print(f"Fold {fold_idx + 1}/{n_splits}...")
        
        test_data = data.iloc[test_idx]
        
        for method_name, predict_fn in methods.items():
            acc = evaluate_product_prediction(test_data, predict_fn)
            results[method_name].append(acc)
    
    # Print results
    print(f"\n{'Method':<20s} {'Mean Accuracy':<15s} {'Std Dev':<10s}")
    print(f"{'-'*50}")
    
    for method_name, accuracies in results.items():
        mean_acc = np.mean(accuracies)
        std_acc = np.std(accuracies)
        print(f"{method_name:<20s} {mean_acc:<15.2%} ±{std_acc:.3f}")


# ============================================================================
# MAIN
# ============================================================================

def main():
    """Main comparison script."""
    
    # Load data
    print("Loading data...")
    requirements = load_requirements()
    print(f"Loaded {len(requirements)} requirements")
    
    # Check for API key
    has_api_key = bool(os.getenv('OPENAI_API_KEY'))
    
    if has_api_key:
        print("\n✓ OpenAI API key found")
        print("To use embeddings, set _USE_EMBEDDINGS = True in tasks_improved.py")
    else:
        print("\n✗ No OpenAI API key found")
        print("Set OPENAI_API_KEY environment variable to use embedding-based matching")
    
    # Ask user what to run
    print("\n" + "="*60)
    print("What would you like to do?")
    print("="*60)
    print("1. Compare all algorithms (basic)")
    print("2. Compare with cross-validation")
    print("3. Both")
    print("="*60)
    
    choice = input("\nEnter choice (1-3, or press Enter for option 3): ").strip() or "3"
    
    if choice in ["1", "3"]:
        # Basic comparison
        use_emb = False
        if has_api_key:
            use_emb_input = input("\nUse embeddings? (y/n, default=n): ").strip().lower()
            use_emb = use_emb_input == 'y'
        
        compare_algorithms(requirements, use_embeddings=use_emb)
    
    if choice in ["2", "3"]:
        # Cross-validation
        cross_validate(requirements)
    
    print("\n" + "="*60)
    print("Analysis complete!")
    print("="*60)


if __name__ == "__main__":
    main()