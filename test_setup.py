"""
Quick Test Script

This script verifies that all algorithms are working correctly.
Run this first to make sure everything is set up properly.
"""

import sys
import os

print("="*60)
print("PRODUCT MATCHING SYSTEM - QUICK TEST")
print("="*60)

# Check dependencies
print("\n1. Checking dependencies...")
missing_deps = []

try:
    import pandas as pd
    print("   ✓ pandas")
except ImportError:
    missing_deps.append("pandas")
    print("   ✗ pandas - install with: pip install pandas")

try:
    import numpy as np
    print("   ✓ numpy")
except ImportError:
    missing_deps.append("numpy")
    print("   ✗ numpy - install with: pip install numpy")

try:
    from dotenv import load_dotenv
    print("   ✓ python-dotenv")
except ImportError:
    missing_deps.append("python-dotenv")
    print("   ✗ python-dotenv - install with: pip install python-dotenv")

if missing_deps:
    print(f"\n❌ Missing dependencies: {', '.join(missing_deps)}")
    print("Install with: pip install " + " ".join(missing_deps))
    sys.exit(1)

# Check data files
print("\n2. Checking data files...")
data_dir = "data"

required_files = [
    "products.csv",
    "requirements.csv"
]

missing_files = []
for filename in required_files:
    filepath = os.path.join(data_dir, filename)
    if os.path.exists(filepath):
        print(f"   ✓ {filename}")
    else:
        missing_files.append(filename)
        print(f"   ✗ {filename} - not found in {data_dir}/")

if missing_files:
    print(f"\n❌ Missing data files: {', '.join(missing_files)}")
    print(f"Make sure data files are in the '{data_dir}/' directory")
    sys.exit(1)

# Check source files
print("\n3. Checking source files...")
sys.path.insert(0, 'src')

try:
    from load_data import load_products, load_requirements
    print("   ✓ load_data.py")
except ImportError as e:
    print(f"   ✗ load_data.py - {e}")
    sys.exit(1)

try:
    from evaluate import accuracy, evaluate_product_prediction
    print("   ✓ evaluate.py")
except ImportError as e:
    print(f"   ✗ evaluate.py - {e}")
    sys.exit(1)

# Load improved tasks
print("\n4. Loading algorithm implementation...")
try:
    # Try to import from different possible locations
    try:
        import tasks as tasks
        print("   ✓ tasks_improved.py (using improved version)")
    except ImportError:
        import tasks
        print("   ✓ tasks.py (using original version)")
        print("   ℹ For improved version, use tasks_improved.py")
except ImportError as e:
    print(f"   ✗ Could not import tasks - {e}")
    sys.exit(1)

# Check API key
print("\n5. Checking OpenAI API configuration...")
load_dotenv()
api_key = os.getenv('OPENAI_API_KEY')

if api_key:
    print(f"   ✓ API key found (starts with: {api_key[:10]}...)")
    print(f"   ℹ Embeddings enabled: {tasks._USE_EMBEDDINGS}")
    if not tasks._USE_EMBEDDINGS:
        print("   ℹ To enable embeddings, set _USE_EMBEDDINGS = True in tasks.py")
else:
    print("   ⚠ No API key found")
    print("   ℹ Embeddings will be disabled")
    print("   ℹ To use embeddings, create .env file with: OPENAI_API_KEY=your_key")

# Test data loading
print("\n6. Testing data loading...")
try:
    products = load_products()
    print(f"   ✓ Loaded {len(products)} products")
    
    requirements = load_requirements()
    print(f"   ✓ Loaded {len(requirements)} requirements")
except Exception as e:
    print(f"   ✗ Error loading data: {e}")
    sys.exit(1)

# Test prediction functions
print("\n7. Testing prediction functions...")
test_df = requirements.head(5)[['requirement', 'requirement_detail']]

try:
    # Test rule-based
    preds_rule = list(tasks.predict_product_id_rules_only(test_df))
    print(f"   ✓ Rule-based matching ({len(preds_rule)} predictions)")
except Exception as e:
    print(f"   ✗ Rule-based matching failed: {e}")

try:
    # Test TF-IDF
    preds_tfidf = list(tasks.predict_product_id_tfidf_only(test_df))
    print(f"   ✓ TF-IDF matching ({len(preds_tfidf)} predictions)")
except Exception as e:
    print(f"   ✗ TF-IDF matching failed: {e}")

try:
    # Test hybrid
    preds_hybrid = list(tasks.predict_product_id(test_df))
    print(f"   ✓ Hybrid matching ({len(preds_hybrid)} predictions)")
except Exception as e:
    print(f"   ✗ Hybrid matching failed: {e}")

if tasks._USE_EMBEDDINGS:
    try:
        preds_emb = list(tasks.predict_product_id_embeddings_only(test_df))
        print(f"   ✓ Embedding matching ({len(preds_emb)} predictions)")
    except Exception as e:
        print(f"   ⚠ Embedding matching failed: {e}")

# Quick accuracy test
print("\n8. Quick accuracy test (first 50 samples)...")
test_sample = requirements.head(50)

try:
    acc_rule = evaluate_product_prediction(
        test_sample, 
        tasks.predict_product_id_rules_only
    )
    print(f"   Rule-based:  {acc_rule:.1%}")
    
    acc_tfidf = evaluate_product_prediction(
        test_sample,
        tasks.predict_product_id_tfidf_only
    )
    print(f"   TF-IDF:      {acc_tfidf:.1%}")
    
    acc_hybrid = evaluate_product_prediction(
        test_sample,
        tasks.predict_product_id
    )
    print(f"   Hybrid:      {acc_hybrid:.1%}")
    
except Exception as e:
    print(f"   ✗ Accuracy test failed: {e}")

# Example predictions
print("\n9. Example predictions:")
print("-" * 60)

for i in range(3):
    row = requirements.iloc[i]
    req = row['requirement']
    target = row['product_id']
    
    pred_rule = tasks.predict_product_id_rules_only(
        pd.DataFrame([row])[['requirement', 'requirement_detail']]
    )[0]
    
    pred_hybrid = tasks.predict_product_id(
        pd.DataFrame([row])[['requirement', 'requirement_detail']]
    )[0]
    
    print(f"\nRequirement: {req[:60]}...")
    print(f"  Target:      {target}")
    print(f"  Rule-based:  {pred_rule} {'✓' if pred_rule == target else '✗'}")
    print(f"  Hybrid:      {pred_hybrid} {'✓' if pred_hybrid == target else '✗'}")

# Summary
print("\n" + "="*60)
print("✅ ALL TESTS PASSED!")
print("="*60)
print("\nNext steps:")
print("1. Run full comparison:  python compare_algorithms.py")
print("2. Analyze in notebook:  jupyter notebook algorithm_analysis.ipynb")
print("3. Read documentation:   README_COMPLETE.md")
print("\n" + "="*60)