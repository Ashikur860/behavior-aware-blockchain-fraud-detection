import pandas as pd
import os

print("✅ Elliptic Dataset Load Test")
print("="*30)

# 1. Load the CLASSES file
classes = pd.read_csv('elliptic_txs_classes.csv')
print(f"📊 Classes Shape: {classes.shape}")
print("Label Distribution (Illicit vs Licit):")
print(classes['class'].value_counts())
print("-"*30)

# 2. Load the EDGELIST file
edgelist = pd.read_csv('elliptic_txs_edgelist.csv')
print(f"🔗 Edgelist Shape: {edgelist.shape}")
print(edgelist.head())
print("-"*30)

# 3. Load the FEATURES file (OPTIMIZED for large file!)
print("⏳ Loading 673MB features file... This will take 30-60 seconds. Please wait.")
features = pd.read_csv('elliptic_txs_features.csv', header=None, low_memory=False)
print(f"🧩 Features Shape: {features.shape}")
print("First 5 default column names (since no header):")
print(features.columns[:5].tolist())

print("\n🎉 All files loaded successfully! No errors found.")