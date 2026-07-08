import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Deep models performance (from your run)
deep_metrics = {
    'Model': ['LSTM', 'GRU', 'Transformer'],
    'F1-Score': [0.0681, 0.0731, 0.0870],
    'ROC-AUC': [0.5606, 0.5561, 0.5657],
    'Precision': [0.0, 0.0, 0.0],  # F1=0 means precision=0
    'Recall': [0.0, 0.0, 0.0]
}

df_deep = pd.DataFrame(deep_metrics)

# Figure 1: Bar Chart
fig, ax = plt.subplots(figsize=(10, 6))
x = np.arange(len(df_deep['Model']))
width = 0.25

bars1 = ax.bar(x - width, df_deep['F1-Score'], width, label='F1-Score', color='red', alpha=0.7)
bars2 = ax.bar(x, df_deep['ROC-AUC'], width, label='ROC-AUC', color='blue', alpha=0.7)

ax.set_xlabel('Deep Learning Models', fontsize=12)
ax.set_ylabel('Score', fontsize=12)
ax.set_title('Deep Learning Models Performance (Failed due to Class Imbalance)', fontsize=14, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(df_deep['Model'])
ax.legend()
ax.set_ylim(0, 0.7)

# Add value labels
for bar in bars1:
    height = bar.get_height()
    ax.annotate(f'{height:.3f}', xy=(bar.get_x() + bar.get_width()/2, height),
                xytext=(0, 3), textcoords="offset points", ha='center', va='bottom')
for bar in bars2:
    height = bar.get_height()
    ax.annotate(f'{height:.3f}', xy=(bar.get_x() + bar.get_width()/2, height),
                xytext=(0, 3), textcoords="offset points", ha='center', va='bottom')

ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('figure_deep_models_comparison.png', dpi=300, bbox_inches='tight')
plt.close()
print("✅ Saved: figure_deep_models_comparison.png")

# Figure 2: Random Baseline Comparison
fig, ax = plt.subplots(figsize=(8, 5))
models = ['LSTM', 'GRU', 'Transformer', 'Random (0.5)']
f1_scores = [0.0681, 0.0731, 0.0870, 0.0]
auc_scores = [0.5606, 0.5561, 0.5657, 0.5000]

x = np.arange(len(models))
width = 0.35

bars1 = ax.bar(x - width/2, f1_scores, width, label='F1-Score', color='red', alpha=0.7)
bars2 = ax.bar(x + width/2, auc_scores, width, label='ROC-AUC', color='blue', alpha=0.7)

ax.set_xlabel('Models', fontsize=12)
ax.set_ylabel('Score', fontsize=12)
ax.set_title('Deep Models vs Random Baseline', fontsize=14, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(models)
ax.legend()
ax.set_ylim(0, 0.7)
ax.axhline(y=0.5, color='gray', linestyle='--', alpha=0.5, label='Random (0.5)')

ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('figure_deep_models_vs_random.png', dpi=300, bbox_inches='tight')
plt.close()
print("✅ Saved: figure_deep_models_vs_random.png")

print("\n✅ Deep Figures Generated Successfully!")
print("📁 Files:")
print("   - figure_deep_models_comparison.png")
print("   - figure_deep_models_vs_random.png")