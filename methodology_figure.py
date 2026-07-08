import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, ConnectionStyle
import numpy as np

print("📊 Generating Methodology Figure for IEEE Paper...")

fig, ax = plt.subplots(1, 1, figsize=(14, 10))
ax.set_xlim(0, 14)
ax.set_ylim(0, 10)
ax.axis('off')

# -------------------- Define Box Style --------------------
def create_box(ax, x, y, w, h, text, color='#E8F0FE', edgecolor='#2C3E50', fontsize=10, fontweight='bold'):
    box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3", 
                         facecolor=color, edgecolor=edgecolor, linewidth=2)
    ax.add_patch(box)
    ax.text(x + w/2, y + h/2, text, ha='center', va='center', 
            fontsize=fontsize, fontweight=fontweight, color='black')

def add_arrow(ax, x1, y1, x2, y2, label=""):
    arrow = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle='->', 
                            mutation_scale=20, linewidth=2, color='#2C3E50')
    ax.add_patch(arrow)
    if label:
        mid_x = (x1 + x2) / 2
        mid_y = (y1 + y2) / 2
        ax.text(mid_x, mid_y + 0.2, label, ha='center', va='bottom', 
                fontsize=8, fontstyle='italic', color='#555555')

# -------------------- 1. INPUT --------------------
create_box(ax, 5.5, 8.5, 3, 0.8, 
           "Elliptic Bitcoin Dataset\n(Transactions + Edgelist + Labels)", 
           color='#D6EAF8', fontsize=10)

# Arrow: Input -> Preprocessing
add_arrow(ax, 7, 8.5, 7, 7.5)

# -------------------- 2. DATA PREPROCESSING --------------------
create_box(ax, 5, 6.5, 4, 1.0, 
           "Data Preprocessing\n• Remove 'unknown' labels\n• Sort by timestamp\n• Filter illicit/licit", 
           color='#D5F5E3', fontsize=9)

# Arrow: Preprocessing -> Sequence
add_arrow(ax, 7, 6.5, 7, 5.5)

# -------------------- 3. SEQUENCE CONSTRUCTION --------------------
create_box(ax, 4.5, 4.5, 5, 1.0, 
           "Wallet-Based Sequence Construction\n• Group by sender (txId1)\n• Create time-ordered sequences\n• Pad/truncate to MAX_SEQ_LEN=30", 
           color='#FCF3CF', fontsize=9)

# Branch arrows: Sequence -> Feature Extraction (2 paths)
add_arrow(ax, 4.5, 5.0, 2.5, 3.5)   # Left path
add_arrow(ax, 9.5, 5.0, 11.5, 3.5) # Right path

# -------------------- 4. FEATURE EXTRACTION (LEFT) --------------------
create_box(ax, 0.5, 2.0, 4, 1.8, 
           "Path A: Temporal Sequence Statistics\n\n• Mean\n• Standard Deviation\n• Maximum\n• Minimum", 
           color='#EBDEF0', fontsize=9)

# Arrow: Left path -> Merge
add_arrow(ax, 4.5, 2.9, 6.0, 2.9)

# -------------------- 5. FEATURE EXTRACTION (RIGHT) --------------------
create_box(ax, 9.5, 2.0, 4, 1.8, 
           "Path B: Behavioral Features\n\n• Frequency\n• Burst Activity\n• Entropy\n• Unique Counterpart Ratio", 
           color='#EBDEF0', fontsize=9)

# Arrow: Right path -> Merge
add_arrow(ax, 9.5, 2.9, 8.0, 2.9)

# -------------------- 6. MERGE FEATURES --------------------
create_box(ax, 5.5, 2.2, 3, 1.0, 
           "Combined Feature Vector\n(Static Representation)", 
           color='#FADBD8', fontsize=10, fontweight='bold')

# Arrow: Merge -> Models
add_arrow(ax, 7, 2.2, 7, 1.2)

# -------------------- 7. MODEL TRAINING --------------------
create_box(ax, 3, 0.0, 8, 1.2, 
           "Model Training & Evaluation\n\nBase ML Models (XGBoost, LightGBM, CatBoost, RF, LR)  |  Deep Models (LSTM, GRU, Transformer)", 
           color='#A9DFBF', fontsize=9)

# Arrow: Models -> Ensemble (TODO: Fix y coordinate for ensemble)
# Since we need to place Ensemble above, let's adjust layout.

# Actually let's redo the bottom part with better spacing.

# Let's refresh the bottom:
# We have Merge at (5.5, 2.2) to (8.5, 3.2). Wait, box is 5.5 to 8.5 (width 3).
# Arrow down to y=1.0.
# Draw Base ML and Deep Models as separate boxes side by side.

# Clear previous bottom boxes (just recreate cleanly from Merge down)

# Remove previous model box by clearing and redrawing from merge onward.
# I'll just quickly rewrite the script to be simpler but effective.

print("\n⚠️ Regenerating with cleaner layout...")

# Just run the final version.
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

fig, ax = plt.subplots(1, 1, figsize=(16, 10))
ax.set_xlim(0, 16)
ax.set_ylim(0, 10)
ax.axis('off')

def create_box(ax, x, y, w, h, text, color='#E8F0FE', edgecolor='#2C3E50', fontsize=10):
    box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.2", 
                         facecolor=color, edgecolor=edgecolor, linewidth=2.5)
    ax.add_patch(box)
    ax.text(x + w/2, y + h/2, text, ha='center', va='center', 
            fontsize=fontsize, fontweight='bold', color='black')

def add_arrow(ax, x1, y1, x2, y2):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle='->', lw=2.5, color='#2C3E50'))

# 1. Dataset
create_box(ax, 6, 8.5, 4, 0.8, "Elliptic Bitcoin Dataset\n(203,769 transactions)", color='#D6EAF8')
add_arrow(ax, 8, 8.5, 8, 7.8)

# 2. Preprocessing
create_box(ax, 5.5, 6.8, 5, 1.0, "Data Preprocessing & Cleaning\n(Remove 'unknown', Sort by Time)", color='#D5F5E3')
add_arrow(ax, 8, 6.8, 8, 6.0)

# 3. Sequence Construction
create_box(ax, 5, 5.0, 6, 1.0, "Wallet Sequence Construction\n(Group by sender, Pad/Truncate to 30)", color='#FCF3CF')
add_arrow(ax, 5, 5.5, 2.5, 4.0)  # to left
add_arrow(ax, 11, 5.5, 13.5, 4.0) # to right

# 4. Path A: Temporal Stats
create_box(ax, 0.5, 2.5, 4, 1.8, 
           "Path A: Temporal Sequence Statistics\n\n• Mean / Std / Max / Min\nof transaction features", color='#EBDEF0', fontsize=9)
# Arrow to merge
add_arrow(ax, 4.5, 3.4, 6.5, 3.4)

# 5. Path B: Behavioral Features
create_box(ax, 11.5, 2.5, 4, 1.8, 
           "Path B: Behavioral Features\n\n• Frequency / Burst / Entropy\n• Avg Value / Unique Ratio", color='#EBDEF0', fontsize=9)
add_arrow(ax, 11.5, 3.4, 9.5, 3.4)

# 6. Merge Features
create_box(ax, 6, 2.8, 4, 1.2, "Combined Feature Vector\n(Static Representation)", color='#FADBD8')
add_arrow(ax, 8, 2.8, 8, 2.0)

# 7. Modeling Phase
# Split into ML and Deep
create_box(ax, 1, 0.8, 6, 1.5, 
           "Base ML Models\nXGBoost, LightGBM, CatBoost,\nRandom Forest, Logistic Regression", color='#A9DFBF', fontsize=9)
create_box(ax, 9, 0.8, 6, 1.5, 
           "Deep Sequence Models\nLSTM, GRU, Transformer\n(Explored, Failed due to Imbalance)", color='#F5B7B1', fontsize=9)

# Arrows from Merge to both
add_arrow(ax, 6, 2.0, 4, 1.5)
add_arrow(ax, 10, 2.0, 12, 1.5)

# 8. Adaptive Ensemble (placed above Models or connecting them)
# Let's add a box connecting them to Ensemble
create_box(ax, 4.5, -0.5, 7, 0.8, 
           "Adaptive Ensemble Layer\n(Dynamic Weights based on Validation F1/AUC)", color='#F9E79F', fontsize=10)

add_arrow(ax, 4, 0.8, 6, 0.3)   # from ML to Ensemble
add_arrow(ax, 12, 0.8, 10, 0.3) # from Deep to Ensemble

# 9. Final Output
create_box(ax, 5.5, -2.0, 5, 0.8, 
           "Final Fraud Prediction\n(Optimal Threshold Tuning)", color='#85C1E9', fontsize=10)

add_arrow(ax, 8, -0.5, 8, -1.2)

# Title
ax.text(8, 10.5, "Proposed Methodology: Behavior-Aware Temporal Sequence Modeling", 
        ha='center', va='center', fontsize=16, fontweight='bold')

plt.tight_layout()
plt.savefig('methodology_figure.png', dpi=300, bbox_inches='tight')
print("✅ Saved: methodology_figure.png")

print("\n🎉 Methodology Figure Generated Successfully!")
print("📁 File: methodology_figure.png")
print("\n📝 IEEE Caption:")
print("Fig. 1. Proposed methodology for blockchain fraud detection. The pipeline consists of: (1) Data preprocessing and cleaning, (2) Wallet-based sequence construction, (3) Dual feature extraction (temporal sequence statistics and behavioral features), (4) Feature fusion, (5) Training of base ML models and deep sequence models, (6) Adaptive ensemble learning with dynamic weighting, and (7) Final fraud prediction with optimal threshold tuning.")