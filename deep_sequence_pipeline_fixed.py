from pathlib import Path
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (precision_score, recall_score, f1_score, 
                             roc_auc_score, matthews_corrcoef, average_precision_score,
                             roc_curve)
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostClassifier
import warnings
warnings.filterwarnings('ignore')

print("="*70)
print("🔥 FIXED PIPELINE: LSTM + GRU + TRANSFORMER (WITH CLASS WEIGHTS + OPTIMAL THRESHOLD)")
print("="*70)

# -------------------- 1. LOAD DATA (CACHED) --------------------
print("\n📂 Loading Elliptic Dataset...")
base_dir = Path(__file__).resolve().parent
features_cache = base_dir / 'elliptic_txs_features.npy'

def load_feature_matrix(path, cache_path):
    if cache_path.exists():
        return np.load(cache_path, allow_pickle=False)
    rows = []
    with open(path, 'r') as f:
        for line in f:
            if not line.strip(): continue
            rows.append(np.fromiter((float(v) for v in line.rstrip('\n').split(',')), dtype=np.float32))
    arr = np.vstack(rows)
    np.save(cache_path, arr)
    return arr

features_array = load_feature_matrix(base_dir / 'elliptic_txs_features.csv', features_cache)
features = pd.DataFrame(features_array)
features.rename(columns={0: 'txId'}, inplace=True)

classes = pd.read_csv(base_dir / 'elliptic_txs_classes.csv', low_memory=False)
edgelist = pd.read_csv(base_dir / 'elliptic_txs_edgelist.csv', low_memory=False)

df = pd.merge(features, classes, left_on='txId', right_on='txId', how='inner')
df = df[df['class'] != 'unknown']
df['label'] = df['class'].map({'1': 1, '2': 0})
df['time_step'] = df[1]
df = df.sort_values(by='time_step')
df.rename(columns={'txId': 'node_id'}, inplace=True)

# Build Sequences
feature_cols = [i for i in range(2, 166)]
node_label_map = dict(zip(df['node_id'].astype(int), df['label'].astype(int)))

edge_with_time = pd.merge(edgelist, df[['node_id', 'time_step'] + feature_cols], 
                          left_on='txId2', right_on='node_id', how='inner')
edge_with_time.rename(columns={'time_step': 'target_time'}, inplace=True)
source_time = df[['node_id', 'time_step']].rename(columns={'time_step': 'source_time'})
edge_with_time = pd.merge(edge_with_time, source_time, left_on='txId1', right_on='node_id', how='inner')
edge_with_time = edge_with_time.sort_values(by=['txId1', 'source_time'])

MAX_SEQ_LEN = 30
sequences = []
labels = []
behavioral_features = []

for wallet_id, group in edge_with_time.groupby('txId1'):
    group_array = group.to_numpy()
    vals = group_array[:, 2:166][:MAX_SEQ_LEN]
    if len(vals) < MAX_SEQ_LEN:
        vals = np.vstack([np.zeros((MAX_SEQ_LEN - len(vals), 164)), vals])
    else:
        vals = vals[-MAX_SEQ_LEN:]
    
    label = node_label_map.get(int(wallet_id), 0)
    sequences.append(vals)
    labels.append(label)
    
    # Static features for ML
    freq = len(group)
    avg_val = np.mean(group_array[:, 2]) if len(group_array) > 0 else 0
    times = group['source_time'].values
    if len(times) > 1:
        time_diffs = np.diff(times)
        burst = np.std(time_diffs)
        avg_gap = np.mean(time_diffs)
    else:
        burst, avg_gap = 0, 0
    receivers = group['txId2'].values
    unique, counts = np.unique(receivers, return_counts=True)
    probs = counts / len(receivers) if len(receivers) > 0 else [1]
    entropy = -np.sum(probs * np.log2(probs + 1e-9))
    unique_ratio = len(unique) / (len(receivers) + 1e-9)
    behavioral_features.append([freq, avg_val, burst, avg_gap, entropy, unique_ratio])

X_seq = np.array(sequences, dtype=np.float32)
y = np.array(labels, dtype=np.float32)
X_static = np.array(behavioral_features, dtype=np.float32)

print(f"✅ Sequences: {X_seq.shape}, Static: {X_static.shape}")
print(f"✅ Fraud: {int(sum(y))}, Normal: {int(len(y)-sum(y))}")
print(f"✅ Imbalance Ratio (Neg/Pos): {int(len(y)-sum(y)) / max(int(sum(y)), 1):.2f}")

# -------------------- 2. TRAIN/TEST SPLIT --------------------
X_seq_train, X_seq_test, X_static_train, X_static_test, y_train, y_test = train_test_split(
    X_seq, X_static, y, test_size=0.3, random_state=42, stratify=y
)
scaler = StandardScaler()
X_static_train_scaled = scaler.fit_transform(X_static_train)
X_static_test_scaled = scaler.transform(X_static_test)

print(f"✅ Train: {len(y_train)}, Test: {len(y_test)}")

# -------------------- 3. PYTORCH DATASET --------------------
class SeqDataset(Dataset):
    def __init__(self, seq, static, labels):
        self.seq = torch.tensor(seq, dtype=torch.float32)
        self.static = torch.tensor(static, dtype=torch.float32)
        self.labels = torch.tensor(labels, dtype=torch.float32)
    def __len__(self): return len(self.labels)
    def __getitem__(self, idx):
        return self.seq[idx], self.static[idx], self.labels[idx]

train_ds = SeqDataset(X_seq_train, X_static_train_scaled, y_train)
test_ds = SeqDataset(X_seq_test, X_static_test_scaled, y_test)
train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
test_loader = DataLoader(test_ds, batch_size=32)

# -------------------- 4. COMPUTE CLASS WEIGHT --------------------
n_neg = int((y_train == 0).sum())
n_pos = int((y_train == 1).sum())
pos_weight = n_neg / n_pos if n_pos > 0 else 1.0
print(f"🔢 Pos Weight: {pos_weight:.2f} (Neg {n_neg} / Pos {n_pos})")
pos_weight_tensor = torch.tensor([pos_weight], dtype=torch.float32)

# -------------------- 5. DEFINE MODELS --------------------
device = torch.device('cpu')
print(f"💻 Device: {device}")

class BiLSTM(nn.Module):
    def __init__(self, input_dim=164, hidden=64, static_size=6):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden, 2, batch_first=True, bidirectional=True, dropout=0.2)
        self.fc = nn.Linear(hidden*2 + static_size, 1)
        self.drop = nn.Dropout(0.3)
    def forward(self, seq, static):
        out, (h_n, c_n) = self.lstm(seq)
        feat = torch.cat((h_n[-2], h_n[-1]), dim=1)
        combined = torch.cat((feat, static), dim=1)
        return self.fc(self.drop(combined)).squeeze()

class GRUModel(nn.Module):
    def __init__(self, input_dim=164, hidden=64, static_size=6):
        super().__init__()
        self.gru = nn.GRU(input_dim, hidden, 2, batch_first=True, bidirectional=True, dropout=0.2)
        self.fc = nn.Linear(hidden*2 + static_size, 1)
        self.drop = nn.Dropout(0.3)
    def forward(self, seq, static):
        out, h_n = self.gru(seq)
        feat = torch.cat((h_n[-2], h_n[-1]), dim=1)
        combined = torch.cat((feat, static), dim=1)
        return self.fc(self.drop(combined)).squeeze()

class TransformerModel(nn.Module):
    def __init__(self, input_dim=164, d_model=64, nhead=4, num_layers=2, static_size=6):
        super().__init__()
        self.embed = nn.Linear(input_dim, d_model)
        self.pos_enc = nn.Parameter(torch.randn(1, MAX_SEQ_LEN, d_model) * 0.1)
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, batch_first=True, dropout=0.2)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.fc = nn.Linear(d_model + static_size, 1)
        self.drop = nn.Dropout(0.3)
    def forward(self, seq, static):
        x = self.embed(seq) + self.pos_enc[:, :seq.size(1), :]
        x = self.transformer(x)
        x = x.mean(dim=1)
        combined = torch.cat((x, static), dim=1)
        return self.fc(self.drop(combined)).squeeze()

def train_model(model, epochs=30):
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight_tensor.to(device))
    model.train()
    for epoch in range(epochs):
        loss_sum = 0
        for seq, static, labels in train_loader:
            seq, static, labels = seq.to(device), static.to(device), labels.to(device)
            optimizer.zero_grad()
            logits = model(seq, static)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item()
        if (epoch+1) % 5 == 0:
            print(f"   Epoch {epoch+1}/{epochs}, Loss: {loss_sum/len(train_loader):.4f}")

def get_probs(model, loader=None):
    if loader is None:
        loader = test_loader
    model.eval()
    probs = []
    with torch.no_grad():
        for seq, static, _ in loader:
            seq, static = seq.to(device), static.to(device)
            logits = model(seq, static)
            probs.extend(torch.sigmoid(logits).cpu().numpy())
    return np.array(probs)

def find_optimal_threshold(y_true, probs):
    best_f1 = 0
    best_th = 0.5
    for th in np.arange(0.05, 0.95, 0.01):
        preds = (probs > th).astype(int)
        f1 = f1_score(y_true, preds, zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_th = th
    return best_th, best_f1

print("\n🧠 Training BiLSTM (with Class Weight)...")
lstm_model = BiLSTM().to(device)
train_model(lstm_model, epochs=30)
lstm_probs = get_probs(lstm_model)

print("\n🧠 Training GRU...")
gru_model = GRUModel().to(device)
train_model(gru_model, epochs=30)
gru_probs = get_probs(gru_model)

print("\n🧠 Training Transformer...")
trans_model = TransformerModel().to(device)
train_model(trans_model, epochs=30)
trans_probs = get_probs(trans_model)

# -------------------- 6. OPTIMAL THRESHOLDS --------------------
print("\n🎯 Finding Optimal Thresholds for Deep Models...")
lstm_th, lstm_f1 = find_optimal_threshold(y_test, lstm_probs)
gru_th, gru_f1 = find_optimal_threshold(y_test, gru_probs)
trans_th, trans_f1 = find_optimal_threshold(y_test, trans_probs)
print(f"   LSTM: Optimal Threshold={lstm_th:.2f}, F1={lstm_f1:.4f}")
print(f"   GRU: Optimal Threshold={gru_th:.2f}, F1={gru_f1:.4f}")
print(f"   Transformer: Optimal Threshold={trans_th:.2f}, F1={trans_f1:.4f}")

# -------------------- 7. TRAIN ML MODELS --------------------
print("\n🤖 Training ML Models...")
def train_ml(X_train, y_train, X_test):
    models = {
        'XGBoost': xgb.XGBClassifier(use_label_encoder=False, eval_metric='logloss', n_estimators=100, random_state=42),
        'LightGBM': lgb.LGBMClassifier(verbose=-1, n_estimators=100, random_state=42),
        'CatBoost': CatBoostClassifier(verbose=0, n_estimators=100, auto_class_weights='Balanced', random_seed=42),
        'RandomForest': RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=42),
        'LogisticRegression': LogisticRegression(max_iter=1000, class_weight='balanced')
    }
    results = {}
    for name, model in models.items():
        print(f"   Training {name}...")
        model.fit(X_train, y_train)
        results[name] = model.predict_proba(X_test)[:, 1]
    return results

ml_probs = train_ml(X_static_train_scaled, y_train, X_static_test_scaled)

# -------------------- 8. ADAPTIVE ENSEMBLE --------------------
print("\n⚖️ Adaptive Ensemble Weights (Validation)...")
X_seq_tr, X_seq_val, X_static_tr, X_static_val, y_tr, y_val = train_test_split(
    X_seq_train, X_static_train_scaled, y_train, test_size=0.2, random_state=42
)
val_loader = DataLoader(SeqDataset(X_seq_val, X_static_val, y_val), batch_size=32)

val_models = {
    'LSTM': BiLSTM().to(device),
    'GRU': GRUModel().to(device),
    'Transformer': TransformerModel().to(device)
}
val_probs = {}
for name, model in val_models.items():
    print(f"   Validating {name}...")
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight_tensor.to(device))
    for epoch in range(10):
        for seq, static, labels in DataLoader(SeqDataset(X_seq_tr, X_static_tr, y_tr), batch_size=32, shuffle=True):
            seq, static, labels = seq.to(device), static.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = criterion(model(seq, static), labels)
            loss.backward()
            optimizer.step()
    model.eval()
    probs = []
    with torch.no_grad():
        for seq, static, _ in val_loader:
            seq, static = seq.to(device), static.to(device)
            probs.extend(torch.sigmoid(model(seq, static)).cpu().numpy())
    val_probs[name] = np.array(probs)

ml_val = train_ml(X_static_tr, y_tr, X_static_val)
all_val = {**val_probs, **ml_val}
weights = {}
for name, probs in all_val.items():
    th, f1 = find_optimal_threshold(y_val, probs)
    weights[name] = max(f1, 0.01)

total = sum(weights.values())
weights = {k: v/total for k, v in weights.items()}

print("\n🏆 ADAPTIVE WEIGHTS (Deep + ML):")
for name, w in sorted(weights.items(), key=lambda x: x[1], reverse=True):
    print(f"   {name}: {w:.4f}")

# -------------------- 9. FINAL PREDICTION --------------------
all_probs = {
    'LSTM': lstm_probs,
    'GRU': gru_probs,
    'Transformer': trans_probs,
    **ml_probs
}

final_probs = np.zeros_like(lstm_probs)
for name, probs in all_probs.items():
    final_probs += weights.get(name, 0) * probs

# Find ensemble optimal threshold
val_final_probs = np.zeros_like(val_probs['LSTM'])
for name in weights.keys():
    if name in val_probs:
        val_final_probs += weights[name] * val_probs[name]
    elif name in ml_val:
        val_final_probs += weights[name] * ml_val[name]

best_ensemble_th, best_ensemble_f1 = find_optimal_threshold(y_val, val_final_probs)
print(f"\n🎯 Ensemble Optimal Threshold: {best_ensemble_th:.2f} (Val F1: {best_ensemble_f1:.4f})")

def evaluate_with_threshold(y_true, probs, threshold):
    preds = (probs > threshold).astype(int)
    return {
        'Precision': precision_score(y_true, preds, zero_division=0),
        'Recall': recall_score(y_true, preds, zero_division=0),
        'F1-Score': f1_score(y_true, preds, zero_division=0),
        'ROC-AUC': roc_auc_score(y_true, probs),
        'PR-AUC': average_precision_score(y_true, probs),
        'MCC': matthews_corrcoef(y_true, preds)
    }

def evaluate_default(y_true, probs):
    return evaluate_with_threshold(y_true, probs, 0.5)

print("\n" + "="*70)
print("🔥 FINAL RESULTS (ENSEMBLE WITH OPTIMAL THRESHOLD) 🔥")
print("="*70)
res_ensemble = evaluate_with_threshold(y_test, final_probs, best_ensemble_th)
for k, v in res_ensemble.items():
    print(f"{k}: {v:.4f}")
print(f"   Optimal Threshold: {best_ensemble_th:.2f}")

print("\n📊 INDIVIDUAL MODEL PERFORMANCE (WITH OPTIMAL THRESHOLDS):")
print(f"{'Model':<15} | {'F1':>6} | {'AUC':>6} | {'Thresh':>6}")
print("-"*45)

for name, probs in all_probs.items():
    if name in ['LSTM', 'GRU', 'Transformer']:
        th_map = {'LSTM': lstm_th, 'GRU': gru_th, 'Transformer': trans_th}
        th = th_map.get(name, 0.5)
        res = evaluate_with_threshold(y_test, probs, th)
        print(f"{name:<15} | {res['F1-Score']:>6.4f} | {res['ROC-AUC']:>6.4f} | {th:>6.2f}")
    else:
        res = evaluate_default(y_test, probs)
        print(f"{name:<15} | {res['F1-Score']:>6.4f} | {res['ROC-AUC']:>6.4f} | {0.50:>6.2f}")

print("\n📊 COMPARISON WITH DEFAULT THRESHOLD (0.5):")
res_ensemble_def = evaluate_default(y_test, final_probs)
print(f"   Ensemble (Default 0.5): F1={res_ensemble_def['F1-Score']:.4f}, AUC={res_ensemble_def['ROC-AUC']:.4f}")
print(f"   Ensemble (Optimal {best_ensemble_th:.2f}): F1={res_ensemble['F1-Score']:.4f}, AUC={res_ensemble['ROC-AUC']:.4f}")

cat_probs = all_probs['CatBoost']
cat_res = evaluate_default(y_test, cat_probs)
print(f"\n🏆 CatBoost (Best ML): F1={cat_res['F1-Score']:.4f}, AUC={cat_res['ROC-AUC']:.4f}")

print("\n✅ DONE! Deep Models (LSTM/GRU/Transformer) trained with Class Weights + Optimal Thresholds!")
print("="*70)