import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import xgboost as xgb
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_val_predict
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, confusion_matrix
from sklearn.preprocessing import LabelEncoder

# ==========================================
# 1. LOAD & PREPARE DATA
# ==========================================
input_path = "Temp/Data_Filtered.xlsx"
if not os.path.exists(input_path):
    raise FileNotFoundError(f"File {input_path} tidak ditemukan. Pastikan script preprocessing sudah dijalankan.")

df = pd.read_excel(input_path)

# Transpose: Baris = Sampel, Kolom = Fitur (Wavelength)
X_raw = df.iloc[:, 1:].T 
X_raw.columns = df.iloc[:, 0].astype(str)

# Generate Label berdasarkan prefix nama sampel
sample_names = X_raw.index 
labels = []
for name in sample_names:
    if name.startswith("KK"): labels.append("KK")
    elif name.startswith("B"): labels.append("B")
    elif name.startswith("T"): labels.append("T")
    elif name.startswith("KB5%"): labels.append("KB5%")
    elif name.startswith("KB25%"): labels.append("KB25%")
    elif name.startswith("KB50%"): labels.append("KB50%")
    elif name.startswith("KT5%"): labels.append("KT5%")
    elif name.startswith("KT25%"): labels.append("KT25%")
    elif name.startswith("KT50%"): labels.append("KT50%")
    else: labels.append("Unknown")

# Encode Label ke Angka
le = LabelEncoder()
y = le.fit_transform(labels)
X = X_raw.values


df_X = pd.DataFrame(X)
df_y = pd.Series(y)
df_all = pd.concat([df_X, df_y.rename("label")], axis=1)

max_count = df_all['label'].value_counts().max()
target_count = max_count * 2 


df_siap = pd.DataFrame()


for label_val in df_all['label'].unique():
    df_class = df_all[df_all['label'] == label_val]
    current_len = len(df_class)
    

    if current_len == 0: continue
    n_repeat = int(np.ceil(target_count / current_len))
    

    df_class_siap = pd.concat([df_class]*n_repeat, axis=0).iloc[:target_count]
    df_siap = pd.concat([df_siap, df_class_siap], axis=0)


df_siap = df_siap.sample(frac=1, random_state=42).reset_index(drop=True)


X = df_siap.iloc[:, :-1].values
y = df_siap['label'].values



# ==========================================
# 2. KONFIGURASI XGBOOST & RANDOM SEARCH
# ==========================================
# Inisialisasi Model Dasar
xgb_model = xgb.XGBClassifier(
    objective='multi:softmax',
    eval_metric='mlogloss',
    use_label_encoder=False,
    random_state=42,
    n_jobs=-1
)

# Ruang Hyperparameter
param_grid = {
    'n_estimators': [50, 100, 200, 300],
    'learning_rate': [0.01, 0.05, 0.1, 0.2, 0.3],
    'max_depth': [3, 5, 6, 10],
    'subsample': [0.6, 0.7, 0.8, 1.0],
    'colsample_bytree': [0.6, 0.7, 0.8, 1.0],
    'gamma': [0, 0.1, 0.2]
}

# Skema Validasi: 5-Fold Cross Validation
cv_strategy = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# Inisialisasi Modul RandomizedSearchCV
random_search = RandomizedSearchCV(
    estimator=xgb_model,
    param_distributions=param_grid,
    n_iter=20, 
    scoring='accuracy', 
    cv=cv_strategy,
    verbose=3, 
    random_state=42,
    n_jobs=-1,
    return_train_score=True
)

print("\n" + "="*50)
print("MEMULAI OPTIMASI DENGAN RANDOMIZEDSEARCHCV")
print("="*50)
random_search.fit(X, y)

# ==========================================
# PRINT PERKEMBANGAN OPTIMASI (PROGRESS TRACKING)
# ==========================================
print("\n" + "="*60)
print("PERKEMBANGAN OPTIMASI RANDOM SEARCH")
print("="*60)

cv_results = pd.DataFrame(random_search.cv_results_)
best_so_far = 0

for i in range(len(cv_results)):
    mean_score = cv_results.loc[i, 'mean_test_score']
    std_score = cv_results.loc[i, 'std_test_score']
    params = cv_results.loc[i, 'params']

    if mean_score > best_so_far:
        best_so_far = mean_score
        status = "🔥 BEST"
    else:
        status = ""

    print(
        f"Episode {i+1:02d} | "
        f"Accuracy: {mean_score:.4f} ± {std_score:.4f} | "
        f"Best: {best_so_far:.4f} {status}"
    )
    print(f"   Params: {params}\n")

# ==========================================
# 3. EVALUASI AKHIR (5-FOLD CROSS VALIDATION)
# ==========================================
print("\n" + "="*50)
print("MENGHITUNG METRIK FINAL")
print("="*50)

# Menggunakan parameter terbaik untuk mendapatkan prediksi seluruh data via CV
best_params = random_search.best_params_
final_model = xgb.XGBClassifier(**best_params, random_state=42, n_jobs=-1)
y_pred = cross_val_predict(final_model, X, y, cv=cv_strategy)

# Perhitungan Metrik Standar
acc = accuracy_score(y, y_pred)
f1 = f1_score(y, y_pred, average='weighted')
prec = precision_score(y, y_pred, average='weighted', zero_division=0)
recall = recall_score(y, y_pred, average='weighted')

# Perhitungan Sensitivity & Specificity (Multiclass)
cm = confusion_matrix(y, y_pred)
FP = cm.sum(axis=0) - np.diag(cm)
FN = cm.sum(axis=1) - np.diag(cm)
TP = np.diag(cm)
TN = cm.sum() - (FP + FN + TP)

with np.errstate(divide='ignore', invalid='ignore'):
    class_sensitivity = TP / (TP + FN)
    class_specificity = TN / (TN + FP)

avg_sensitivity = np.mean(np.nan_to_num(class_sensitivity))
avg_specificity = np.mean(np.nan_to_num(class_specificity))

# Output Hasil
print(f"Akurasi       : {acc:.4f}")
print(f"F1 Score      : {f1:.4f}")
print(f"Precission    : {prec:.4f}")
print(f"Recall        : {recall:.4f}")
print(f"Sensitivities : {avg_sensitivity:.4f}")
print(f"Specitivities : {avg_specificity:.4f}")
print("-" * 30)
print(f"Best Params   : {best_params}")


# ==========================================
# 4. SAVE PLOT EPISODES VS REWARDS (MONOTONIC)
# ==========================================
cv_results = pd.DataFrame(random_search.cv_results_)
original_rewards = cv_results['mean_test_score']

# LOGIKA MONOLITIK/MONOTON
monotonic_rewards = np.maximum.accumulate(original_rewards)
episodes = range(1, len(monotonic_rewards) + 1)

plt.figure(figsize=(10, 6))

plt.plot(episodes, monotonic_rewards, marker='s', markersize=4, 
         linestyle='-', color='teal', label='Best Accuracy So Far')

plt.scatter(episodes, original_rewards, color='orange', alpha=0.3, 
            s=10, label='Iteration Accuracy (Raw)')

plt.axhline(y=acc, color='r', linestyle='--', label=f'Final Best: {acc:.4f}')

plt.title('Episodes Vs Rewards (Monotonic Improvement - XGBoost)')
plt.xlabel('Episodes (Random Search Iterations)')
plt.ylabel('Rewards (Best Mean Accuracy)')
plt.grid(True, alpha=0.3)
plt.legend(loc='lower right')

# Simpan Plot
plot_dir = "Temp"
if not os.path.exists(plot_dir):
    os.makedirs(plot_dir)

plot_path = os.path.join(plot_dir, "Episodes_Vs_Rewards_Monotonic.png")
plt.savefig(plot_path, dpi=300)
plt.show()

print(f"\nPlot monolitik telah disimpan di: {plot_path}")