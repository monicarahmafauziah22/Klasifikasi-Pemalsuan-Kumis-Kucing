import pandas as pd
import numpy as np
from sklearn.feature_selection import f_classif
import matplotlib.pyplot as plt
import os
from matplotlib.patches import Ellipse
import matplotlib.transforms as transforms

# =====================================
# Kualitas plot (tajam)
# =====================================
plt.rcParams['figure.dpi'] = 150
plt.rcParams['savefig.dpi'] = 600

# Pastikan folder Temp ada
if not os.path.exists("Temp"):
    os.makedirs("Temp")

# =====================================
# LOAD DATA
# =====================================
file_path = "Temp/Data_Preprocessed.xlsx"
df = pd.read_excel(file_path)

wavelengths = df.iloc[:, 0].values
class_cols = df.columns[1:]

labels = []
for col in class_cols:
    if col.startswith("KK"):
        labels.append("KK")
    elif col.startswith("B"):
        labels.append("B")
    elif col.startswith("T"):
        labels.append("T")
    elif col.startswith("KB5%"):
        labels.append("KB5%")
    elif col.startswith("KB25%"):
        labels.append("KB25%")
    elif col.startswith("KB50%"):
        labels.append("KB50%")
    elif col.startswith("KT5%"):
        labels.append("KT5%")
    elif col.startswith("KT25%"):
        labels.append("KT25%")
    elif col.startswith("KT50%"):
        labels.append("KT50%")
    else:
        labels.append("Unknown")

labels = np.array(labels)

# =====================================
# BENTUK X DAN y
# =====================================
X = df.iloc[:, 1:].T.values
y = labels

# =====================================
# HITUNG F-SCORE
# =====================================
F, p = f_classif(X, y)

result = pd.DataFrame({
    "Wavelength (nm)": wavelengths,
    "F_score": F,
    "p_value": p
})

fscore_file = "Temp/Fscore_per_wavelength.xlsx"
if os.path.exists(fscore_file):
    os.remove(fscore_file)

result.to_excel(fscore_file, index=False)
print("F-score disimpan")

# =====================================
# PLOT F-SCORE
# =====================================
plt.figure(figsize=(12, 7))
plt.plot(result["Wavelength (nm)"], result["F_score"], '.', alpha=0.8)
plt.xlabel("Wavelength (nm)")
plt.ylabel("F-score")
plt.title("F-score per Wavelength")
plt.grid(True, linestyle='--', alpha=0.6)

plt.savefig("Temp/Fscore_plot.png", bbox_inches="tight")
plt.show()
plt.close()

# =====================================
# AMBIL 200 TERATAS
# =====================================
vara = 200
top_fscores = result.nlargest(vara, "F_score")
top_wavelengths = top_fscores["Wavelength (nm)"]

df_filtered = df[df.iloc[:, 0].isin(top_wavelengths)]

filtered_file = "Temp/Data_Filtered.xlsx"
if os.path.exists(filtered_file):
    os.remove(filtered_file)

df_filtered.to_excel(filtered_file, index=False)
print("Data filtered disimpan")

# =====================================
# SCATTER BERDASARKAN KELAS F-SCORE
# =====================================
df_long = df_filtered.melt(
    id_vars=df.columns[0],
    var_name="Sample",
    value_name="UV-Vis"
)
df_long.rename(columns={df.columns[0]: "Wavelength (nm)"}, inplace=True)

df_plot = pd.merge(
    df_long,
    top_fscores[["Wavelength (nm)", "F_score"]],
    on="Wavelength (nm)"
)

df_plot["f_class"] = pd.qcut(df_plot["F_score"], 5, labels=False, duplicates='drop')
bins = pd.qcut(df_plot["F_score"], 5, duplicates='drop').cat.categories

markers = ['o', 's', '^', 'D', 'P']

fig, ax = plt.subplots(figsize=(15, 9))

for i, b in enumerate(bins):
    subset = df_plot[df_plot["f_class"] == i]
    ax.scatter(
        subset["Wavelength (nm)"],
        subset["UV-Vis"],
        marker=markers[i],
        label=f"F-score: {b}",
        alpha=0.7,
        s=40
    )

ax.set_xlabel("Wavelength (nm)")
ax.set_ylabel("UV-Vis Absorbance")
ax.set_title("UV-Vis Scatter of Top 200 F-score Wavelengths")
ax.legend()
ax.grid(True, linestyle="--", alpha=0.6)

plt.savefig("Temp/Scatter_by_Fscore.png", bbox_inches="tight")
plt.show()
plt.close()


print("Elips Setelah F Score")


# =====================================
# CONFIDENCE ELLIPSE FUNCTION
# =====================================
def confidence_ellipse(x, y, ax, n_std=2.0, facecolor='none', **kwargs):
    cov = np.cov(x, y)
    pearson = cov[0, 1] / np.sqrt(cov[0, 0] * cov[1, 1])

    ell_radius_x = np.sqrt(1 + pearson)
    ell_radius_y = np.sqrt(1 - pearson)

    ellipse = Ellipse((0, 0),
                      width=ell_radius_x * 2,
                      height=ell_radius_y * 2,
                      facecolor=facecolor,
                      **kwargs)

    scale_x = np.sqrt(cov[0, 0]) * n_std
    scale_y = np.sqrt(cov[1, 1]) * n_std

    mean_x = np.mean(x)
    mean_y = np.mean(y)

    transf = transforms.Affine2D() \
        .rotate_deg(45) \
        .scale(scale_x, scale_y) \
        .translate(mean_x, mean_y)

    ellipse.set_transform(transf + ax.transData)
    ax.add_patch(ellipse)

# =====================================
# SCATTER + ELLIPSE PER KELAS
# =====================================
sample_to_class = dict(zip(class_cols, labels))
df_long["Class"] = df_long["Sample"].map(sample_to_class)

fig, ax = plt.subplots(figsize=(16, 10))

classes = df_long["Class"].unique()
colors = plt.cm.tab10(np.linspace(0, 1, len(classes)))

for color, cls in zip(colors, classes):
    d = df_long[df_long["Class"] == cls]

    ax.scatter(
        d["Wavelength (nm)"],
        d["UV-Vis"],
        color=color,
        label=cls,
        s=18,
        alpha=0.6
    )

    confidence_ellipse(
        d["Wavelength (nm)"],
        d["UV-Vis"],
        ax,
        edgecolor=color,
        facecolor=color,
        alpha=0.15,
        linewidth=2
    )

ax.set_xlabel("Wavelength (nm)")
ax.set_ylabel("UV-Vis Absorbance")
ax.set_title("Filtered Data with Confidence Ellipses per Class")
ax.legend()
ax.grid(True, linestyle='--', alpha=0.6)

plt.savefig("Temp/Scatter_with_Ellipses.png", bbox_inches='tight')
plt.show()
plt.close()

print("Semua plot selesai dan tampil dengan jelas!")
