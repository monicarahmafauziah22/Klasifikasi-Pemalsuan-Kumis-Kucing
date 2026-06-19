import pandas as pd
import numpy as np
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
# FILTER WAVELENGTH 200-500 NM
# =====================================
df_filtered = df[(df.iloc[:, 0] >= 200) & (df.iloc[:, 0] <= 500)]

file_path = "Temp/Data_Preprocessed.xlsx"

# Memeriksa apakah file ada sebelum mencoba menghapusnya
if os.path.exists(file_path):
    os.remove(file_path)
    print(f"File {file_path} berhasil dihapus.")
else:
    print(f"File {file_path} tidak ditemukan.")
    

filtered_file = "Temp/Data_Preprocessed.xlsx"
if os.path.exists(filtered_file):
    os.remove(filtered_file)

df_filtered.to_excel(filtered_file, index=False)
print("Data filtered (200-500 nm) disimpan")

# =====================================
# PERSIAPAN DATA UNTUK PLOT
# =====================================
df_long = df_filtered.melt(
    id_vars=df.columns[0],
    var_name="Sample",
    value_name="UV-Vis"
)
df_long.rename(columns={df.columns[0]: "Wavelength (nm)"}, inplace=True)

# MAPPING KELAS (Dilakukan di sini agar bisa dipakai di Global Plot)
sample_to_class = dict(zip(class_cols, labels))
df_long["Class"] = df_long["Sample"].map(sample_to_class)

# Definisikan warna agar konsisten
classes = df_long["Class"].unique()
colors = plt.cm.tab10(np.linspace(0, 1, len(classes)))

# =====================================
# SCATTER PLOT GLOBAL (200-500 NM) - BERWARNA
# =====================================
fig, ax = plt.subplots(figsize=(15, 9))

# Loop untuk memberi warna berbeda tiap kelas
for color, cls in zip(colors, classes):
    subset = df_long[df_long["Class"] == cls]
    ax.scatter(
        subset["Wavelength (nm)"],
        subset["UV-Vis"],
        color=color,
        label=cls,
        alpha=0.6,
        s=20
    )

ax.set_xlabel("Wavelength (nm)")
ax.set_ylabel("UV-Vis Absorbance")
ax.set_title("Global Scatter of Filtered Data (200-500 nm) by Class")
ax.legend()
ax.grid(True, linestyle="--", alpha=0.6)

plt.savefig("Temp/Scatter_Global_Filtered.png", bbox_inches="tight")
plt.show()
plt.close()

print("Plot Global selesai")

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
fig, ax = plt.subplots(figsize=(16, 10))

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
ax.set_title("Filtered Data (200-500 nm) with Confidence Ellipses per Class")
ax.legend()
ax.grid(True, linestyle='--', alpha=0.6)

plt.savefig("Temp/Scatter_with_Ellipses.png", bbox_inches='tight')
plt.show()
plt.close()

print("Semua plot selesai dan tampil dengan jelas!")