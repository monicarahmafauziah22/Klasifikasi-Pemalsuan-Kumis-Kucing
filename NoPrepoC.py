import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder
from scipy.signal import savgol_filter  # Tambahkan import ini
import os
import shutil

# ===============================
# Kosongkan folder Temp
# ===============================
folder_path = "/content/Temp"

if os.path.exists(folder_path):
    for filename in os.listdir(folder_path):
        file_path = os.path.join(folder_path, filename)
        try:
            if os.path.isfile(file_path) or os.path.islink(file_path):
                os.remove(file_path)
            elif os.path.isdir(file_path):
                shutil.rmtree(file_path)
        except Exception as e:
            print(f"Gagal menghapus {file_path}. Error: {e}")
    print(f"Folder '{folder_path}' dikosongkan.")
else:
    os.makedirs(folder_path)
    print(f"Folder '{folder_path}' dibuat.")

# ===============================
# Load data Excel
# ===============================

file_path = "/content/Data/Data_EditHead.xlsx"
df = pd.read_excel(file_path)

# Ambil wavelength & data spektrum
wavelength = df.iloc[1:, 0].reset_index(drop=True)
sample_names = df.columns[1:]

data_only = df.iloc[1:, 1:].astype(float).reset_index(drop=True)

# ===============================
# Buat label berdasarkan prefix kolom
# ===============================
labels = []

for col in sample_names:
    if col.startswith("KB50%"): labels.append("KB50%")
    elif col.startswith("KB25%"): labels.append("KB25%")
    elif col.startswith("KB5%"): labels.append("KB5%")
    elif col.startswith("KT50%"): labels.append("KT50%")
    elif col.startswith("KT25%"): labels.append("KT25%")
    elif col.startswith("KT5%"): labels.append("KT5%")
    elif col.startswith("KK"): labels.append("KK")
    elif col.startswith("B"): labels.append("B")
    elif col.startswith("T"): labels.append("T")
    else: labels.append("Unknown")

labels = np.array(labels)

# Encode label numerik (kalau mau dipakai ML)
le = LabelEncoder()
y = le.fit_transform(labels)
class_names = le.classes_

# ===============================
# Gabungkan kembali ke struktur baru
# ===============================
data_df = pd.DataFrame(data_only, columns=sample_names)

final_df = pd.concat([wavelength, data_df], axis=1)

# ===============================
# Simpan hasil restrukturisasi
# ===============================
output_path = "/content/Temp/Data_Preprocessed.xlsx"
final_df.to_excel(output_path, index=False)

# Simpan label juga (opsional tapi rapi)
label_df = pd.DataFrame({
    "Sample": sample_names,
    "Label_String": labels,
    "Label_Encoded": y
})




# ===============================
# Plot sebelum preprocessing
# ===============================
plt.figure(figsize=(12, 6))
unique_classes = np.unique(labels)
colors = plt.cm.tab20.colors

for i, col in enumerate(data_only.columns):
    class_label = labels[i]
    color_idx = list(unique_classes).index(class_label) % len(colors)
    plt.plot(wavelength, data_only[col], color=colors[color_idx], alpha=0.5, label=class_label)

handles, lbls = plt.gca().get_legend_handles_labels()
by_label = dict(zip(lbls, handles))
plt.legend(by_label.values(), by_label.keys(), title="Kelas", bbox_to_anchor=(1.05, 1), loc='upper left')
plt.xlabel("Wavelength (nm)")
plt.ylabel("UV-Vis")
plt.title("UV-Vis Original")
plt.grid(True)
plt.tight_layout()
plt.savefig("Temp/UVVis_Original.png", dpi=300)
plt.show()

print("Restrukturisasi selesai:")
print(f"- Data spektrum: {output_path}")
print(f"- Label: Temp/Labels.xlsx")
print("Class names:", class_names)




# =====================================
# SCATTER + ELLIPSE
# =====================================
file_path2 = "/content/Temp/Data_Preprocessed.xlsx"
df2 = pd.read_excel(file_path)

df_long = df2.melt(
    id_vars=df.columns[0],
    var_name="Sample",
    value_name="UV-Vis"
)

df_long.rename(columns={df2.columns[0]: "Wavelength (nm)"}, inplace=True)

class_cols = df2.columns[1:]

from matplotlib.patches import Ellipse
import matplotlib.transforms as transforms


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
ax.set_title("Elips Kelas Setelah preprocessing")
ax.legend()
ax.grid(True, linestyle='--', alpha=0.6)

plt.savefig("/content/Temp/Elips_Kelas.png", bbox_inches='tight')
plt.show()
plt.close()

print("Semua plot selesai dan tampil dengan jelas!")


