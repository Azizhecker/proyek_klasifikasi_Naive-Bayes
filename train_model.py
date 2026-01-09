import pandas as pd
import numpy as np
import json
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OrdinalEncoder
from sklearn.naive_bayes import CategoricalNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt
import joblib

print("--- Memulai Proses Training dan Evaluasi ---")

# --- 1. Memuat Data ---
try:
    df = pd.read_csv('DATA_KOTA_LINTANG_baru.csv')
    print("Data berhasil dimuat.")
except FileNotFoundError:
    print("Error: File 'DATA_KOTA_LINTANG_baru.csv' tidak ditemukan.")
    exit()

# --- 2. Pembersihan Data ---
df['PKH'] = df['PKH'].fillna(0)
df['BPNT'] = df['BPNT'].fillna(0)

# --- 3. Feature Engineering ---
df['STATUS_BANTUAN'] = np.where(
    (df['PKH'] == 1) | (df['BPNT'] == 1), 
    'YA', 
    'TIDAK'
)

# --- 4. Memilih Fitur (X) dan Target (y) ---
features = ['JENIS KELAMIN', 'PENDIDIKAN', 'PEKERJAAN', 'JUMLAH TANGGUNGAN']
target = 'STATUS_BANTUAN'

df.columns = df.columns.str.strip()
X = df[features]
y = df[target]

# --- 5. Encoding Fitur ---
# [PENTING] Menggunakan daftar kategori LENGKAP dari data Anda
kategori_pendidikan = [
    'SLTA/SEDERAJAT', 'AKADEMI/DIPLOMA III/SARAJANA MUDA', 'SLTP/SEDERAJAT',
    'TAMAT SD/SEDERAJAT', 'DIPLOMA IV/STRATA I', 'DIPLOMA I/II',
    'AKADEMI/DIPLOMA III/S. MUDA', 'TIDAK TAMAT SD/SEDERAJAT',
    'BELUM TAMAT SD/SEDERAJAT', 'TIDAK/BELUM SEKOLAH'
]
kategori_pekerjaan = [
    'MENGURUS RUMAH TANGGA', 'KARYAWAN HONORER', 'BURUH HARIAN LEPAS',
    'WIRASWASTA', 'BELUM/TIDAK BEKERJA', 'PETANI/PEKEBUN',
    'PEMBANTU RUMAH TANGGA', 'GURU', 'PEDAGANG', 'SOPIR', 'PELAJAR/MAHASISWA',
    'TENTARA NASIONAL INDONESIA (TNI)', 'KEPOLISIAN RI', 'PEGAWAI NEGERI SIPIL',
    'TRANSPORTASI', 'KARYAWAN SWASTA', 'PENSIUNAN', 'TUKANG KAYU',
    'KARYAWAN BUMN', 'TENTARA NASIONAL INDONESIA', 'BIDAN', 'MEKANIK',
    'PEGAWAI NEGERI SIPIL (PNS)', 'PERDAGANGAN'
]
kategori_tanggungan = [0, 1, 2, 3, 4, 5, 6, 7]
kategori_gender = ['PEREMPUAN', 'LAKI-LAKI'] # Sesuaikan urutan jika 'LAKI-LAKI' 'PEREMPUAN'

encoder = OrdinalEncoder(
    categories=[
        kategori_gender,
        kategori_pendidikan,
        kategori_pekerjaan,
        kategori_tanggungan
    ], 
    handle_unknown='use_encoded_value', 
    unknown_value=-1  # Sementara kita set -1 untuk dideteksi
)

X_encoded = encoder.fit_transform(X)

# KARENA CategoricalNB tidak boleh menerima negatif, kita ubah semua -1 menjadi 0
# Ini jauh lebih aman daripada menggunakan angka besar seperti 99
X_encoded[X_encoded == -1] = 0

print("Data berhasil di-encode.")

# [BAGIAN A] - EVALUASI MODEL (Permintaan Anda)
print("\n--- Memulai BAGIAN A: Evaluasi Model (Split 90/10) ---")

# --- 6. Membagi Data Latih (90%) dan Data Uji (10%) ---
X_train, X_test, y_train, y_test = train_test_split(
    X_encoded, 
    y, 
    test_size=0.1, # Sesuai permintaan Anda
    random_state=42, 
    stratify=y
)

n_categories_per_feature = [len(cats) for cats in encoder.categories_]

# --- 7. Membangun Model Evaluasi ---
model_eval = CategoricalNB(min_categories=n_categories_per_feature)
model_eval.fit(X_train, y_train)

# --- 8. Melakukan Prediksi pada Data Uji ---
y_pred = model_eval.predict(X_test)

# --- 9. Evaluasi Kinerja Model ---
accuracy = accuracy_score(y_test, y_pred)
report_dict = classification_report(y_test, y_pred, target_names=['TIDAK', 'YA'], output_dict=True)
cm = confusion_matrix(y_test, y_pred)

print(f"Akurasi Model Evaluasi: {accuracy * 100:.2f}%")
print("Laporan Klasifikasi:")
print(classification_report(y_test, y_pred, target_names=['TIDAK', 'YA']))

# --- 10. Menyimpan Hasil Evaluasi ---
# a. Menyimpan metrik ke JSON
metrics_to_save = {
    'accuracy': f"{accuracy * 100:.2f}%",
    'report': report_dict
}
with open('evaluasi_metrics.json', 'w') as f:
    json.dump(metrics_to_save, f, indent=4)
print("File 'evaluasi_metrics.json' berhasil disimpan.")

# b. Menyimpan Confusion Matrix ke folder 'static'
# Pastikan folder 'static' sudah ada
if not os.path.exists('static'):
    os.makedirs('static')

plt.figure(figsize=(8, 6))
sns.heatmap(
    cm, 
    annot=True, 
    fmt='d', 
    cmap='Blues', 
    xticklabels=model_eval.classes_, 
    yticklabels=model_eval.classes_
)
plt.title('Confusion Matrix Hasil Prediksi (Data Uji 10%)')
plt.ylabel('Label Aktual (Sebenarnya)')
plt.xlabel('Label Prediksi (Hasil Model)')

save_path = "static/confusion_matrix_baru.png"
plt.savefig(save_path)
print(f"Visualisasi Confusion Matrix disimpan sebagai '{save_path}'")


# [BAGIAN B] - TRAINING MODEL DEPLOYMENT (Untuk Website)
print("\n--- Memulai BAGIAN B: Training Model Deployment (100% Data) ---")

# Kita gunakan X_encoded (semua data) dan y (semua data)
model_deployment = CategoricalNB(min_categories=n_categories_per_feature)
model_deployment.fit(X_encoded, y)

# Menyimpan Model dan Encoder untuk website
joblib.dump(model_deployment, 'model.joblib')
joblib.dump(encoder, 'encoder.joblib')

print("Model 'model.joblib' dan 'encoder.joblib' untuk deployment berhasil disimpan.")
print("\n--- Analisis Selesai ---")