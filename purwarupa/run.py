
import json
import time
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort

# =====================================================
# 1. LOKASI PROYEK
# =====================================================

AKAR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AKAR))

from src.protokol import data

MODEL = AKAR / "results" / "123450039" / "_model.onnx"
# tambahan.json di folder utama = run konfigurasi akhir yang sama dengan _model.onnx
# (keduanya ditulis oleh: python models/123450039/run.py --seed 1)
TAMBAHAN = AKAR / "results" / "123450039" / "tambahan.json"

# =====================================================
# 2. MEMERIKSA FILE MODEL DAN HASIL PELATIHAN
# =====================================================

if not MODEL.exists():
    raise FileNotFoundError(f"Model ONNX tidak ditemukan: {MODEL}")

if not TAMBAHAN.exists():
    raise FileNotFoundError(f"File tambahan.json tidak ditemukan: {TAMBAHAN}")

with open(TAMBAHAN, "r", encoding="utf-8") as f:
    informasi = json.load(f)

AMBANG = float(informasi["ambang"])

# Praproses AE Sprint 2 (dicatat oleh models/123450039/run.py)
if "praproses" not in informasi:
    raise RuntimeError("tambahan.json belum memuat 'praproses'; jalankan ulang models/123450039/run.py --seed 1")
PRAPROSES = informasi["praproses"]
BAKU = {int(k): v for k, v in PRAPROSES["pembakuan_keadaan"].items()}

# =====================================================
# 3. MEMUAT DATA DAN PEMBAGIAN DATA
# =====================================================

j = data.jendela()

ulangan_latih, ulangan_val, _ = data.ulangan_split()

idx_latih = np.flatnonzero(
    np.isin(j["ulangan"], ulangan_latih)
)

idx_val = np.flatnonzero(
    np.isin(j["ulangan"], ulangan_val)
)

# =====================================================
# 4. NORMALISASI DATA
# =====================================================

# Menggunakan data normal dari bagian pelatihan
idx_normal = idx_latih[j["y"][idx_latih] == 0]

kanal = PRAPROSES["kanal"]
mu = np.array(PRAPROSES["mu"])          # rerata/simpangan dari data normal latih (sama dengan saat melatih)
sd = np.array(PRAPROSES["sd"])

# Mengambil data validasi
X = j["X"][idx_val]
kipas = j["kipas"][idx_val]
lampu = j["lampu_fisik"][idx_val]

# Normalisasi sinyal
Z = (X[:, kanal] - mu[None, :, None]) / sd[None, :, None]

# Menambahkan informasi kipas
k = np.broadcast_to(
    (kipas > 0).astype(np.float32)[:, None, None],
    (len(idx_val), 1, 400)
)

# Menambahkan informasi lampu
l = np.broadcast_to(
    (lampu > 0).astype(np.float32)[:, None, None],
    (len(idx_val), 1, 400)
)

# Target rekonstruksi = sinyal lengkap. Masukan model (AE Sprint 2) = sinyal dikurangi rerata tiap
# jendela (level disembunyikan) + konteks kipas dan lampu fisik.
TARGET = Z.astype(np.float32)
if PRAPROSES["sembunyi_level"]:
    Z = Z - Z.mean(axis=2, keepdims=True)
Z = np.concatenate([Z, k, l], axis=1).astype(np.float32)

# Keadaan kipas x lampu untuk pembakuan skor: 2*(kipas>0) + (lampu_fisik>0)
KEADAAN = (kipas > 0).astype(int) * 2 + (lampu > 0).astype(int)

# =====================================================
# 5. MEMILIH 5 CONTOH DATA VALIDASI
# =====================================================

y_val = j["y"][idx_val]

# Contoh dari keadaan berbeda supaya pengaruh kipas/lampu terlihat
normal = np.array([np.flatnonzero((y_val == 0) & (KEADAAN == k))[0] for k in (0, 1, 3)])
anomali = np.array([np.flatnonzero((y_val == 1) & (KEADAAN == k))[0] for k in (0, 2)])

if len(normal) < 3 or len(anomali) < 2:
    raise RuntimeError(
        "Jumlah contoh validasi normal/anomali tidak mencukupi."
    )

pilihan = np.concatenate([normal, anomali])

# =====================================================
# 6. MEMUAT MODEL ONNX
# =====================================================

session = ort.InferenceSession(
    str(MODEL),
    providers=["CPUExecutionProvider"]
)

nama_input = session.get_inputs()[0].name
nama_output = session.get_outputs()[0].name

# =====================================================
# 7. MENAMPILKAN INFORMASI PROTOTIPE
# =====================================================

ukuran_model = MODEL.stat().st_size / 1024

print("=" * 75)
print("PROTOTIPE DETEKSI ANOMALI KONSUMSI DAYA")
print("MODEL AUTOENCODER - ONNX RUNTIME")
print("=" * 75)

print(f"Ambang anomali : {AMBANG:.6f}")
print(f"Ukuran model   : {ukuran_model:.2f} KB")
print(f"Jumlah contoh  : {len(pilihan)}")

print("-" * 75)

print(
    f"{'Kondisi':<9}{'Kipas':<7}{'Lampu':<7}"
    f"{'Label':<12}"
    f"{'Skor':<15}"
    f"{'Keputusan':<12}"
)

print("-" * 75)

# =====================================================
# 8. INFERENSI DAN PENGUKURAN LATENSI
# =====================================================

latensi_semua = []

for posisi in pilihan:

    x = Z[posisi:posisi + 1]

    # Warm-up model
    for _ in range(5):
        session.run(
            [nama_output],
            {nama_input: x}
        )

    # Mengukur waktu inferensi sebanyak 50 kali
    mulai = time.perf_counter()

    for _ in range(50):
        rekonstruksi = session.run(
            [nama_output],
            {nama_input: x}
        )[0]

    selesai = time.perf_counter()

    latensi = (selesai - mulai) / 50 * 1000
    latensi_semua.append(latensi)

    # Skor = log galat rekonstruksi terhadap sinyal LENGKAP, dibakukan per keadaan kipas x lampu
    mse = float(np.mean((rekonstruksi - TARGET[posisi:posisi + 1]) ** 2))
    m, s_k = BAKU[int(KEADAAN[posisi])]
    skor = (np.log(mse + 1e-12) - m) / s_k if PRAPROSES["skor"] == "z-keadaan" else mse

    # Label sebenarnya
    label = (
        "Anomali"
        if y_val[posisi] == 1
        else "Normal"
    )

    # Keputusan model
    keputusan = (
        "ALARM"
        if skor > AMBANG
        else "Normal"
    )

    nomor = int(j["no"][idx_val[posisi]])

    print(
        f"{nomor:<9}{int(kipas[posisi]):<7}{'nyala' if lampu[posisi] else 'mati':<7}"
        f"{label:<12}"
        f"{skor:<15.6f}"
        f"{keputusan:<12}"
    )

# =====================================================
# 9. RINGKASAN HASIL
# =====================================================

rata_latensi = float(np.mean(latensi_semua))

print("-" * 75)
print(f"Rata-rata latensi : {rata_latensi:.3f} ms")
print(f"Ukuran ONNX       : {ukuran_model:.2f} KB")
print("Sumber data       : Validasi")
print("Data uji          : Tidak digunakan")
print("=" * 75)
