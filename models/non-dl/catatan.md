# Catatan Eksperimen Isolation Forest

**NIM:** 123450105  
**Nama:** Arielva Simon Siahaan  
**Jalur:** Non-DL (Isolation Forest)  
**Jenis Pembelajaran:** Unsupervised Anomaly Detection  
**Dataset:** Data Primer Meja Tim 23  
**Klasifikasi:** Normal (0) dan Anomali (1)

## 1. Arsitektur Model

Model menggunakan Isolation Forest sebagai pembanding non-Deep Learning untuk mendeteksi anomali pada sinyal konsumsi daya.

Spesifikasi model:

- Algoritma: Isolation Forest.
- Input awal: 2 kanal × 400 sampel.
- Kanal: `bus_mV` dan `arus_mA`.
- Jumlah fitur hasil ekstraksi: 23 fitur.
- Fitur setiap kanal: mean, standar deviasi, minimum, maksimum, rentang, median, kuartil 25%, kuartil 75%, interquartile range, root mean square (RMS), dan rata-rata perubahan absolut antar-sampel.
- Fitur tambahan: korelasi antara kanal tegangan dan arus.
- Jumlah estimator: 300 pohon.
- Max samples: `auto`.
- Contamination: `auto`.
- Random state: 2026.
- Parallel processing: `n_jobs=-1`.

## 2. Preprocessing dan Ekstraksi Fitur

Setiap jendela sinyal memiliki bentuk `[2, 400]`, yang terdiri dari dua kanal dengan masing-masing 400 sampel.

Sinyal mentah diubah menjadi fitur statistik agar pola konsumsi daya dapat direpresentasikan dalam bentuk numerik yang lebih ringkas.

Fitur yang diekstraksi dari masing-masing kanal:

- Mean.
- Standar deviasi.
- Minimum dan maksimum.
- Rentang nilai.
- Median.
- Kuartil 25% dan 75%.
- Interquartile range.
- Root Mean Square (RMS).
- Rata-rata nilai absolut perubahan antar-sampel.

Selain itu, ditambahkan satu fitur korelasi antara tegangan dan arus.

Total fitur yang digunakan adalah 23 fitur untuk setiap jendela.

Tidak dilakukan normalisasi tambahan pada fitur.

## 3. Konfigurasi Training

- Algoritma: Isolation Forest.
- Jumlah estimator: 300.
- Max samples: `auto`.
- Contamination: `auto`.
- Random state: 2026.
- Perangkat: CPU laptop.
- Data training: 1.754 jendela.
- Data validasi: 518 jendela.
- Data test: 1.171 jendela.

Model dilatih hanya menggunakan sampel kelas normal (label 0) dari data training. Sampel anomali tidak digunakan dalam proses fitting model.

## 4. Penentuan Threshold

Isolation Forest menghasilkan anomaly score berdasarkan nilai negatif dari `decision_function`.

Semakin tinggi skor, semakin besar indikasi bahwa sampel merupakan anomali.

Threshold ditentukan menggunakan validation set melalui pencarian nilai yang menghasilkan F1-score terbaik.

Prediksi kelas dilakukan menggunakan aturan:

- Skor lebih besar atau sama dengan threshold: anomali (1).
- Skor lebih kecil dari threshold: normal (0).

Data test tidak digunakan untuk menentukan threshold.

Threshold akhir yang diperoleh adalah **-0.051065**.

## 5. Hasil Eksperimen Validasi

Hasil evaluasi validasi:

| Metrik | Hasil |
|---|---:|
| Validation AUROC | 0.657535 |
| Validation F1 | 0.661017 |
| Threshold | -0.051065 |
| Jumlah data training | 1.754 |
| Jumlah data validasi | 518 |
| Jumlah data test | 1.171 |

Hasil tersebut menunjukkan kemampuan awal Isolation Forest dalam membedakan kondisi normal dan anomali pada data primer meja.

## 6. Hasil Evaluasi Final

Evaluasi final dilakukan menggunakan perintah:

`python models/non-dl/run.py --final`

Threshold yang telah ditentukan berdasarkan validation set digunakan kembali untuk menghasilkan prediksi pada data test.

Hasil evaluasi:

| Metrik | Validasi | Test |
|---|---:|---:|
| AUROC | 0.657535 | 0.751889 |
| F1-score | 0.661017 | 0.628811 |
| Accuracy | - | 0.469684 |

Informasi tambahan:

- Random state: 2026.
- Threshold: -0.051065.
- Jumlah data validasi: 518.
- Jumlah data test: 1.171.
- Perangkat: CPU laptop.

Test AUROC sebesar 0.751889 menunjukkan kemampuan model dalam membedakan sampel normal dan anomali berdasarkan anomaly score. Test F1-score sebesar 0.628811 menunjukkan performa klasifikasi pada threshold yang ditentukan dari validation set.

## 7. File Hasil

Implementasi model disimpan pada:

`models/non-dl/`

File:
- `run.py`: Implementasi Isolation Forest dan ekstraksi fitur.
- `catatan.md`: Dokumentasi eksperimen.

Hasil eksperimen disimpan pada:

`results/baseline/`

File:
- `metrics.json`: Metrik evaluasi model.
- `pred_val.npy`: Prediksi kelas data validasi.
- `score_val.npy`: Anomaly score data validasi.
- `pred_test.npy`: Prediksi kelas data test.
- `score_test.npy`: Anomaly score data test.

Prediksi data test dan metrik evaluasi final dihasilkan ketika argumen `--final` digunakan.

## 8. Kesimpulan

Isolation Forest berhasil diimplementasikan sebagai model pembanding non-Deep Learning untuk tugas deteksi anomali pada data primer meja Tim 23.

Model menggunakan 23 fitur hasil ekstraksi statistik dari dua kanal sinyal, yaitu tegangan dan arus kipas.

Pelatihan dilakukan hanya menggunakan sampel normal pada data training, sedangkan validation set digunakan untuk menentukan threshold berdasarkan F1-score terbaik.

Pada evaluasi validasi, model memperoleh AUROC sebesar 0.657535 dan F1-score sebesar 0.661017.

Pada evaluasi final menggunakan data test, model memperoleh AUROC sebesar 0.751889, F1-score sebesar 0.628811, dan Accuracy sebesar 0.469684.

Hasil tersebut digunakan sebagai baseline pembanding bagi model Deep Learning, khususnya Transformer Encoder, dengan menggunakan pembagian data uji yang sama.

Seluruh hasil evaluasi final tersimpan pada `results/baseline/metrics.json`.
## Sprint 2: ablation dan tiga seed (tugas #23)

Dikerjakan Feby (123450039) karena tugas #23 belum ada penanggung jawab. Validasi (ulangan 3, 6, 17), 3 seed,
data Sprint 1 apa adanya, data uji belum disentuh. Angka mentah: `results/non-dl/<konfigurasi>/seed*/tambahan.json`.

**Perbaikan dari saran pembimbing (fitur level `bus_mV`)**: di Sprint 1 satu forest melihat semua keadaan kipas ×
lampu sekaligus, jadi "pompa nyala, lampu mati" punya level tegangan mirip "normal, lampu nyala" dan lolos (AUROC per
keadaan 0,17–0,22). Sprint 2 melatih **satu forest per keadaan** (keadaan diketahui pengendali, sama dengan konteks AE),
hanya pada jendela normal latih keadaan itu, lalu skornya dibakukan per keadaan dan diberi satu ambang p95.

| Konfigurasi | AUROC kondisi | AUROC jendela | F1 anomali | alarm palsu (val, dari 267) |
|---|---|---|---|---|
| **Akhir**: per keadaan, fitur tegangan rel saja (11 fitur) | **0,931 ± 0,005** | 0,989 ± 0,000 | **0,944 ± 0,005** | 30,0 |
| A1 per keadaan, fitur 2 kanal (23 fitur) | 0,856 ± 0,013 | 0,934 ± 0,008 | 0,880 ± 0,021 | 51,7 |
| A2 satu forest untuk semua keadaan (tegangan saja) | 0,678 ± 0,029 | 0,745 ± 0,018 | 0,623 ± 0,010 | 41,3 |
| A3 per keadaan, fitur arus kipas saja | 0,525 ± 0,008 | 0,613 ± 0,001 | 0,532 ± 0,002 | 51,0 |
| Sprint 1: satu forest, 2 kanal | 0,581 ± 0,010 | 0,650 ± 0,010 | 0,449 ± 0,008 | — |

- **Pemisahan per keadaan** adalah perbaikan terbesar (A2 → akhir: 0,678 → 0,931). Per keadaan, konfigurasi akhir
  1,000 di keempat keadaan; sisa kesalahan datang dari skor antar-keadaan yang belum sebanding sempurna.
- **Fitur arus kipas merugikan Isolation Forest** (A1): fitur yang tidak membawa informasi pompa ikut dipakai untuk
  mengisolasi titik, sehingga menambah derau. Konfigurasi akhir dipilih dari tabel ini (validasi), jadi angkanya sedikit
  optimistis; angka yang tidak bias adalah evaluasi uji sekali.
- **Banding adil dengan AE** (data, ambang p95 normal latih, dan konteks keadaan yang sama): AE 0,992 vs Isolation
  Forest 0,931 AUROC kondisi; F1 0,957 vs 0,944; alarm palsu 4 vs 30. AE lebih baik terutama di alarm palsu, Isolation
  Forest jauh lebih ringan (tanpa pelatihan berulang, < 2 s per run).
