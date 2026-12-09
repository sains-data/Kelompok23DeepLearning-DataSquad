# Catatan Model CNN 1D
NIM: 123450017

## 1. Alasan Pemilihan Optimizer

Model CNN 1D menggunakan optimizer Adam dengan learning rate sebesar 0.001. Adam dipilih karena mengadaptasi learning rate berdasarkan estimasi momen pertama dan kedua gradien, sehingga proses optimasi dapat berlangsung secara adaptif.

Optimizer ini digunakan untuk memperbarui bobot pada setiap iterasi pelatihan dengan meminimalkan nilai Cross Entropy Loss.

## 2. Regularisasi

Regularisasi yang digunakan dalam model meliputi:

- Dropout sebesar 0.2 pada bagian classifier untuk mengurangi risiko overfitting.
- Weight decay sebesar 0.0001 pada optimizer Adam untuk memberikan penalti terhadap bobot yang terlalu besar.
- Early stopping dengan patience 8 berdasarkan validation loss.
- Batch Normalization pada setiap blok konvolusi untuk membantu menstabilkan proses pelatihan.

## 3. Penyetelan & Konfigurasi Hyperparameter

Pada Sprint 2 dilakukan penyetelan sistematis pada *learning rate* (`1e-3` dan `3e-3`) serta jumlah filter dasar (`16` dan `32`) menggunakan `seed 1` dan kanal penuh (`both`):

| Learning Rate | Filter Dasar | Jumlah Parameter | Validation AUROC | Validation Macro F1 | Validation Accuracy | Epoch Terbaik |
|---|---|---:|---:|---:|---:|---:|
| **`1e-3` (0.001)** | **`16`** | **9,394** | **0.9874** | **0.926360** | **0.926641** | **26** |
| `3e-3` (0.003) | `16` | 9,394 | 0.9842 | 0.906835 | 0.907336 | 12 |
| `1e-3` (0.001) | `32` | 36,194 | 0.9877 | 0.922554 | 0.922780 | 26 |
| `3e-3` (0.003) | `32` | 36,194 | 0.9844 | 0.908694 | 0.909266 | 17 |

Konfigurasi akhir yang dipilih untuk pelatihan utama:

| Hyperparameter | Nilai |
|---|---:|
| Optimizer | Adam |
| Learning rate | 0.001 |
| Filter dasar | 16 (16 → 32 → 64) |
| Weight decay | 0.0001 |
| Batch size | 64 |
| Dropout | 0.2 |
| Maximum epoch | 50 |
| Patience | 8 |
| Seed | 1, 2, 3 |

## 4. Ablation Study

Ablation study dilakukan pada konfigurasi terpilih (`lr = 0.001`, `filter = 16`) dengan menjalankan 3 seed (`1`, `2`, `3`) pada masing-masing kanal masukan secara terpisah: hanya tegangan rel (`bus`) dan hanya arus kipas (`arus`), lalu dibandingkan dengan kanal lengkap (`both`).

### Rincian Hasil per Seed

| Konfigurasi Kanal | Seed | Jumlah Parameter | Validation AUROC | Validation Macro F1 | Validation Accuracy | Epoch Terbaik |
|---|---|---:|---:|---:|---:|---:|
| `both` (Tegangan Rel + Arus Kipas) | 1 | 9,394 | 0.9874 | 0.926360 | 0.926641 | 26 |
| `both` (Tegangan Rel + Arus Kipas) | 2 | 9,394 | 0.9818 | 0.905108 | 0.905405 | 21 |
| `both` (Tegangan Rel + Arus Kipas) | 3 | 9,394 | 0.9864 | 0.920350 | 0.920849 | 46 |
| `bus` (Hanya Tegangan Rel) | 1 | 9,282 | 0.9841 | 0.934044 | 0.934363 | 23 |
| `bus` (Hanya Tegangan Rel) | 2 | 9,282 | 0.9868 | 0.924031 | 0.924710 | 22 |
| `bus` (Hanya Tegangan Rel) | 3 | 9,282 | 0.9826 | 0.927927 | 0.928571 | 29 |
| `arus` (Hanya Arus Kipas) | 1 | 9,282 | 0.7649 | 0.538904 | 0.604247 | 30 |
| `arus` (Hanya Arus Kipas) | 2 | 9,282 | 0.7552 | 0.530164 | 0.588803 | 31 |
| `arus` (Hanya Arus Kipas) | 3 | 9,282 | 0.6538 | 0.505126 | 0.567568 | 4 |

### Ringkasan Ablation (Rata-rata ± Simpangan Baku 3 Seed)

| Konfigurasi Kanal | AUROC (Mean ± SD) | Macro F1 (Mean ± SD) | Accuracy (Mean ± SD) |
|---|---:|---:|---:|
| **`both` (Konfigurasi Akhir)** | **0.9852 ± 0.0030** | **0.9173 ± 0.0110** | **0.9176 ± 0.0110** |
| **`bus` (Hanya Tegangan Rel)** | 0.9845 ± 0.0021 | 0.9287 ± 0.0050 | 0.9292 ± 0.0049 |
| **`arus` (Hanya Arus Kipas)** | 0.7246 ± 0.0615 | 0.5247 ± 0.0175 | 0.5869 ± 0.0184 |

## 5. Hasil Eksperimen Konfigurasi Akhir (3 Seed)

Eksperimen konfigurasi akhir (`kanal = both`, `lr = 0.001`, `filter = 16`) telah dijalankan pada seed 1, 2, dan 3 dengan rata-rata performa sebagai berikut:

| Metrik | Seed 1 | Seed 2 | Seed 3 | Rata-rata ± Simpangan Baku |
|---|---:|---:|---:|---:|
| Validation Accuracy | 0.926641 | 0.905405 | 0.920849 | 0.917632 ± 0.010982 |
| Validation Macro F1 | 0.926360 | 0.905108 | 0.920350 | 0.917273 ± 0.010955 |
| Validation AUROC | 0.987400 | 0.981800 | 0.986400 | 0.985200 ± 0.002987 |
| Epoch terbaik | 26 | 21 | 46 | 31.0 ± 13.2 |
| Durasi training (detik) | 30.06 | 22.98 | 33.40 | 28.81 ± 5.32 |
| Jumlah parameter | 9,394 | 9,394 | 9,394 | 9,394 |

Eksperimen menggunakan data training sebanyak 1.754 observasi dan validation sebanyak 518 observasi.

## 6. Arsitektur Model & Jumlah Parameter

Model menggunakan CNN 1D dengan tiga blok konvolusi:

1. Conv1D dengan 16 filter dan kernel size 7 (input 2 kanal pada konfigurasi akhir, atau 1 kanal pada ablation).
2. Conv1D dengan 32 filter dan kernel size 5.
3. Conv1D dengan 64 filter dan kernel size 3.

Setiap blok menggunakan Batch Normalization dan ReLU. Max Pooling digunakan pada dua blok pertama, sedangkan Adaptive Average Pooling digunakan untuk merangkum fitur sebelum klasifikasi. Bagian classifier menggunakan Flatten, Dropout (0.2), dan Linear Layer dengan dua output kelas, yaitu normal dan anomali.

Total parameter model adalah **9.394 parameter** untuk konfigurasi dua kanal (`both`) dan **9.282 parameter** untuk konfigurasi satu kanal (`bus` atau `arus`).

## 7. Alasan Pemilihan Konfigurasi & Makna Hasil Ablation

Konfigurasi akhir dengan *learning rate* `1e-3` dan jumlah filter dasar `16` dipilih karena memberikan keseimbangan terbaik antara akurasi klasifikasi, efisiensi komputasi, dan stabilitas pelatihan—mencapai Validation Macro F1 tertinggi (`0.926360`) serta AUROC `0.9874` dengan jumlah parameter yang ringkas (`9.394` parameter, hampir empat kali lebih kecil dibandingkan varian filter `32` yang memiliki `36.194` parameter), sedangkan `lr = 3e-3` cenderung terlalu agresif sehingga performa validasinya menurun. Dari hasil *ablation study*, terlihat bahwa **tegangan rel (`bus`) merupakan sinyal utama pendeteksi anomali** dengan AUROC `0.9845 ± 0.0021`, sementara penggunaan **arus kipas (`arus`) saja menyebabkan penurunan performa yang tajam** ke AUROC `0.7246 ± 0.0615` dan Macro F1 `0.5247 ± 0.0175` karena sinyal arus kipas tunggal tidak cukup menangkap seluruh pola gangguan sistem. Ketika kedua kanal digabungkan (`both`), model mencatat rata-rata **AUROC tertinggi (`0.9852 ± 0.0030`)**, yang menunjukkan bahwa kanal arus kipas tetap berkontribusi sebagai informasi pelengkap untuk mempertajam pemisahan probabilitas antara kondisi normal dan anomali.

## 8. Catatan Evaluasi

Evaluasi dilakukan menggunakan evaluator resmi Tim 23 melalui `src.common.evaluate`.

Data test belum digunakan. Seluruh hasil yang dilaporkan pada dokumen ini merupakan hasil evaluasi validation untuk seed 1, 2, dan 3.