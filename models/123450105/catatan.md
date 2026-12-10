# Catatan Eksperimen Transformer Encoder

**NIM:** 123450105  
**Nama:** Arielva Simon Siahaan  
**Jalur:** TRF (Transformer Encoder)  
**Jenis Pembelajaran:** Supervised Learning  
**Dataset:** Data Primer Meja Tim 23  
**Klasifikasi:** Normal (0) dan Anomali (1)

## 1. Arsitektur Model

Model menggunakan Transformer Encoder untuk mengklasifikasikan jendela sinyal konsumsi daya.

Spesifikasi arsitektur:

- Input: 2 kanal × 400 sampel.
- Patch: 20 patch.
- Ukuran setiap patch: 20 sampel × 2 kanal.
- Dimensi setiap patch: 40 fitur.
- Patch embedding: Linear 40 → 64.
- Positional embedding: 20 posisi.
- Transformer Encoder: 2 layer.
- Multi-head attention: 4 head.
- Feed-forward dimension: 128.
- Pooling: Global Average Pooling (Mean Pooling).
- Output: 2 kelas (normal dan anomali).
- Jumlah parameter model dua kanal: 71.106.

## 2. Preprocessing

Normalisasi dilakukan menggunakan rata-rata dan standar deviasi data training saja.

Data validasi dan data uji menggunakan parameter normalisasi yang sama dengan data training untuk menghindari data leakage.

## 3. Optimizer dan Regularisasi

Konfigurasi optimizer:

- Optimizer: AdamW.
- Learning rate awal: 0.0003.
- Learning rate alternatif untuk tuning: 0.001.
- Weight decay: 0.0001.
- Loss function: Weighted Cross Entropy.

Regularisasi:

- Dropout: 0.15.
- Gradient clipping dengan maksimum norm 1.0.
- Early stopping dengan patience 15.
- ReduceLROnPlateau untuk penyesuaian learning rate.

## 4. Konfigurasi Training

Konfigurasi dasar training:

- Epoch maksimum: 100.
- Batch size: 64.
- Seed eksperimen: 1, 2, dan 3.
- Perangkat: CPU laptop.
- Checkpoint terbaik dipilih berdasarkan validation loss terendah.

## 5. Alasan Pemilihan Arsitektur

Transformer Encoder dipilih karena mekanisme self-attention memungkinkan model mempelajari hubungan antarbagian sinyal dalam satu jendela waktu.

Pembagian sinyal menjadi patch membantu model mempelajari pola temporal secara lebih terstruktur.

AdamW dipilih karena menggunakan weight decay yang terpisah dari mekanisme pembaruan parameter.

Dropout dan early stopping digunakan untuk mengurangi risiko overfitting.

## 6. Eksperimen Awal

Hasil evaluasi validasi dari tiga eksperimen menggunakan seed berbeda pada konfigurasi awal:

| Metrik | Seed 1 | Seed 2 | Seed 3 |
|---|---:|---:|---:|
| Best Epoch | 8 | 11 | 11 |
| Best Validation Loss | 0.309822 | 0.316178 | 0.316527 |
| AUROC | 0.947804 | 0.956101 | 0.951027 |
| Validation Accuracy | 0.835907 | 0.855212 | 0.851351 |
| Validation Macro F1 | 0.835804 | 0.854926 | 0.850670 |
| Train Loss Akhir | 0.057204 | 0.056478 | 0.060587 |

### 6.1. Rata-rata Hasil Tiga Seed

| Metrik | Rata-rata |
|---|---:|
| Best Validation Loss | 0.314176 |
| Validation Accuracy | 0.847490 |
| Validation Macro F1 | 0.847133 |
| Validation AUROC | 0.951644 |
| Train Loss Akhir | 0.058090 |

Seed 2 memperoleh hasil terbaik berdasarkan Validation Accuracy, Macro F1, dan AUROC. Sementara itu, Seed 1 menghasilkan Best Validation Loss terendah sebesar 0.309822.

## 7. Eksperimen Tuning Learning Rate

Tuning learning rate dilakukan untuk membandingkan dua nilai learning rate, yaitu 0.0003 dan 0.001. Kedua eksperimen menggunakan seed 1 dengan konfigurasi training lainnya tetap sama.

### 7.1. Konfigurasi Eksperimen

| Parameter | Eksperimen 1 | Eksperimen 2 |
|---|---:|---:|
| Seed | 1 | 1 |
| Learning Rate | 0.0003 | 0.001 |
| Epoch Maksimum | 100 | 100 |
| Batch Size | 64 | 64 |
| Optimizer | AdamW | AdamW |

Perintah yang digunakan:

**Eksperimen 1:**

```bash
python models/123450105/run.py --seed 1 --lr 3e-4
```

**Eksperimen 2:**

```bash
python models/123450105/run.py --seed 1 --lr 1e-3
```

### 7.2. Hasil Tuning

| Metrik | LR 0.0003 | LR 0.001 |
|---|---:|---:|
| Best Epoch | 8 | 8 |
| Validation Accuracy | 0.835907 | 0.862934 |
| Validation Macro F1 | 0.835804 | 0.862848 |
| Validation AUROC | 0.9478 | 0.9582 |
| Durasi Training (detik) | 51.25 | 40.91 |

### 7.3. Analisis Hasil Tuning

Berdasarkan hasil eksperimen, learning rate 0.001 menghasilkan performa validasi yang lebih tinggi dibandingkan learning rate 0.0003.

Pada learning rate 0.001, Validation Accuracy mencapai 0.862934 dan Validation Macro F1 mencapai 0.862848. Nilai AUROC juga meningkat dari 0.9478 menjadi 0.9582.

Selain itu, eksperimen dengan learning rate 0.001 memiliki durasi training 40.91 detik, lebih singkat dibandingkan eksperimen dengan learning rate 0.0003 yang membutuhkan waktu 51.25 detik.

Dengan demikian, learning rate 0.001 dipilih sebagai konfigurasi terbaik berdasarkan hasil tuning.

## 8. Ablation Study

Ablation study dilakukan untuk mengevaluasi kontribusi masing-masing kanal input, yaitu kanal bus dan kanal arus, terhadap performa model Transformer Encoder.

Pengujian dilakukan menggunakan learning rate 0.001 dengan tiga seed berbeda untuk setiap kanal. Pada eksperimen kanal bus dan kanal arus, model hanya menerima satu kanal input dengan bentuk data training (1754, 1, 400) dan data validasi (518, 1, 400).

### 8.1. Konfigurasi Eksperimen

| Parameter | Nilai |
|---|---|
| Model | Transformer Encoder |
| Learning Rate | 0.001 |
| Optimizer | AdamW |
| Epoch Maksimum | 100 |
| Batch Size | 64 |
| Kanal Input | Bus atau Arus |
| Seed | 1, 2, dan 3 |

### 8.2. Hasil Ablation Study

| Kanal | Seed | AUROC | Validation Accuracy | Validation Macro F1 |
|---|---:|---:|---:|---:|
| Bus | 1 | 0.9641 | 0.901544 | 0.901541 |
| Bus | 2 | 0.9400 | 0.810811 | 0.810800 |
| Bus | 3 | 0.9632 | 0.897683 | 0.896760 |
| Arus | 1 | 0.7231 | 0.644788 | 0.612275 |
| Arus | 2 | 0.7299 | 0.627413 | 0.615548 |
| Arus | 3 | 0.7194 | 0.602317 | 0.518613 |

### 8.3. Rata-rata ± Simpangan Baku

| Metrik | Bus | Arus |
|---|---:|---:|
| AUROC | 0.955767 ± 0.013662 | 0.724133 ± 0.005326 |
| Validation Accuracy | 0.870013 ± 0.051306 | 0.624839 ± 0.021352 |
| Validation Macro F1 | 0.869700 ± 0.051065 | 0.582145 ± 0.055045 |

Simpangan baku dihitung menggunakan simpangan baku sampel dari tiga seed.

### 8.4. Analisis Ablation Study

Hasil ablation study menunjukkan bahwa kanal bus menghasilkan performa lebih tinggi dibandingkan kanal arus pada seluruh metrik yang dievaluasi. Kanal bus memperoleh rata-rata AUROC sebesar 0.955767 dan Macro F1 sebesar 0.869700, sedangkan kanal arus memperoleh rata-rata AUROC sebesar 0.724133 dan Macro F1 sebesar 0.582145. Hasil tersebut menunjukkan bahwa kanal bus memberikan informasi yang lebih efektif untuk membedakan kelas normal dan anomali pada dataset yang digunakan. Oleh karena itu, pemilihan konfigurasi dua kanal tetap didasarkan pada hasil tuning dan evaluasi konfigurasi gabungan, sedangkan hasil ablation memperlihatkan bahwa kontribusi kanal bus lebih dominan dibandingkan kanal arus.

## 9. Eksperimen Konfigurasi Akhir

Eksperimen konfigurasi akhir dilakukan menggunakan konfigurasi hasil tuning dengan seluruh kanal input, yaitu kanal bus dan kanal arus.

Pengujian dilakukan menggunakan tiga seed berbeda untuk mengevaluasi konsistensi performa model.

### 9.1. Konfigurasi Model

| Parameter | Nilai |
|---|---|
| Model | Transformer Encoder |
| Kanal Input | Both (Bus + Arus) |
| Learning Rate | 0.001 |
| Optimizer | AdamW |
| Weight Decay | 0.0001 |
| Epoch Maksimum | 100 |
| Batch Size | 64 |
| Seed | 1, 2, dan 3 |

Perintah yang digunakan:

```bash
python models/123450105/run.py --seed 1 --lr 1e-3
python models/123450105/run.py --seed 2 --lr 1e-3
python models/123450105/run.py --seed 3 --lr 1e-3
```

### 9.2. Hasil Eksperimen

| Metrik | Seed 1 | Seed 2 | Seed 3 |
|---|---:|---:|---:|
| Best Epoch | 8 | 7 | 5 |
| AUROC | 0.9582 | 0.9569 | 0.9436 |
| Validation Accuracy | 0.862934 | 0.859073 | 0.843629 |
| Validation Macro F1 | 0.862848 | 0.858985 | 0.843624 |

### 9.3. Rata-rata ± Simpangan Baku

| Metrik | Rata-rata ± Simpangan Baku |
|---|---:|
| AUROC | 0.952900 ± 0.008080 |
| Validation Accuracy | 0.855212 ± 0.010215 |
| Validation Macro F1 | 0.855152 ± 0.010169 |

Hasil menunjukkan bahwa model dengan konfigurasi akhir memperoleh rata-rata AUROC sebesar 0.952900, Validation Accuracy sebesar 0.855212, dan Validation Macro F1 sebesar 0.855152 dari tiga seed eksperimen.

## 10. Hasil Evaluasi Final Sebelumnya

Evaluasi final yang telah dilakukan sebelumnya menggunakan perintah:

```bash
python models/123450105/run.py --seed 3 --final
```

Hasil evaluasi menggunakan evaluator resmi dosen:

| Metrik | Validasi | Test |
|---|---:|---:|
| Accuracy | 0.851351 | 0.886422 |
| Macro F1 | 0.850670 | 0.885484 |
| AUROC | 0.951027 | - |

Informasi tambahan evaluasi:

- Best Epoch: 11.
- Durasi training: 45.61 detik.
- Jumlah data validasi: 518.
- Jumlah data test: 1.171.
- Perangkat: CPU laptop.
- Model: TRF (Transformer Encoder).

Test Accuracy sebesar 0.886422 menunjukkan bahwa model memperoleh akurasi sekitar 88.64% pada data uji. Sementara itu, Test Macro F1 sebesar 0.885484 menunjukkan keseimbangan performa klasifikasi pada kedua kelas.

## 11. File Hasil

Seluruh hasil eksperimen disimpan pada folder:

```text
results/123450105/
```

File yang dihasilkan:

- `pred_val.npy`: Prediksi kelas untuk data validasi, berukuran 518.
- `prob_val.npy`: Probabilitas prediksi untuk data validasi, berukuran 518.
- `pred_test.npy`: Prediksi kelas untuk data test, berukuran 1.171.
- `metrics.json`: Hasil evaluasi resmi dosen.
- `tambahan_seed1.json`: Informasi tambahan eksperimen seed 1.
- `tambahan_seed2.json`: Informasi tambahan eksperimen seed 2.
- `tambahan_seed3.json`: Informasi tambahan eksperimen seed 3.

Prediksi data uji dibuat ketika argumen `--final` digunakan.

Seluruh file prediksi telah diperiksa dan berhasil dibaca menggunakan NumPy dengan bentuk array:

- `pred_val.npy`: (518,)
- `prob_val.npy`: (518,)
- `pred_test.npy`: (1171,)

**Catatan:** File `metrics.json` akan diperbarui setiap kali eksperimen dijalankan. Oleh karena itu, hasil evaluasi setiap eksperimen perlu dicatat sebelum menjalankan eksperimen berikutnya.

## 12. Kesimpulan

Model Transformer Encoder berhasil dilatih dan dievaluasi menggunakan tiga seed eksperimen, yaitu seed 1, seed 2, dan seed 3.

Berdasarkan eksperimen awal, rata-rata Validation Accuracy mencapai 84.75%, Validation Macro F1 mencapai 84.71%, dan Validation AUROC mencapai 95.16%.

Pada eksperimen tuning learning rate menggunakan seed 1, learning rate 0.001 menghasilkan performa lebih tinggi dibandingkan learning rate 0.0003. Learning rate 0.001 memperoleh Validation Accuracy sebesar 86.29%, Validation Macro F1 sebesar 86.28%, dan AUROC sebesar 0.9582.

Hasil ablation study menunjukkan bahwa kanal bus menghasilkan performa lebih tinggi dibandingkan kanal arus. Kanal bus memperoleh rata-rata AUROC sebesar 0.955767 dan Macro F1 sebesar 0.869700, sedangkan kanal arus memperoleh rata-rata AUROC sebesar 0.724133 dan Macro F1 sebesar 0.582145.

Pada konfigurasi akhir dengan dua kanal input, model memperoleh rata-rata AUROC sebesar 0.952900 ± 0.008080, Validation Accuracy sebesar 0.855212 ± 0.010215, dan Validation Macro F1 sebesar 0.855152 ± 0.010169 dari tiga seed.

Hasil eksperimen menunjukkan bahwa Transformer Encoder mampu melakukan klasifikasi antara kondisi normal dan anomali pada data sinyal konsumsi daya dengan performa yang baik.