# Catatan Model 123450025

Jalur: RNN (`ModelGRU`) untuk klasifikasi biner per jendela: normal (`0`) dan anomali pompa (`1`).
Seluruh hasil di bawah dievaluasi pada data **validasi** (`ulangan` 3, 6, 17; 518 jendela; 48 kondisi). Data **uji** belum disentuh.

## Arsitektur Model

* Input: 2 kanal (`bus_mV`, `arus_mA`) dengan 400 titik waktu (2 s @ 200 Hz).
* Normalisasi: z-score per kanal menggunakan mean dan standar deviasi dari data latih saja.
* Downsampling: `avg_pool1d` (`kernel_size=4`, `stride=4`), 400 menjadi 100 titik waktu.
* RNN: GRU, 2 lapis, `hidden_size=64` (`dropout=0,2` antar-lapis bila `num_layers > 1`).
* Fully connected: `64 -> 32 -> 2` kelas (`ReLU`, `Dropout 0,2`).
* Jumlah parameter konfigurasi akhir (`both`, `h=64`, `l=2`): **40.162** parameter (ablation 1 kanal: **39.970** parameter).
* Loss & Optimizer: `CrossEntropyLoss`, `Adam` (`lr=0,001`, `weight_decay=0,0001`), `batch_size=64`, maks 60 epoch, *early stopping* `patience=10` berdasarkan validation loss.

## Alasan Pemilihan Optimizer dan Regularisasi

Adam dipilih karena menyesuaikan learning rate secara adaptif per parameter sehingga stabil untuk pelatihan GRU pada deret waktu. Regularisasi berupa dropout 0,2, weight decay 0,0001, dan early stopping (`patience=10` pada validation loss) digunakan untuk menahan overfitting pada 1.754 jendela latih.

## Penyetelan Hyperparameter (Seed 1, Validasi)

Penyetelan dilakukan pada `hidden_size` `{32, 64}` dan `num_layers` `{1, 2}` dengan 2 kanal (`--kanal both`, `--seed 1`):

| `hidden_size` | `num_layers` | Parameter | AUROC kondisi | AUROC jendela | F1 anomali | `val_acc` | `val_macro_f1` |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 | 1 | 4.578 | 0,9500 | 0,9416 | 0,8272 | 0,828185 | 0,828180 |
| 32 | 2 | 10.914 | 0,9583 | 0,9487 | 0,8356 | 0,839768 | 0,839667 |
| 64 | 1 | 15.202 | 0,9500 | 0,9464 | 0,8346 | 0,837838 | 0,837777 |
| **64** | **2** | **40.162** | **0,9583** | **0,9502** | **0,8454** | **0,847490** | **0,847462** |

## Ablation Study Kanal Masukan (3 Seed, Validasi)

Menggunakan arsitektur terpilih (`hidden_size=64`, `num_layers=2`) pada seed 1, 2, dan 3:

| Konfigurasi | Parameter | AUROC kondisi | AUROC jendela | F1 anomali | `val_acc` | `val_macro_f1` |
|---|---:|---:|---:|---:|---:|---:|
| **Kedua kanal (`--kanal both`)** | **40.162** | **0,956 ± 0,005** | **0,949 ± 0,001** | **0,840 ± 0,005** | **0,844 ± 0,003** | **0,844 ± 0,003** |
| Hanya tegangan rel (`--kanal bus`) | 39.970 | 0,836 ± 0,121 | 0,844 ± 0,101 | 0,836 ± 0,032 | 0,819 ± 0,050 | 0,816 ± 0,053 |
| Hanya arus kipas (`--kanal arus`) | 39.970 | 0,697 ± 0,029 | 0,698 ± 0,010 | 0,345 ± 0,122 | 0,577 ± 0,035 | 0,516 ± 0,067 |

Rincian per seed untuk ablation:
- `--kanal bus`:
  - Seed 1: AUROC kondisi 0,9750 | AUROC jendela 0,9611 | F1 anomali 0,8735 | `val_acc` 0,876448 | `val_macro_f1` 0,876382
  - Seed 2: AUROC kondisi 0,7500 | AUROC jendela 0,7865 | F1 anomali 0,8153 | `val_acc` 0,785714 | `val_macro_f1` 0,780068
  - Seed 3: AUROC kondisi 0,7833 | AUROC jendela 0,7847 | F1 anomali 0,8203 | `val_acc` 0,795367 | `val_macro_f1` 0,791335
- `--kanal arus`:
  - Seed 1: AUROC kondisi 0,7000 | AUROC jendela 0,7003 | F1 anomali 0,3989 | `val_acc` 0,592664 | `val_macro_f1` 0,545416
  - Seed 2: AUROC kondisi 0,6667 | AUROC jendela 0,7067 | F1 anomali 0,4309 | `val_acc` 0,602317 | `val_macro_f1` 0,562651
  - Seed 3: AUROC kondisi 0,7250 | AUROC jendela 0,6876 | F1 anomali 0,2053 | `val_acc` 0,536680 | `val_macro_f1` 0,439161

## Hasil Tiga Seed Konfigurasi Akhir

Perintah reproduksi: `python models/123450025/run.py --seed {1,2,3}` (dijalankan terakhir agar `results/123450025/metrics.json` menyimpan konfigurasi akhir).

| Seed | AUROC kondisi | AUROC jendela | F1 anomali | `val_acc` | `val_macro_f1` | Epoch berhenti |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0,9583 | 0,9502 | 0,8454 | 0,847490 | 0,847462 | 41 |
| 2 | 0,9500 | 0,9473 | 0,8392 | 0,841699 | 0,841661 | 32 |
| 3 | 0,9583 | 0,9485 | 0,8353 | 0,841699 | 0,841463 | 26 |
| **Rata-rata ± SD** | **0,956 ± 0,005** | **0,949 ± 0,001** | **0,840 ± 0,005** | **0,844 ± 0,003** | **0,844 ± 0,003** | — |

## Alasan Pemilihan Konfigurasi dan Makna Hasil Ablation

Konfigurasi `hidden_size=64` dan `num_layers=2` dengan dua kanal (`--kanal both`, 40.162 parameter) dipilih sebagai konfigurasi akhir karena mencatat skor terbaik di seluruh metrik validasi pada tahap penyetelan (`AUROC kondisi 0,9583`, `AUROC jendela 0,9502`, `F1 anomali 0,8454`, `val_acc 0,8475`) sekaligus menunjukkan konsistensi tinggi lintas tiga seed (`AUROC kondisi 0,956 ± 0,005`, `val_macro_f1 0,844 ± 0,003`). Hasil *ablation* menunjukkan bahwa tegangan rel (`bus_mV`) merupakan sinyal utama pendeteksi pompa (`AUROC kondisi 0,836 ± 0,121`) karena pompa menurunkan tegangan rel bersama 5 V, tetapi ketika digunakan sendirian hasilnya tidak stabil antar-seed (anjlok hingga 0,750 pada seed 2) akibat ambiguitas dengan penurunan tegangan dari beban lain seperti lampu; sementara kanal arus kipas (`arus_mA`) saja jauh lebih lemah (`AUROC kondisi 0,697 ± 0,029`, `F1 anomali 0,345 ± 0,122`) karena sensor hanya membaca arus kipas. Menggabungkan `bus_mV` dan `arus_mA` memberi model konteks beban kipas sehingga pemisahan anomali pompa jauh lebih akurat dan stabil di semua seed.
