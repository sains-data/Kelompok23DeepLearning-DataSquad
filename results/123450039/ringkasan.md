# Ringkasan hasil AE (validasi; uji belum disentuh)

| Konfigurasi | n seed | AUROC kondisi | AUROC jendela | F1 anomali | presisi | recall | alarm palsu (FP) | parameter | latensi (ms) | ONNX (KB) |
|---|---|---|---|---|---|---|---|---|---|---|
| ablation-kanal-arus | 3 | 0.622 ± 0.130 | 0.548 ± 0.102 | 0.249 ± 0.177 | 0.696 ± 0.098 | 0.163 ± 0.138 | 15.667 ± 10.693 | 13145 | 0.264 ± 0.031 | 53.8 |
| ablation-kanal-bus | 3 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.959 ± 0.011 | 0.921 ± 0.020 | 1.000 ± 0.000 | 21.667 ± 6.028 | 13145 | 0.263 ± 0.057 | 53.8 |
| ablation-skor-mse | 3 | 0.967 ± 0.000 | 0.948 ± 0.008 | 0.800 ± 0.034 | 0.863 ± 0.019 | 0.746 ± 0.046 | 29.667 ± 3.512 | 13370 | 0.274 ± 0.052 | 54.7 |
| ablation-tampilkan-level | 3 | 0.700 ± 0.123 | 0.751 ± 0.125 | 0.621 ± 0.142 | 0.940 ± 0.011 | 0.477 ± 0.161 | 8.000 ± 4.000 | 13370 | 0.259 ± 0.029 | 54.7 |
| ablation-tanpa-konteks | 3 | 0.658 ± 0.060 | 0.637 ± 0.065 | 0.679 ± 0.025 | 0.961 ± 0.008 | 0.526 ± 0.031 | 5.333 ± 1.155 | 13146 | 0.247 ± 0.024 | 53.8 |
| cari-laten16 | 3 | 0.986 ± 0.017 | 0.991 ± 0.011 | 0.937 ± 0.046 | 0.961 ± 0.019 | 0.916 ± 0.088 | 9.333 ± 5.033 | 15170 | 0.286 ± 0.016 | 61.7 |
| cari-laten4 | 3 | 0.986 ± 0.005 | 0.990 ± 0.007 | 0.934 ± 0.029 | 0.975 ± 0.010 | 0.896 ± 0.045 | 5.667 ± 2.082 | 12470 | 0.254 ± 0.030 | 51.2 |
| cari-laten8 | 3 | 0.992 ± 0.000 | 0.994 ± 0.004 | 0.957 ± 0.013 | 0.982 ± 0.003 | 0.934 ± 0.023 | 4.333 ± 0.577 | 13370 | 0.255 ± 0.024 | 54.7 |
| utama | 3 | 0.992 ± 0.000 | 0.994 ± 0.004 | 0.957 ± 0.013 | 0.982 ± 0.003 | 0.934 ± 0.023 | 4.333 ± 0.577 | 13370 | 0.287 ± 0.052 | 54.7 |

## AUROC per kondisi menurut keadaan kipas × lampu fisik

| Konfigurasi | Keadaan | AUROC kondisi |
|---|---|---|
| ablation-kanal-arus | kipas0_lampu0 | 0.481 ± 0.257 |
| ablation-kanal-arus | kipas0_lampu255 | 0.741 ± 0.064 |
| ablation-kanal-arus | kipas160_lampu0 | 0.278 ± 0.255 |
| ablation-kanal-arus | kipas160_lampu255 | 0.833 ± 0.167 |
| ablation-kanal-bus | kipas0_lampu0 | 1.000 ± 0.000 |
| ablation-kanal-bus | kipas0_lampu255 | 1.000 ± 0.000 |
| ablation-kanal-bus | kipas160_lampu0 | 1.000 ± 0.000 |
| ablation-kanal-bus | kipas160_lampu255 | 1.000 ± 0.000 |
| ablation-skor-mse | kipas0_lampu0 | 1.000 ± 0.000 |
| ablation-skor-mse | kipas0_lampu255 | 1.000 ± 0.000 |
| ablation-skor-mse | kipas160_lampu0 | 1.000 ± 0.000 |
| ablation-skor-mse | kipas160_lampu255 | 1.000 ± 0.000 |
| ablation-tampilkan-level | kipas0_lampu0 | 0.704 ± 0.513 |
| ablation-tampilkan-level | kipas0_lampu255 | 1.000 ± 0.000 |
| ablation-tampilkan-level | kipas160_lampu0 | 0.167 ± 0.000 |
| ablation-tampilkan-level | kipas160_lampu255 | 0.722 ± 0.096 |
| ablation-tanpa-konteks | kipas0_lampu0 | 0.296 ± 0.231 |
| ablation-tanpa-konteks | kipas0_lampu255 | 1.000 ± 0.000 |
| ablation-tanpa-konteks | kipas160_lampu0 | 0.000 ± 0.000 |
| ablation-tanpa-konteks | kipas160_lampu255 | 1.000 ± 0.000 |
| cari-laten16 | kipas0_lampu0 | 1.000 ± 0.000 |
| cari-laten16 | kipas0_lampu255 | 1.000 ± 0.000 |
| cari-laten16 | kipas160_lampu0 | 1.000 ± 0.000 |
| cari-laten16 | kipas160_lampu255 | 1.000 ± 0.000 |
| cari-laten4 | kipas0_lampu0 | 1.000 ± 0.000 |
| cari-laten4 | kipas0_lampu255 | 1.000 ± 0.000 |
| cari-laten4 | kipas160_lampu0 | 1.000 ± 0.000 |
| cari-laten4 | kipas160_lampu255 | 1.000 ± 0.000 |
| cari-laten8 | kipas0_lampu0 | 1.000 ± 0.000 |
| cari-laten8 | kipas0_lampu255 | 1.000 ± 0.000 |
| cari-laten8 | kipas160_lampu0 | 1.000 ± 0.000 |
| cari-laten8 | kipas160_lampu255 | 1.000 ± 0.000 |
| utama | kipas0_lampu0 | 1.000 ± 0.000 |
| utama | kipas0_lampu255 | 1.000 ± 0.000 |
| utama | kipas160_lampu0 | 1.000 ± 0.000 |
| utama | kipas160_lampu255 | 1.000 ± 0.000 |
