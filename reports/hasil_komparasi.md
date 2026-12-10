# Hasil komparasi (dibangkitkan `python run_all.py`)

Data sesi `sesi-20261113-124856`. Validasi = ulangan 3, 6, 17 (518 jendela). Uji (ulangan 1, 2, 7, 10, 14, 15, 19) belum disentuh.

| Jalur | Folder | Lihat anomali saat latih? | seed | AUROC per kondisi | AUROC per jendela | F1 anomali | val_acc | val_macro_f1 | durasi (s) |
|---|---|---|---|---|---|---|---|---|---|
| AE anomali (Feby) | `123450039` | tidak | 1,2,3 | 0.992 ± 0.000 | 0.994 ± 0.003 | 0.957 ± 0.013 | 0.959 ± 0.012 | 0.959 ± 0.012 | 16 |
| Isolation Forest | `non-dl` | tidak | 1,2,3 | 0.931 ± 0.005 | 0.989 ± 0.000 | 0.944 ± 0.005 | 0.942 ± 0.005 | 0.942 ± 0.005 | 2 |
| CNN 1-D (Nayla) | `123450017` | ya | 1,2,3 | 0.992 ± 0.000 | 0.985 ± 0.003 | 0.913 ± 0.011 | 0.918 ± 0.011 | 0.918 ± 0.011 | 22 |
| RNN GRU (Daffa) | `123450025` | ya | 1,2,3 | 0.950 ± 0.014 | 0.945 ± 0.007 | 0.827 ± 0.022 | 0.817 ± 0.049 | 0.813 ± 0.055 | 74 |
| Transformer (Arielva) | `123450105` | ya | 1,2,3 | 0.961 ± 0.010 | 0.953 ± 0.008 | 0.855 ± 0.013 | 0.856 ± 0.015 | 0.856 ± 0.015 | 31 |
| Baseline starter | `baseline` | ya | 2026 | — | — | — | 0.571 | 0.570 | 0 |

Cara membaca:
- Metrik utama: AUROC per kondisi (skor kondisi = skor jendela tertinggi dalam kondisi 30 s).
- Bandingkan dalam kelompok yang sama. AE dan Isolation Forest tidak pernah melihat pompa menyala saat latih (sesuai tujuan kasus); CNN/RNN/Transformer dilatih terawasi sebagai pembanding, jadi angkanya lebih tinggi karena sudah melihat contoh anomali yang sama.
- val_acc / val_macro_f1 dari penilai starter (`metrics.json`) memakai prediksi 0/1 pada ambang tiap jalur.
- Bila lebih dari satu seed: rata-rata ± simpangan baku (konfigurasi akhir Sprint 2: seed 1, 2, 3).
