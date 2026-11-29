# Hasil komparasi (dibangkitkan `python run_all.py`)

Data sesi `sesi-20261113-124856`. Validasi = ulangan 3, 6, 17 (518 jendela). Uji (ulangan 1, 2, 7, 10, 14, 15, 19) belum disentuh.

| Jalur | Folder | Lihat anomali saat latih? | seed | AUROC per kondisi | AUROC per jendela | F1 anomali | val_acc | val_macro_f1 | durasi (s) |
|---|---|---|---|---|---|---|---|---|---|
| AE anomali (Feby) | `123450039` | tidak | 1,2,3 | 0.722 ± 0.076 | 0.751 ± 0.071 | 0.475 ± 0.056 | 0.633 ± 0.027 | 0.596 ± 0.036 | 12 |
| Isolation Forest | `non-dl` | tidak | 1,2,3 | 0.581 ± 0.010 | 0.650 ± 0.010 | 0.449 ± 0.008 | 0.593 ± 0.008 | 0.563 ± 0.008 | 1 |
| CNN 1-D (Nayla) | `123450017` | ya | 1,2,3 | 0.992 ± 0.000 | 0.985 ± 0.003 | 0.912 ± 0.011 | 0.917 ± 0.012 | 0.917 ± 0.012 | 17 |
| RNN GRU (Daffa) | `123450025` | ya | 1,2,3 | 0.950 ± 0.008 | 0.944 ± 0.006 | 0.850 ± 0.022 | 0.851 ± 0.014 | 0.850 ± 0.014 | 87 |
| Transformer (Arielva) | `123450105` | ya | 1,2,3 | 0.958 ± 0.017 | 0.952 ± 0.004 | 0.840 ± 0.008 | 0.847 ± 0.010 | 0.847 ± 0.010 | 29 |
| Baseline starter | `baseline` | ya | 2026 | — | — | — | 0.571 | 0.570 | 0 |

Cara membaca:
- Metrik utama: AUROC per kondisi (skor kondisi = skor jendela tertinggi dalam kondisi 30 s).
- Bandingkan dalam kelompok yang sama. AE dan Isolation Forest tidak pernah melihat pompa menyala saat latih (sesuai tujuan kasus); CNN/RNN/Transformer dilatih terawasi sebagai pembanding, jadi angkanya lebih tinggi karena sudah melihat contoh anomali yang sama.
- val_acc / val_macro_f1 dari penilai starter (`metrics.json`) memakai prediksi 0/1 pada ambang tiap jalur.
- Bila lebih dari satu seed: rata-rata ± simpangan baku. Seed 1 saja cukup untuk DoD Sprint 1.
