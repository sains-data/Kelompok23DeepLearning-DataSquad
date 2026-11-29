# Perbandingan keputusan tim dengan kunci Sprint 1 dosen

Kunci Sprint 1 (`t23-anomali-daya-s1`, dirilis lewat DSWorkbench) dipakai sebagai **pembanding**, bukan disalin: kode
tim tetap kode tim, dan tabel ini mencatat di mana keputusan kita sama, berbeda, dan mengapa. Angka tim dari
`reports/hasil_komparasi.md` (validasi, 3 seed); angka kunci dari README kunci (validasi, seed 1).

## Keputusan protokol

| Butir | Tim 23 | Kunci | Catatan |
|---|---|---|---|
| Sesi data | `sesi-20261113-124856`, 160/160 | sama | |
| Masukan | `bus_mV` + `arus_mA` (INA219 kipas), `[2, 400]` | sama | kanal pompa/total tidak terpasang |
| Jendela | 2 s, geser 1 s, detik pertama dibuang, celah > 50 ms ditolak | sama | sah 3.443 (kunci 3.423) karena aturan tepi jendela sedikit beda |
| Kondisi dikeluarkan | 12, 32, 46, 86, 136, 153 (aktuator ≠ label) | 6 kondisi, alasan sama | |
| Lampu terbalik | dikoreksi saat dibaca (`lampu_fisik`), `label.csv` tidak diubah | sama | |
| Satuan pemisahan | ulangan, `split.indeks` seed 2026 | sama | |
| Ulangan uji | 1, 2, 7, 10, 14, 15, 19 | sama | |
| Ulangan validasi | 3, 6, 17 | 4, 11, 13 | porsi validasi kedua kita 0,23 dari 13 sisa; kunci memakai porsi lain. Angka validasi tim dan kunci **tidak bisa dibandingkan langsung** |
| AE dilatih pada | hanya jendela normal latih | sama | |
| Ambang | persentil 95 skor normal latih | sama | Isolation Forest kita semula memakai F1 terbaik di validasi; diperbaiki mengikuti aturan ini |
| Metrik utama | AUROC per kondisi (+ per jendela, F1 anomali) | sama | dihitung seragam di `run_all.py` |
| Baseline starter | `src.common.baseline` (starter menulis `baseline_mlp`, tidak ada) | perbaikan sama | |
| Bukti mutu data | `src/protokol/mutu.py` → `reports/mutu-data.md` | `src/protokol/mutu.py` → `reports/mutu-data.md` | angka tegangan rel per kombinasi identik (5060 … 4582 mV) |
| Tes protokol | `tests/test_protokol.py` | `tests/test_t23.py` | kunci juga punya tes label acak; kandidat untuk Sprint 2 |

## Keputusan model

| Butir | Tim 23 | Kunci | Alasan kita |
|---|---|---|---|
| Konteks keadaan kipas & lampu untuk AE | **sudah di Sprint 1** (konfigurasi utama) | diusulkan untuk Sprint 2 | ablation menunjukkan AE tanpa konteks terbalik saat kipas & lampu mati; konteks memperbaikinya |
| Ablation per kanal | sudah (hanya `bus_mV`, hanya `arus_mA`) | diusulkan untuk Sprint 2 | kedua kanal saling melengkapi |
| Fitur Isolation Forest | 11 statistik per kanal + korelasi tegangan-arus | statistik + 8 pita FFT | sama-sama lemah; FFT tidak menolong kunci (0,583) |
| Jalur terawasi | CNN, GRU, Transformer milik anggota | contoh-cnn/rnn/trf | |

## Hasil (validasi; jangan dibandingkan per angka karena ulangan validasi berbeda)

| Jalur | Tim 23 AUROC kondisi (3 seed) | Kunci AUROC kondisi (seed 1) |
|---|---|---|
| AE anomali (jalur utama) | 0,722 ± 0,076 (dengan konteks) | 0,743 (tanpa konteks) |
| Isolation Forest | 0,581 ± 0,010 | 0,583 |
| CNN 1-D | 0,992 ± 0,000 | 0,993 |
| RNN (GRU) | 0,950 ± 0,008 | 1,000 |
| Transformer | 0,958 ± 0,017 | 0,979 |

Yang sama di kedua repo: (1) jalur terawasi hampir sempurna karena sudah melihat pompa menyala saat latih; (2) AE dan
Isolation Forest jauh di bawahnya; (3) kegagalan AE terpusat di satu-dua keadaan kipas × lampu karena lampu menurunkan
tegangan rel sebesar pompa. Bedanya, di kunci AE gagal saat **kipas & lampu mati** (tanpa konteks); di tim, setelah konteks
ditambahkan, keadaan itu menjadi 1,0 tetapi kegagalan bergeser ke **kipas menyala & lampu mati** (0,17–0,22). Ini menjadi
pertanyaan Sprint 2: apakah skor dari kanal tegangan saja atau normalisasi per keadaan menyelesaikannya.

## Yang belum ada di tim dibanding kunci (backlog Sprint 2)

- Matriks kebingungan per jalur di `reports/kesalahan.md`.
- Tes "label acak tidak lebih baik dari tebakan" (cek kebocoran fitur).
- Kolom jumlah parameter dan latensi untuk semua jalur di tabel komparasi (baru AE yang mencatat ONNX + latensi).
