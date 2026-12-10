# Catatan model 123450039 — Feby Angelina, jalur Autoencoder (ae, jalur utama)

> **Sprint 2 (8 Des): konfigurasi akhir berubah.** Lihat bagian "Sprint 2" di akhir berkas. Bagian di bawahnya
> adalah catatan Sprint 1 (hasilnya kini di `results/123450039/sprint1/`).

Hasil di bawah adalah data **validasi** (ulangan 3, 6, 17; 518 jendela). Data uji (ulangan 1, 2, 7, 10, 14, 15, 19)
belum disentuh dan baru dievaluasi sekali di sprint terakhir. Angka mentah: `results/123450039/*/seed*/`,
ringkasan: `results/123450039/ringkasan.md` (`python models/123450039/ringkas.py`).

## Masukan dan arsitektur
- Masukan: jendela 2 s `[2, 400]` = tegangan rel `bus_mV` + arus kipas `arus_mA` dari INA219 kipas
  (kanal total/pompa tidak terpasang; pompa terlihat tidak langsung dari turunnya tegangan rel).
- Konfigurasi utama menambah 2 kanal **konteks** bernilai tetap: keadaan kipas dan keadaan lampu fisik
  (diketahui pengendali dari perintahnya sendiri). Keadaan pompa **tidak** pernah dimasukkan.
- AE konvolusi 1-D: encoder 400 → 200 → 100 → 50 langkah, laten 8 kanal × 50; decoder ConvTranspose kembali ke 400.
  13.370 parameter, ONNX 54,7 KB, latensi ±0,17 ms per jendela di CPU laptop.
- Dilatih **hanya** pada jendela normal latih (pompa = 0; 899 jendela). Skor anomali = MSE rekonstruksi kanal sinyal.
- Ambang = persentil 95 skor jendela normal latih (dipilih tanpa melihat contoh anomali, validasi, atau uji).

## Alasan optimizer
Adam (lr 1e-3): laju belajar adaptif per parameter membuat AE kecil konvergen stabil dalam 40 epoch tanpa jadwal
laju belajar. SGD perlu penyetelan lr dan momentum tambahan; belum diperlukan untuk Sprint 1.

## Regularisasi
- Weight decay 1e-4 (L2) pada Adam.
- Dropout 0,1 pada dua lapis pertama encoder.
- Bottleneck sempit (8 kanal) agar AE tidak sekadar menyalin masukan.
- Epoch tetap 40 (tidak memilih epoch dengan label validasi).

## Pencarian hyperparameter
Sprint 1 belum melakukan pencarian hyperparameter (lr, ukuran laten, epoch, dropout memakai nilai awal di atas).
Rencana Sprint 2: grid kecil lr {1e-3, 3e-3} × laten {4, 8, 16} × dropout {0, 0,1}, dipilih dengan AUROC kondisi validasi.

## Ablation (3 seed, validasi)

| Konfigurasi | AUROC kondisi | AUROC jendela | F1 anomali | val_acc | alarm palsu (dari 267 jendela normal) |
|---|---|---|---|---|---|
| **utama: 2 kanal + konteks** | **0,742 ± 0,038** | 0,749 ± 0,038 | 0,512 ± 0,110 | 0,656 ± 0,055 | 22,3 ± 1,5 |
| 2 kanal tanpa konteks | 0,625 ± 0,008 | 0,644 ± 0,010 | 0,467 ± 0,038 | 0,622 ± 0,004 | 31,0 ± 10,4 |
| hanya `bus_mV`, tanpa konteks | 0,331 ± 0,021 | 0,368 ± 0,019 | 0,000 | 0,430 ± 0,004 | 44,3 ± 2,1 |
| hanya `arus_mA`, tanpa konteks | 0,431 ± 0,027 | 0,390 ± 0,014 | 0,000 | 0,453 ± 0,002 | 32,3 ± 1,2 |

AUROC kondisi menurut keadaan (konfigurasi utama vs tanpa konteks):

| Keadaan | utama | tanpa konteks |
|---|---|---|
| kipas mati, lampu mati | 1,000 ± 0,000 | 0,000 ± 0,000 |
| kipas mati, lampu menyala | 1,000 ± 0,000 | 1,000 ± 0,000 |
| kipas menyala, lampu mati | 0,222 ± 0,096 | 0,111 ± 0,096 |
| kipas menyala, lampu menyala | 0,778 ± 0,192 | 0,722 ± 0,096 |

Pembacaan:
- Tanpa konteks, AE **terbalik** (AUROC 0) saat kipas & lampu mati: pompa menurunkan tegangan rel sebesar lampu
  menyala (±140–180 mV), sehingga "pompa + lampu mati" mirip "normal + lampu menyala", pola normal yang sudah dikenal.
  Memberi tahu keadaan lampu/kipas memperbaiki keadaan itu menjadi 1,0. Inilah alasan konteks dipilih sebagai konfigurasi utama.
- Satu kanal saja (bus atau arus) di bawah acak: kedua kanal saling melengkapi.
- Masih gagal saat kipas menyala + lampu mati (0,22). Dugaan (belum diuji): MSE didominasi riak arus kipas; saat pompa
  menyala arus kipas sedikit turun (±156 → ±142 mA) sehingga galatnya justru mengecil. Uji di Sprint 2: normalisasi per
  keadaan, atau skor dari kanal tegangan saja dengan konteks.

## Hasil 3 seed konfigurasi akhir (Sprint 1)
Seed 1 / 2 / 3: AUROC kondisi 0,708 / 0,783 / 0,733; F1 anomali 0,446 / 0,638 / 0,450.
Ambang berbeda cukup jauh antar-seed (0,58 / 0,13 / 0,58), tanda skor belum stabil; dibahas di Sprint 2.
Perintah reproduksi: `for s in 1 2 3; do python models/123450039/run.py --seed $s; done`.

## Reproduksi lewat `run_all.py` dari klon bersih (29 Nov, integrasi Sprint 1)
`python run_all.py --seeds 1 2 3` dijalankan di CPU Linux 2 inti (bukan laptop), sehingga `results/123450039/utama/seed*/`
dan `results/123450039/metrics.json` kini berisi run itu (tercatat di kolom `perangkat`). Angka tabel di atas adalah run
laptop (Mac) 28 Nov; folder ablation dan `ringkasan.md` masih dari run laptop.

| Run | seed 1 / 2 / 3 AUROC kondisi | rata-rata ± sb | F1 anomali | kipas menyala + lampu mati |
|---|---|---|---|---|
| laptop, 28 Nov | 0,708 / 0,783 / 0,733 | 0,742 ± 0,038 | 0,512 ± 0,110 | 0,222 ± 0,096 |
| run_all Linux, 29 Nov | 0,642 / 0,733 / 0,792 | 0,722 ± 0,076 | 0,475 ± 0,056 | 0,167 ± 0,000 |

Seed sama, platform berbeda (urutan operasi floating point CPU/BLAS), jadi bobot akhir sedikit berbeda. Dua run di
Linux memberi angka identik, jadi tiap platform deterministik. Selisih rata-rata 0,02 jauh di dalam sebaran antar-seed
(sb 0,04–0,08); seed 1 di Linux gagal di keadaan kipas & lampu mati (0,11), sisanya sama polanya. Pelajaran untuk Sprint 2:
laporkan perangkat bersama angka, dan pakai lebih dari 3 seed bila sebarannya sebesar ini.

## Sprint 2: penyempurnaan, ablation, tiga seed (tugas #22)

Semua angka validasi (ulangan 3, 6, 17; 48 kondisi, 518 jendela), 3 seed, CPU Linux 2 inti. Data uji belum disentuh.
Ringkasan lengkap: `results/123450039/ringkasan.md`.

### Diagnosis Sprint 1
AE Sprint 1 gagal di keadaan tertentu (AUROC per keadaan 0,11–0,22) dengan sebaran antar-seed besar. Di dalam satu
keadaan kipas × lampu, jendela pompa menyala justru tersusun ulang **lebih baik** daripada jendela normal. Penyebabnya:
model melihat level tegangan di masukan dan cukup menyalinnya ke keluaran, sehingga turunnya tegangan 106–168 mV karena
pompa tidak menambah galat. Membakukan skor per keadaan saja tidak menolong (seed 1: 0,558 vs 0,642), karena
pembakuan tidak mengubah urutan skor di dalam satu keadaan.

### Perubahan
1. **Level disembunyikan dari masukan.** Masukan = bentuk gelombang tiap kanal dikurangi reratanya sendiri + keadaan
   kipas/lampu fisik; target rekonstruksi = sinyal lengkap. Model harus menebak level dari keadaan kipas/lampu, jadi
   tegangan yang turun karena pompa menjadi galat. Ini AE bersyarat dengan masukan yang sebagian ditutup (mirip
   denoising/masked AE). Keadaan pompa tetap tidak pernah masuk; latih tetap hanya pada jendela normal.
2. **Skor z-keadaan.** log-MSE dibakukan dengan rerata/simpangan skor normal latih di keadaan yang sama, supaya skor
   antar-keadaan sebanding dan satu ambang (persentil 95 normal latih) berlaku untuk semua keadaan.

### Pencarian hyperparameter (laten = kanal bottleneck; lr 1e-3, 40 epoch, dropout 0,1 tetap)
| laten | parameter | AUROC kondisi (z-keadaan) | AUROC kondisi (MSE) | F1 anomali |
|---|---|---|---|---|
| 4 | 12.470 | 0,986 ± 0,005 | 0,953 ± 0,017 | 0,934 ± 0,029 |
| **8** | 13.370 | **0,992 ± 0,000** | 0,967 ± 0,000 | **0,957 ± 0,013** |
| 16 | 15.170 | 0,986 ± 0,017 | 0,972 ± 0,024 | 0,937 ± 0,046 |

Dipilih laten 8: AUROC tertinggi dan paling stabil antar-seed. Catatan jujur: pemilihan memakai validasi dan seed yang
sama dengan yang dilaporkan, jadi angka validasi sedikit optimistis; angka yang tidak bias adalah evaluasi uji sekali.

### Konfigurasi akhir dan ablation (3 seed)
| Konfigurasi | AUROC kondisi | AUROC jendela | F1 anomali | presisi | recall | alarm palsu (val) |
|---|---|---|---|---|---|---|
| **Akhir**: level disembunyikan + konteks + z-keadaan, 2 kanal | **0,992 ± 0,000** | 0,994 ± 0,004 | **0,957 ± 0,013** | 0,982 | 0,934 | 4,3 |
| A1 skor MSE mentah | 0,967 ± 0,000 | 0,948 ± 0,008 | 0,800 ± 0,034 | 0,863 | 0,746 | 29,7 |
| A2 level ikut masuk (masukan Sprint 1) | 0,700 ± 0,123 | 0,751 ± 0,125 | 0,621 ± 0,142 | 0,940 | 0,477 | 8,0 |
| A3 tanpa konteks kipas/lampu | 0,658 ± 0,060 | 0,637 ± 0,065 | 0,679 ± 0,025 | 0,961 | 0,526 | 5,3 |
| A4 hanya tegangan rel (`bus_mV`) | 1,000 ± 0,000 | 1,000 ± 0,000 | 0,959 ± 0,011 | 0,921 | 1,000 | 21,7 |
| A5 hanya arus kipas (`arus_mA`) | 0,622 ± 0,130 | 0,548 ± 0,102 | 0,249 ± 0,177 | 0,696 | 0,163 | 15,7 |

Per keadaan kipas × lampu, konfigurasi akhir 1,000 di keempat keadaan (Sprint 1: 0,17–1,0).

Yang ditunjukkan ablation:
- **A2 dan A3 membuktikan mekanismenya.** Begitu level terlihat lagi (A2) atau model tidak tahu keadaan kipas/lampu
  sehingga tidak bisa menebak level (A3), AUROC jatuh ke 0,66–0,70. Peningkatan datang dari "tebak level dari konteks",
  bukan dari kapasitas model.
- **A1**: skor z-keadaan menaikkan AUROC 0,967 → 0,992 dan memangkas alarm palsu 30 → 4 per 267 jendela normal, karena
  galat normal tiap keadaan berbeda besarnya dan satu ambang MSE mentah tidak cocok untuk semuanya.
- **A4/A5**: informasi pompa hampir seluruhnya ada di tegangan rel. Tegangan saja memberi AUROC 1,000, tetapi alarm
  palsunya 5× lebih banyak (presisi 0,921 vs 0,982). Konfigurasi akhir tetap 2 kanal karena sudah dipilih sebelum
  ablation, dan alarm palsu yang lebih sedikit penting untuk purwarupa. Arus kipas sendirian hampir tidak berguna.

### Ukuran dan kecepatan (konfigurasi akhir)
13.370 parameter, ONNX 54,7 KB, latensi 0,144 ms per jendela 2 s di laptop meja (MacBook Air, CPU, batch 1; `results/123450039/latensi-laptop/`, seed 1, AUROC kondisi 0,992 sama dengan run Linux) dan ±0,29 ms di CPU Linux 2 inti; jauh di bawah 2 s, jadi bisa jalan
waktu nyata di laptop meja.

### Batas berlakunya
- Validasi hanya 3 ulangan (48 kondisi): selisih 0,992 vs 1,000 = satu pasangan kondisi.
- Model mengandalkan level tegangan yang dapat ditebak dari keadaan kipas/lampu. Bila catu daya berubah (adaptor lain,
  hari lain, suhu), level normal bergeser dan alarm palsu bisa naik; perlu dicek pada data uji dan uji purwarupa 8 Des.
- Konteks lampu memakai keadaan FISIK (perintah tercatat terbalik); di purwarupa pengendali harus memakai keadaan
  yang benar.

Reproduksi: `python models/123450039/run.py --seed 1` (dan seed 2, 3); ablation lihat docstring `run.py`;
ringkasan `python models/123450039/ringkas.py`.
