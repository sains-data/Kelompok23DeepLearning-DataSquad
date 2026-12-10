# Laporan tim — Tim 23 DataSquad: Deteksi anomali konsumsi daya (autoencoder)

Capstone Deep Learning, Program Studi Sains Data ITERA. Pembimbing: Christyan Tamaro Nadeak.

> Status: Sprint 2 (10 Des 2026). Semua jalur memakai konfigurasi akhir Sprint 2; angka validasi dari
> `python run_all.py --seeds 1 2 3` (`reports/hasil_komparasi.md`). Data uji belum dievaluasi; bagian bertanda
> _setelah uji_ diisi setelah evaluasi sekali oleh Penjaga Data.

## Ringkasan

Kami mendeteksi pompa yang menyala tanpa perintah dari sinyal listrik meja uji 5 V. Sensor arus pompa tidak terpasang,
jadi satu-satunya jejak pompa adalah turunnya tegangan rel bersama (106–168 mV), dan lampu menurunkannya sebesar itu
juga. Lima pendekatan dibandingkan pada protokol yang sama: autoencoder (AE, jalur utama, hanya melihat data normal),
Isolation Forest (non-DL, juga hanya data normal), serta CNN, RNN (GRU), dan Transformer yang dilatih terawasi sebagai
pembanding.

Temuan utama: AE baru berhasil setelah **level tegangan disembunyikan dari masukannya** dan model harus menebak level
dari keadaan kipas/lampu yang diketahui pengendali. AUROC per kondisi naik dari 0,722 menjadi 0,992 (validasi, 3 seed),
setara CNN terawasi (0,992) tanpa pernah melihat contoh pompa menyala.

## Protokol

Rincian di `src/protokol/PROTOKOL.md`; bukti mutu data di `reports/mutu-data.md`.

- **Data**: sesi meja `sesi-20261113-124856`, 160/160 kondisi (kipas 0/160 × lampu 0/255 × pompa 0/255 × 20 ulangan,
  30 s per kondisi). Masukan: tegangan rel `bus_mV` dan arus kipas `arus_mA` dari INA219 kipas, 200 Hz.
- **Jendela**: 2 s (400 sampel), geser 1 s, detik pertama dibuang, jendela bercelah > 50 ms ditolak.
  6 kondisi dikeluarkan karena aktuator tidak sesuai label; perintah lampu yang tercatat terbalik dikoreksi saat dibaca.
- **Pemisahan per ulangan** (seed 2026): latih 10 ulangan (1.754 jendela), validasi 3 (518), uji 7 (1.171). Ulangan
  yang sama tidak pernah muncul di dua bagian. Normalisasi dari data latih saja.
- **Metrik**: AUROC per kondisi (skor kondisi = skor jendela tertinggi), AUROC per jendela, F1 anomali pada ambang;
  rata-rata ± simpangan 3 seed; parameter, ONNX (KB), latensi (ms). AUROC dihitung seragam untuk semua jalur oleh
  `run_all.py` dari skor anomali per jendela.
- **Ambang** AE dan Isolation Forest: persentil 95 skor normal latih, tanpa label validasi.
- **Data uji**: dievaluasi sekali oleh Penjaga Data di akhir Sprint 2 (`python run_all.py --final`). Catatan jujur:
  di Sprint 1 PR Transformer dan Isolation Forest sempat mengevaluasi data uji; hasil itu dihapus dan dijalankan ulang
  tanpa data uji, dan tidak dipakai untuk memilih konfigurasi.
- **Reproduksi**: satu perintah `python run_all.py`; `python run_all.py --simulasi` menguji kerangka semua jalur.

## Hasil

Validasi (ulangan 3, 6, 17; 48 kondisi), rata-rata ± simpangan 3 seed, konfigurasi akhir Sprint 2, satu perintah
`python run_all.py --seeds 1 2 3` (CPU Linux 2 inti; `reports/hasil_komparasi.md`).

| Jalur | Melihat anomali saat latih? | AUROC per kondisi | AUROC per jendela | F1 anomali | val_macro_f1 | Parameter |
|---|---|---|---|---|---|---|
| **AE (Feby)** | tidak | **0,992 ± 0,000** | 0,994 ± 0,003 | **0,957 ± 0,013** | 0,959 ± 0,012 | 13.370 |
| Isolation Forest (non-DL) | tidak | 0,931 ± 0,005 | 0,989 ± 0,000 | 0,944 ± 0,005 | 0,942 ± 0,005 | — |
| CNN 1-D (Nayla) | ya | 0,992 ± 0,000 | 0,985 ± 0,003 | 0,913 ± 0,011 | 0,918 ± 0,011 | 9.394 |
| Transformer (Arielva) | ya | 0,961 ± 0,010 | 0,953 ± 0,008 | 0,855 ± 0,013 | 0,856 ± 0,015 | 71.106 |
| RNN GRU (Daffa) | ya | 0,950 ± 0,014 | 0,945 ± 0,007 | 0,827 ± 0,022 | 0,813 ± 0,055 | 40.162 |
| Baseline starter | ya | — | — | — | 0,570 | — |

Pembanding Sprint 1 (konfigurasi awal): AE 0,722 ± 0,076, Isolation Forest 0,581 ± 0,010 AUROC per kondisi.

Ukuran dan latensi: AE 54,7 KB ONNX, 0,144 ms per jendela di laptop meja (MacBook Air, CPU); purwarupa B-min
(`purwarupa/`) menjalankan ONNX yang sama dan skornya identik dengan PyTorch di 518 jendela validasi. Ukuran ONNX dan
latensi jalur terawasi belum diukur. Hasil uji: _setelah uji_.

**Analisis kesalahan per jalur** (AUROC per kondisi menurut keadaan kipas × lampu fisik; `reports/kesalahan.md`):
- AE Sprint 1 gagal saat kipas menyala dan lampu mati (0,17): jendela pompa tersusun ulang lebih baik daripada normal.
  AE Sprint 2: 1,000 di keempat keadaan.
- Isolation Forest Sprint 1 gagal saat lampu mati (0,22 dan 0,17): satu forest tidak tahu keadaan lampu, jadi
  "pompa nyala, lampu mati" mirip "normal, lampu nyala". Sprint 2 (satu forest per keadaan): 1,000 di keempat keadaan.
- CNN, RNN, Transformer: 1,000 di keempat keadaan; kesalahan mereka tersisa di level jendela (F1 anomali 0,83–0,91).
  Jendela mana yang salah belum dianalisis.

## Analisis

**Fakta eksperimen** (ablation AE, `models/123450039/catatan.md`):
- Begitu level tegangan ikut masuk lagi ke model, AUROC jatuh 0,992 → 0,700. Tanpa keadaan kipas/lampu sebagai
  konteks, AUROC 0,658. Kapasitas model (laten 4/8/16) hampir tidak berpengaruh (0,986–0,992).
- Skor yang dibakukan per keadaan menaikkan AUROC 0,967 → 0,992 dan memangkas alarm palsu validasi 30 → 4.
- Hanya tegangan rel: AUROC 1,000, tetapi alarm palsunya 5× lebih banyak. Hanya arus kipas: 0,622.
- Ablation kanal di jalur terawasi (catatan.md tiap anggota) menunjukkan hal yang sama: arus kipas saja lemah (AUROC
  0,70–0,72), tegangan rel membawa hampir semua informasi pompa.
- Pola yang sama muncul di Isolation Forest (`models/non-dl/catatan.md`): memisahkan per keadaan kipas × lampu
  menaikkan AUROC 0,678 → 0,931. Jadi keuntungan utama datang dari memakai keadaan yang diketahui pengendali, untuk
  kedua jenis model yang hanya melihat data normal.

**Interpretasi**: AE biasa bisa "menyalin" level tegangan dari masukan ke keluaran, sehingga perubahan level karena
pompa tidak menambah galat rekonstruksi. Dengan level disembunyikan, model harus menebak level normal dari keadaan
kipas dan lampu; selisih karena pompa (dan hanya pompa, karena kipas/lampu sudah diketahui) menjadi galat. Jalur
terawasi tidak memerlukan trik ini karena mereka belajar langsung dari contoh pompa menyala.

**Dugaan yang belum diuji**: pendekatan ini bergantung pada level tegangan normal yang stabil. Catu daya lain atau hari
lain bisa menggeser level dan menaikkan alarm palsu; ini diuji pada data uji (ulangan yang tersebar sepanjang sesi) dan
uji purwarupa 8 Des.

## Rekomendasi

_Difinalkan setelah hasil uji._ Untuk tujuan kasus (pompa tidak boleh menyala otomatis, contoh anomali tidak
tersedia saat membangun detektor), AE dengan level disembunyikan + konteks kipas/lampu adalah pilihan utama: kecil
(54,7 KB), cepat (< 1 ms per jendela 2 s), dan tidak membutuhkan contoh anomali. Jalur terawasi hanya layak bila contoh
pompa menyala yang berlabel tersedia, dan tetap berisiko gagal pada jenis anomali yang belum pernah dilihat. Di antara
jalur terawasi, CNN memberi hasil terbaik dengan model terkecil (9.394 parameter). Isolation Forest per keadaan adalah
pilihan termurah bila alarm palsu ±30 per 267 jendela normal masih dapat diterima. Batas
berlakunya: satu meja, satu catu daya, satu sesi; sebelum dipasang di tempat lain, ambang perlu dikalibrasi ulang dari
rekaman normal di tempat itu.

## Pembagian kerja

| Anggota | NIM | Jalur | Tugas sampingan | Bagian laporan yang ditulis |
|---|---|---|---|---|
| Feby Angelina | 123450039 | AE (jalur utama) | Koordinator; integrasi Sprint 1 (PR #11) dan Sprint 2; Isolation Forest Sprint 2 (#23) | Ringkasan, Protokol, Hasil, Analisis, Rekomendasi |
| Nayla Shafira Roza | 123450017 | CNN 1-D | Integrator (#25, #27) | _diisi anggota_ |
| Daffa Hadyan Navista | 123450025 | RNN (GRU) | Reproduksi & demo, purwarupa (#26) | _diisi anggota_ |
| Arielva Simon Siahaan | 123450105 | Transformer | Penjaga data & evaluasi (#24), Isolation Forest Sprint 1 | _diisi anggota_ |

Komponen yang tidak tersedia: sensor arus pompa dan total tidak terpasang di meja (diakui kartu Kasus tim), sehingga
semua jalur memakai dua kanal INA219 kipas. Integrasi Sprint 1 dikerjakan koordinator atas izin dosen karena anggota
lain berhalangan.
