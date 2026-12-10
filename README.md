# Tim 23 DataSquad — Deteksi anomali konsumsi daya (autoencoder)

Capstone Deep Learning Sains Data ITERA, pembimbing Christyan Tamaro Nadeak. Pompa yang menyala tanpa perintah harus
terdeteksi dari sinyal listrik meja 5 V oleh autoencoder yang hanya belajar pola normal; CNN, RNN, dan Transformer
dilatih terawasi sebagai pembanding, Isolation Forest sebagai pembanding non-DL.

## Menjalankan (dari klon bersih)

1. Ekstrak arsip sesi `sesi-20261113-124856` dari kartu *Data meja* ke `data/sesi-20261113-124856/`.
2. Pasang dan jalankan:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m src.protokol.mutu            # reports/mutu-data.md: bukti mutu data, kondisi dikeluarkan, dampak dua kanal
python -m pytest -q                    # tes protokol (pemisahan tidak bocor, data_hash, mode simulasi)
python run_all.py --simulasi --seeds 1 # kerangka semua jalur pada data simulasi -> reports/simulasi-run-all.md
python run_all.py --seeds 1 2 3        # semua jalur pada data meja -> reports/hasil_komparasi.md, reports/kesalahan.md
python purwarupa/run.py                # purwarupa B-min: AE dalam ONNX, 5 contoh validasi (perlu run AE di atas)
```

Waktu total `run_all.py --seeds 1 2 3` sekitar 15 menit di CPU 2 inti. Data uji hanya dievaluasi sekali di akhir
oleh Penjaga Data (`python run_all.py --final`).

## Hasil Sprint 2 (validasi, 3 seed)

| Jalur | Melihat anomali saat latih? | AUROC per kondisi | F1 anomali | Catatan |
|---|---|---|---|---|
| **AE** (jalur utama) | tidak | **0,992 ± 0,000** | **0,957** | `models/123450039/catatan.md` |
| Isolation Forest | tidak | 0,931 ± 0,005 | 0,944 | `models/non-dl/catatan.md` |
| CNN 1-D | ya | 0,992 ± 0,000 | 0,913 | `models/123450017/catatan.md` |
| Transformer | ya | 0,961 ± 0,010 | 0,855 | `models/123450105/catatan.md` |
| RNN (GRU) | ya | 0,950 ± 0,014 | 0,827 | `models/123450025/catatan.md` |

Temuan utama: AE baru berhasil setelah level tegangan disembunyikan dari masukannya, sehingga model harus menebak level
dari keadaan kipas/lampu dan turunnya tegangan karena pompa menjadi galat. Rincian dan analisis: `reports/tim.md`.

## Peta backlog Sprint 2 → bukti di repo

| Tugas | Bukti |
|---|---|
| #19 CNN | `models/123450017/catatan.md` (penyetelan lr/filter, ablation kanal, 3 seed) |
| #20 RNN | `models/123450025/catatan.md` (penyetelan hidden/lapis, ablation kanal, 3 seed) |
| #21 Transformer | `models/123450105/catatan.md` (penyetelan lr, ablation kanal, 3 seed) |
| #22 AE | `models/123450039/catatan.md`, `results/123450039/ringkasan.md` (pencarian laten, 5 ablation, 3 seed) |
| #23 Isolation Forest | `models/non-dl/catatan.md` (forest per keadaan, 3 ablation, 3 seed) |
| #24 Protokol beku | `src/protokol/PROTOKOL.md`, `python -m pytest -q`, `data_hash` f232927d… |
| #25 run_all 3 seed | `reports/hasil_komparasi.md`, `reports/kesalahan.md` |
| #26 Purwarupa B-min | `purwarupa/README.md`, `purwarupa/run.py` |
| #27 Portofolio | README ini (cara menjalankan ulang dari klon bersih) |
| #28 Laporan tim | `reports/tim.md`, `AI_LOG.md` |

## Peta backlog Sprint 1 → bukti di repo

| Tugas | Bukti |
|---|---|
| #1 Rencana final disetujui | `data/sesi-20261113-124856/rencana.yaml` (salinan pengelola), kartu Kasus tim |
| #3 Sprint Goal, Log Sprint, Demo | Log Sprint di Workbench, `DEMO.md` (naskah rekaman) |
| #4 Pemotong jendela dan PROTOKOL.md | `src/protokol/data.py`, `src/protokol/PROTOKOL.md`, `tests/test_protokol.py` |
| #5 Terima data, MANIFEST.json, mutu | `data/MANIFEST.json`, `src/protokol/mutu.py` → `reports/mutu-data.md`, `reports/catatan-sesi.md` |
| #6 Repo tim siap, run_all pada simulasi | `models/<nim>/` tiap anggota, `src/protokol/simulasi.py`, `run_all.py --simulasi` → `reports/simulasi-run-all.md` |
| #7 Merge komponen, run_all pada data meja | `run_all.py` → `reports/hasil_komparasi.md`, `reports/kesalahan.md` |
| #8 Pembanding non-DL | `models/non-dl/` (Isolation Forest, ambang p95 normal latih) → `results/non-dl/metrics.json` |
| #9 Gladi rencana | mode simulasi meja, log slot di Workbench |
| #10 Rekaman Demo Sprint 1 | `DEMO.md` |
| #11/#12 CNN | `models/123450017/`, `results/123450017/metrics.json` |
| #13/#14 RNN | `models/123450025/`, `results/123450025/metrics.json` |
| #15/#16 Transformer | `models/123450105/`, `results/123450105/metrics.json` |
| #17/#18 AE | `models/123450039/` (`--simulasi`, `periksa_artefak.py`), `results/123450039/metrics.json` |

Perbandingan keputusan tim dengan kunci Sprint 1 dosen: `reports/banding-kunci-sprint1.md`.

---

# Capstone Deep Learning — starter tim

Template repositori tim untuk **Capstone Deep Learning: Satu Kasus, Lima Keluarga Model**
(Program Studi Sains Data ITERA, Data Science Workbench). Satu tim = satu repositori yang
dibuat dari template ini; setiap anggota memiliki satu keluarga model dan satu folder.

**Kasus dan dataset tiap tim berbeda.** Keduanya ditetapkan tim pengajar (dosen pengampu bersama
pembimbing) dan tercatat di kartu *Kasus tim* pada Papan Tim Workbench beserta tautan
datasetnya. Starter ini tidak memuat dataset apa pun; yang dibakukan adalah **cara
mengevaluasi dan melaporkan**, sehingga lima model tim dibandingkan secara adil dan hasilnya
dapat direproduksi.

## Struktur

```text
src/common/        milik starter — jangan diubah: evaluate (penilai), split (split beku), manifest (data_hash), baseline
src/protokol/      milik tim, DIBEKUKAN setelah Sprint 0 dengan persetujuan pembimbing: data.py (pemuat kasus tim), PROTOKOL.md
data/              dataset kasus tim (tidak di-commit; lihat data/MANIFEST.json)
models/<nim>/      milik satu anggota — kode model, run.py
results/<nim>/     berkas hasil anggota: pred_val.npy, pred_test.npy, metrics.json
reports/individu/<nim>.md   laporan perorangan (≤ 1200 kata)
reports/tim.md     laporan tim (6 bagian)
AI_LOG.md          catatan pemakaian AI tim
run_all.py         satu perintah: jalankan semua model dan rakit tabel komparasi
```

## Sprint 0: membekukan protokol tim

Penjaga Data \& Evaluasi mengerjakan ini bersama tim, lalu meminta persetujuan pembimbing
lewat *pull request* ke `main`:

1. Unduh dataset dari tautan di kartu *Kasus tim* ke `data/` (folder ini tidak di-commit).
   Isi `data/MANIFEST.json` dengan tautan sumber dan daftar berkas; `src.common.manifest`
   menghitung `data_hash` dari isi berkas itu, sehingga semua anggota memakai data yang sama.
2. Isi `src/protokol/data.py`: fungsi `muat()` mengembalikan `X_train, y_train, X_val, y_val,
   X_test, y_test` memakai split beku dari `src.common.split` (seed 2026). Contoh lengkap
   untuk Fashion-MNIST ada di `src/protokol/contoh_fashion_mnist.py`.
3. Tulis `src/protokol/PROTOKOL.md`: jenis tugas (`klasifikasi` atau `regresi`), metrik utama,
   ukuran split, anggaran komputasi, dan aturan evaluasi data uji (sekali, di sprint terakhir).
4. Jalankan baseline untuk memastikan jalur evaluasi hidup:

   ```bash
   pip install -r requirements.txt
   python -m src.common.baseline --seed 2026
   ```

   Hasilnya di `results/baseline/metrics.json`: batas bawah yang harus dilampaui setiap model.

Setelah *pull request* protokol digabung, `src/protokol/` tidak diubah lagi sampai akhir;
perubahan hanya lewat *pull request* yang disetujui pembimbing.

## Sprint 1 dan seterusnya: model tiap anggota

1. Salin `models/TEMPLATE/` menjadi `models/<nim>/`, isi `run.py` sesuai `models/README.md`.
2. Jalankan tiga seed pada konfigurasi akhir:

   ```bash
   python models/<nim>/run.py --seed 1 && python models/<nim>/run.py --seed 2 && python models/<nim>/run.py --seed 3
   ```

   Setiap run menulis `results/<nim>/metrics.json` lewat `src.common.evaluate`; Local Runner
   memeriksanya (skema `metrik/seed/data_hash`, isi sama dengan HEAD) saat *Periksa artefak*
   ditekan di aplikasi DSWorkbench.
3. Perintah reproduksi tim (dinilai pada sprint terakhir): `python run_all.py`.

## Yang dibakukan untuk semua tim

- Split latih/validasi beku dari data latih dengan seed 2026 (`src/common/split.py`); data uji
  hanya dievaluasi **sekali** oleh Penjaga Data pada sprint terakhir (`--final`).
- Metrik: klasifikasi → akurasi dan macro-F1; regresi → RMSE, MAE, R². Metrik utama ditulis di
  `PROTOKOL.md`. Hasil konfigurasi akhir dilaporkan sebagai rerata ± simpangan baku dari 3 seed.
- Anggaran komputasi ≤ 20 menit pelatihan per run di CPU laptop (atau sesuai yang disetujui
  pembimbing untuk kasus tim); catat `--durasi` dan `--perangkat`.
- `data_hash` dihitung dari berkas di `data/MANIFEST.json` dan split; jangan diisi manual.

## Jalur model

| Jalur | Keluarga | Modul |
|---|---|---|
| `cnn` | CNN (1D/2D sesuai data) | 05 |
| `tl` | Transfer learning / fine-tuning model pralatih | 06 |
| `rnn` | RNN → LSTM/GRU | 07–08 |
| `trf` | Transformer encoder | 09 |
| `ae` | Autoencoder → representasi untuk klasifikasi/regresi/anomali | — |

Pembimbing boleh menyesuaikan pilihan jalur dengan sifat data kasus tim. Syarat semua model:
optimizer dengan alasan tertulis, ≥ 1 regularisasi, tuning hyperparameter dengan catatan
pencarian, ≥ 2 ablation, 3 seed pada konfigurasi akhir.

Lisensi: MIT. Repo ini masuk Galeri Capstone sebagai portofolio setelah semester berakhir.
