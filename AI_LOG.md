# AI_LOG — Data Squad

Satu baris per pemakaian AI yang bermakna (ChatGPT, Claude, Copilot, Bravais, dan sejenisnya).
Ringkas dan jujur; transkrip penuh tidak diminta. Yang dinilai bukan "pakai AI atau tidak",
melainkan "mengerti atau tidak" — isi kolom terakhir dengan apa yang Anda ubah dari keluarannya.

| Tanggal | Siapa (NIM) | Alat | Untuk apa | Apa yang diubah dari keluarannya |
|---|---|---|---|---|
| 2026-11-03 | 12345678 | Copilot | kerangka DataLoader | ganti normalisasi, tambah seed worker |
| 2026-11-01 | 123450039 | Claude | panduan pemulihan akses GitHub, setup venv, uji baseline starter dengan contoh Fashion-MNIST, kerangka berkas Sprint 0 | perintah dijalankan sendiri; isi catatan dan log disesuaikan dengan pembagian tim |
| 2026-11-28 | 123450039 | Claude | pemuat data sesi asli (src/protokol/data.py), kerangka AE dan skrip ringkasan, draf catatan model dan laporan individu | run 3 seed dan ablation dijalankan sendiri di laptop; konfigurasi utama (konteks) dipilih dari hasil validasi; teks catatan/laporan diperiksa dan disesuaikan |
| 2026-11-28 | 123450025 | ChatGPT | Bantuan penyusunan dan pemeriksaan skrip model GRU, konfigurasi training, serta dokumentasi eksperimen Sprint 1 | Kode diperiksa dan dijalankan sendiri; hasil training seed 1 diperoleh dari eksekusi lokal dan dicatat pada catatan model |
| 2026-11-28 | 123450105 | ChatGPT | Bantuan implementasi dan pengembangan model Transformer Encoder, meliputi kerangka arsitektur, pelatihan 3 seed, evaluasi metrik, serta dokumentasi eksperimen | Kode dijalankan dan diuji sendiri di laptop; konfigurasi, hasil evaluasi, dan dokumentasi disesuaikan dengan protokol data resmi dan hasil eksperimen |
| 2026-11-28 | 123450105 | ChatGPT | Bantuan implementasi model Isolation Forest sebagai baseline non-deep learning, meliputi ekstraksi fitur statistik, pelatihan, penentuan threshold, evaluasi, dan dokumentasi | Kode dijalankan dan diuji sendiri di laptop; fitur, threshold, hasil evaluasi, dan dokumentasi disesuaikan dengan hasil eksperimen serta protokol data resmi |
| 2026-11-29 | 123450039 | Claude | integrasi Sprint 1 (tugas mandiri koordinator, diizinkan dosen): penggabungan cabang CNN/RNN/Transformer/Isolation Forest, perbaikan Isolation Forest (ambang p95 normal latih, keluaran ke results/non-dl lewat penilai starter), run_all.py (--simulasi, AUROC seragam), src/protokol/mutu.py, tes protokol, naskah demo, perbandingan dengan kunci Sprint 1 | semua perintah dijalankan ulang dari klon bersih; angka di laporan ditarik dari hasil run, tidak diketik tangan; kunci dosen hanya dipakai sebagai pembanding keputusan |
| 2026-12-08 | 123450039 | Claude | Sprint 2 AE (#22): diagnosis kegagalan AE Sprint 1, opsi level disembunyikan + skor z-keadaan, pencarian laten, 5 ablation, 3 seed; draf reports/tim.md (#28) | angka di catatan.md dan tim.md disalin dari ringkasan.md/hasil_komparasi.md hasil run; tidak ada evaluasi data uji; keputusan konfigurasi (laten 8, tetap 2 kanal) dicek ulang terhadap tabel ablation |
