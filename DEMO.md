# Naskah Demo Sprint 1 — Tim 23 DataSquad (3–5 menit)

Rekam layar + suara (DSWorkbench / terminal + repo GitHub). Unggah di Papan Tim → *Kirim demo* paling lambat 1 Des 2026, 23.59.

| Menit | Tunjukkan | Kalimat kunci |
|---|---|---|
| 0:00–0:30 | Kartu Kasus tim, Sprint Goal | "Kami mendeteksi pompa yang menyala tanpa perintah dari sinyal listrik meja 5 V, dengan autoencoder yang hanya belajar pola normal." |
| 0:30–1:30 | `reports/mutu-data.md` (tabel tegangan rel) | "160 dari 160 kondisi terekam dan berkas cocok dengan manifest. Sensor arus pompa tidak terpasang, tetapi tegangan rel turun 106–168 mV saat pompa menyala. Lampu menurunkannya sebesar itu juga, jadi lampu adalah pengecoh. 6 kondisi yang aktuatornya tidak sesuai label kami keluarkan." |
| 1:30–2:00 | `src/protokol/PROTOKOL.md` | "Pemisahan per ulangan, AE hanya dilatih pada data normal, ambang persentil 95 skor normal latih, data uji belum disentuh." |
| 2:00–2:45 | Terminal: `python run_all.py --simulasi --seeds 1` lalu `reports/simulasi-run-all.md` | "Satu perintah menjalankan kelima jalur pada data simulasi; semua menulis metrics.json berskema baku." |
| 2:45–4:00 | `reports/hasil_komparasi.md` dan `reports/kesalahan.md` | "AE dengan konteks kipas/lampu mencapai AUROC per kondisi sekitar 0,74 dan Isolation Forest jauh di bawahnya. CNN, RNN, Transformer hampir sempurna, tetapi mereka sudah melihat contoh anomali saat latih." |
| 4:00–5:00 | Backlog Sprint 2 | "Sprint 2: 3 seed dan penyetelan semua jalur, ablation, ambang untuk purwarupa, ONNX + latensi, uji sekali di akhir." |

Perintah yang bisa ditampilkan:

```bash
python -m src.protokol.mutu
python -m pytest -q
python run_all.py --simulasi --seeds 1
python run_all.py --rakit-saja
```
