# Mutu data sesi `sesi-20261113-124856`

Dibangkitkan `python -m src.protokol.mutu`; angka mentah di `reports/mutu.json`. Keadaan lampu di tabel ini adalah keadaan FISIK (perintah lampu tercatat terbalik).

## 1. Kelengkapan dan keutuhan

| Pemeriksaan | Hasil | Harapan | Status |
|---|---|---|---|
| Jumlah kondisi | 160 | 160 | lolos |
| Kombinasi × ulangan | 8 × [20] | 8 × [20] | lolos |
| Log berakhir "Selesai" | ya | ya | lolos |
| sha256 berkas data = manifest.json sesi (7 berkas, tanpa log.txt) | semua cocok | semua cocok | lolos |
| sha256 label.csv = data/MANIFEST.json tim | cocok | cocok | lolos |
| Laju sampel INA219 (jam ESP32) | 200.0 Hz | 200 Hz | lolos |
| Kanal daya.csv | kipas (962,586 baris) | total, kipas, pompa | **tidak lengkap** (lihat bagian 3) |

## 2. Celah sampel dan kondisi yang dikeluarkan

- 490 celah > 50 ms (terpanjang 4.06 s, total 310.0 s). Jendela 2 s yang memuat celah ditolak: **869 ditolak, 3443 sah**.
- **6 kondisi dikeluarkan** karena perintah kipas/pompa di `aktuator.csv` tidak sesuai label (alat tidak benar-benar dalam keadaan yang dilabelkan, jadi labelnya tidak bisa dipercaya):

| no | ulangan | kipas | lampu (perintah) | pompa (label) | masuk bagian |
|---|---|---|---|---|---|
| 12 | 14 | 160 | 255 | 255 | uji |
| 32 | 2 | 160 | 255 | 255 | uji |
| 46 | 17 | 160 | 255 | 255 | val |
| 86 | 3 | 160 | 0 | 255 | val |
| 136 | 18 | 160 | 0 | 255 | latih |
| 153 | 14 | 0 | 255 | 255 | uji |

Dampak pada pemisahan (per ulangan, beku seed 2026):

| Bagian | Ulangan | Jendela | Normal | Anomali | Kondisi dikeluarkan |
|---|---|---|---|---|---|
| latih | 4, 5, 8, 9, 11, 12, 13, 16, 18, 20 | 1754 | 899 | 855 | 136 |
| val | 3, 6, 17 | 518 | 267 | 251 | 46, 86 |
| uji | 1, 2, 7, 10, 14, 15, 19 | 1171 | 625 | 546 | 12, 32, 153 |

Kedua kelas tetap seimbang di tiap bagian, jadi mengeluarkan 6 kondisi (3,75 %) tidak menggeser perbandingan.

## 3. Dua kanal, bukan tiga kanal arus

Rencana meminta arus total, kipas, dan pompa. Sesi ini hanya punya INA219 kipas (0x40); INA219 total (0x44) dan pompa (0x41) belum terpasang (diakui di kartu Kasus tim). Kanal yang dipakai: `bus_mV` (tegangan rel 5 V) dan `arus_mA` (arus kipas).

| Kombinasi (keadaan fisik) | bus_mV | arus kipas mA |
|---|---|---|
| kipas 0 lampu mati pompa mati | 5060 | -0.1 |
| kipas 0 lampu mati pompa nyala | 4892 | -0.1 |
| kipas 0 lampu nyala pompa mati | 4876 | -0.1 |
| kipas 0 lampu nyala pompa nyala | 4734 | -0.1 |
| kipas 160 lampu mati pompa mati | 4840 | 157.9 |
| kipas 160 lampu mati pompa nyala | 4704 | 142.5 |
| kipas 160 lampu nyala pompa mati | 4688 | 143.0 |
| kipas 160 lampu nyala pompa nyala | 4582 | 123.6 |

Dampaknya:

- **Pompa tetap terlihat, tetapi tidak langsung.** Semua alat berbagi catu 5 V, jadi pompa menyala menurunkan tegangan rel 106–168 mV; saat kipas menyala arus kipas juga turun 15.4–19.4 mA. Dengan sensor pompa, anomali akan terlihat sebagai arus pompa > 0, hampir tanpa ambiguitas.
- **Lampu menjadi pengecoh.** Lampu menyala menurunkan tegangan rel 122–184 mV, sebanding dengan pompa, sehingga "pompa nyala + lampu mati" mirip "normal + lampu nyala". Inilah sebab AE tanpa konteks gagal pada keadaan tertentu (`reports/kesalahan.md`); jalur AE memakai keadaan kipas dan lampu fisik sebagai masukan konteks.
- **Ablation kanal (AE, 3 seed, `models/123450039/catatan.md`)**: tanpa konteks, dua kanal AUROC per kondisi 0,625; hanya `bus_mV` 0,331; hanya `arus_mA` 0,431. Kedua kanal saling melengkapi, dan konteks kipas/lampu menaikkan ke 0,742.
- **Perintah lampu terbalik**: lux median 225 saat perintah 0 dan 155 saat perintah 255. `label.csv` tidak diubah; keadaan fisik dikoreksi saat dibaca (`lampu_fisik` di `data.py`).

## 4. Kesimpulan

Data primer **lolos** pemeriksaan kelengkapan dan keutuhan (160/160 kondisi, berkas cocok dengan manifest, 200 Hz). Masalah yang ditemukan sudah ditangani di protokol: celah sampel (jendela ditolak), 6 kondisi tak sesuai (dikeluarkan), lampu terbalik (dikoreksi saat dibaca). Keterbatasan yang tidak bisa diperbaiki dari data: kanal pompa dan total tidak ada, sehingga deteksi pompa bergantung pada tegangan rel dan konteks lampu.
