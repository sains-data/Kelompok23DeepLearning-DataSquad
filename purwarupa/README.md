# Purwarupa B-min — Deteksi Anomali Konsumsi Daya

Tugas #26. Disusun Daffa (123450025); disesuaikan dengan AE Sprint 2 saat integrasi (10 Des 2026).

## 1. Deskripsi

Purwarupa ini menjalankan jalur terpilih tim, autoencoder (AE), dalam format ONNX dengan ONNX Runtime. Untuk tiap
jendela 2 s, program menyiapkan masukan seperti saat pelatihan, menghitung galat rekonstruksi, membakukannya per keadaan
kipas × lampu, lalu memberi keputusan **ALARM** bila skor melebihi ambang. Data yang dipakai adalah data validasi;
data uji tidak disentuh.

Praproses yang diulang di sini (semua angkanya dibaca dari `results/123450039/tambahan.json` bagian `praproses`):
1. Normalisasi tiap kanal (`bus_mV`, `arus_mA`) dengan rerata/simpangan data normal latih.
2. Masukan model = sinyal dikurangi rerata tiap jendela (level tegangan disembunyikan) + keadaan kipas dan lampu fisik.
3. Skor = (log MSE terhadap sinyal lengkap − m_keadaan) / s_keadaan; ambang = persentil 95 skor normal latih.

## 2. Konfigurasi Model

| Parameter | Nilai |
|---|---:|
| Model | Autoencoder konvolusi 1-D, AE Sprint 2 (konfigurasi akhir) |
| Format model | ONNX |
| Ambang anomali (skor z-keadaan) | 1,520 |
| Ukuran model | 54,7 KB |
| Rata-rata latensi per jendela | 0,312 ms (CPU Linux 2 inti); 0,144 ms di laptop meja (MacBook Air), diukur dengan PyTorch |
| Perangkat inferensi | CPU |
| Jumlah contoh | 5 (3 normal, 2 pompa menyala; dari keadaan kipas/lampu yang berbeda) |

Pemeriksaan: skor ONNX pada seluruh 518 jendela validasi sama dengan skor model PyTorch (selisih maksimum 1,2 × 10⁻⁶;
keputusan 100 % sama).

## 3. Hasil Pengujian

| Kondisi | Kipas | Lampu | Label sebenarnya | Skor | Keputusan |
|---|---:|---|---|---:|---|
| 93 | 0 | mati | Normal | −0,456 | Normal |
| 47 | 0 | nyala | Normal | −1,107 | Normal |
| 22 | 160 | nyala | Normal | −0,921 | Normal |
| 92 | 0 | mati | Anomali | 7,570 | ALARM |
| 54 | 160 | mati | Anomali | 1,757 | ALARM |

## 4. Analisis Hasil

Kelima contoh diputuskan benar: tiga jendela normal di bawah ambang dan dua jendela pompa menyala di atas ambang.
Contoh kondisi 54 (kipas menyala, lampu mati, pompa menyala) adalah keadaan yang paling sulit bagi AE Sprint 1; skornya
kini 1,76, di atas ambang 1,52 tetapi tidak jauh, jadi keadaan ini tetap yang paling rawan terlewat.

Versi pertama purwarupa (9 Des) memakai AE Sprint 1 (skor MSE mentah, ambang 0,580) dan memberi ALARM pada kelima
contoh, termasuk tiga contoh normal (semuanya dari kondisi 7, skor 0,60–0,63). Penyebab pastinya tidak diperiksa
ulang. Dua kemungkinan: ambang dibaca dari run seed 1 sedangkan `_model.onnx` berasal dari run AE terakhir (bisa run
lain), dan skor MSE mentah memang lebih sering melewati ambang pada jendela normal (ablation AE Sprint 2: ±30 alarm palsu
di validasi dengan MSE mentah, ±4 dengan skor z-keadaan). Versi ini membaca ambang dari `tambahan.json` run yang sama
dengan ONNX-nya.

## 5. Kesimpulan

Purwarupa B-min berjalan dengan AE Sprint 2 dalam format ONNX: 54,7 KB, latensi di bawah 1 ms per jendela 2 s, dan
kelima contoh validasi diputuskan benar. Batasnya: contoh diambil dari data validasi (bukan aliran langsung dari meja),
dan ambang hanya berlaku untuk catu daya dan meja yang sama dengan sesi 13 Nov.

## 6. Cara Menjalankan

```bash
source .venv/bin/activate
pip install -r requirements.txt                    # termasuk onnxruntime
python models/123450039/run.py --seed 1            # menulis results/123450039/_model.onnx dan tambahan.json
python purwarupa/run.py
```

`_model.onnx` tidak di-commit (lihat `.gitignore`), jadi langkah kedua diperlukan sekali setelah klon. ONNX dan
`tambahan.json` harus berasal dari run yang sama; jangan menjalankan ablation AE di antara langkah kedua dan ketiga.
