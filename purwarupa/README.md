\# Purwarupa B-min — Deteksi Anomali Konsumsi Daya



\## 1. Deskripsi



Purwarupa ini merupakan implementasi sederhana untuk mendeteksi anomali konsumsi daya menggunakan model Autoencoder. Model yang telah dilatih dikonversi ke format ONNX agar dapat dijalankan menggunakan ONNX Runtime.



Program mengambil data validasi, melakukan normalisasi, kemudian menghitung skor galat rekonstruksi. Jika skor melebihi ambang batas, sistem memberikan keputusan ALARM.



\## 2. Konfigurasi Model



| Parameter | Nilai |

|---|---:|

| Model | Convolutional Autoencoder |

| Format model | ONNX |

| Ambang anomali | 0.579546 |

| Ukuran model | 54.68 KB |

| Rata-rata latensi | 0.482 ms |

| Perangkat inferensi | CPU |

| Jumlah contoh | 5 |



\## 3. Hasil Pengujian



Pengujian menggunakan lima contoh dari data validasi, terdiri dari tiga contoh normal dan dua contoh anomali.



| Kondisi | Label sebenarnya | Skor rekonstruksi | Keputusan |

|---|---|---:|---|

| 7 | Normal | 0.632978 | ALARM |

| 7 | Normal | 0.608385 | ALARM |

| 7 | Normal | 0.601351 | ALARM |

| 15 | Anomali | 1.591077 | ALARM |

| 15 | Anomali | 1.593431 | ALARM |



\## 4. Analisis Hasil



Berdasarkan pengujian, seluruh contoh menghasilkan keputusan ALARM karena skor rekonstruksi berada di atas ambang anomali sebesar 0.579546. Dua contoh dengan label sebenarnya anomali berhasil terdeteksi, tetapi tiga contoh normal juga menghasilkan alarm. Hal ini menunjukkan masih terdapat false positive pada contoh yang diuji. Dengan demikian, sistem sudah berhasil menjalankan proses inferensi dan menghasilkan keputusan, tetapi kemampuan membedakan kondisi normal dan anomali masih perlu ditingkatkan.



\## 5. Kesimpulan



Purwarupa B-min berhasil dijalankan menggunakan model Autoencoder dalam format ONNX. Model memiliki ukuran 54.68 KB dengan rata-rata latensi inferensi 0.482 ms pada perangkat CPU. Pengujian dilakukan menggunakan lima contoh data validasi tanpa menggunakan data uji. Hasil menunjukkan bahwa proses deteksi sudah berjalan, tetapi masih terdapat kesalahan deteksi pada data normal sehingga diperlukan evaluasi dan penyempurnaan model lebih lanjut.



\## 6. Cara Menjalankan



Aktifkan virtual environment, kemudian jalankan perintah:



```bash

python purwarupa/run.py

```



Pastikan dependensi `numpy` dan `onnxruntime` sudah terpasang serta file model ONNX dan `tambahan.json` tersedia pada direktori hasil pelatihan.

