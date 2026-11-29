# run_all.py pada data simulasi

Dibangkitkan `python run_all.py --simulasi`. Semua jalur dijalankan di salinan sementara repo dengan data sintetis `src/protokol/simulasi.py` (6 jendela per kondisi, 160 kondisi); `results/` asli tidak disentuh. Angka di sini BUKAN hasil eksperimen, hanya bukti kerangka `run.py` tiap anggota berjalan dari satu perintah dan menulis `metrics.json` berskema baku.

| Folder | seed | berjalan | durasi (s) | metrics.json | val_acc | AUROC per kondisi |
|---|---|---|---|---|---|---|
| `123450017` | 1 | ya | 9 | sah | 1.000 | 1.000 |
| `123450025` | 1 | ya | 22 | sah | 0.875 | 1.000 |
| `123450039` | 1 | ya | 7 | sah | 0.722 | 0.750 |
| `123450105` | 1 | ya | 35 | sah | 1.000 | 1.000 |
| `non-dl` | 1 | ya | 3 | sah | 0.861 | 0.993 |

Ringkas: semua jalur berjalan.
