# run_all.py pada data simulasi

Dibangkitkan `python run_all.py --simulasi`. Semua jalur dijalankan di salinan sementara repo dengan data sintetis `src/protokol/simulasi.py` (6 jendela per kondisi, 160 kondisi); `results/` asli tidak disentuh. Angka di sini BUKAN hasil eksperimen, hanya bukti kerangka `run.py` tiap anggota berjalan dari satu perintah dan menulis `metrics.json` berskema baku.

| Folder | seed | berjalan | durasi (s) | metrics.json | val_acc | AUROC per kondisi |
|---|---|---|---|---|---|---|
| `123450017` | 1 | ya | 12 | sah | 1.000 | 1.000 |
| `123450025` | 1 | ya | 34 | sah | 0.875 | 1.000 |
| `123450039` | 1 | ya | 9 | sah | 0.979 | 1.000 |
| `123450105` | 1 | ya | 39 | sah | 1.000 | 1.000 |
| `non-dl` | 1 | ya | 5 | sah | 0.972 | 1.000 |

Ringkas: semua jalur berjalan.
