# AUROC per kondisi menurut keadaan kipas dan lampu (validasi, seed terakhir)

Keadaan lampu = keadaan FISIK (perintah lampu tercatat terbalik, dikoreksi di `src/protokol/data.py`).

| Jalur | kipas 0, lampu mati | kipas 0, lampu nyala | kipas 160, lampu mati | kipas 160, lampu nyala |
|---|---|---|---|---|
| AE anomali (Feby) | 1.000 | 1.000 | 0.167 | 0.667 |
| Isolation Forest | 0.222 | 0.889 | 0.167 | 1.000 |
| CNN 1-D (Nayla) | 1.000 | 1.000 | 1.000 | 1.000 |
| RNN GRU (Daffa) | 1.000 | 1.000 | 1.000 | 1.000 |
| Transformer (Arielva) | 1.000 | 1.000 | 1.000 | 1.000 |

Lampu menyala menurunkan tegangan rel sebesar pompa menyala (lihat `reports/mutu-data.md`), sehingga keadaan lampu adalah pengecoh utama untuk jalur yang hanya mengenal pola normal.
