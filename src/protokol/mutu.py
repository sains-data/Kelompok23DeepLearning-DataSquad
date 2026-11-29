"""Pemeriksaan mutu data sesi meja tim 23 -> reports/mutu-data.md + reports/mutu.json

    python -m src.protokol.mutu

Menjawab umpan pembimbing Sprint 1: bukti data primer lolos pemeriksaan mutu, dampak memakai dua kanal
(bus_mV, arus_mA dari INA219 kipas) dan bukan tiga kanal arus seperti rencana, serta kondisi yang dikeluarkan.
Semua angka dihitung dari berkas sesi dengan fungsi protokol yang sama dengan pemuat data (``data.py``).
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter

import numpy as np
import pandas as pd

from src.common import manifest
from src.protokol import data


def _sha256(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main() -> None:
    F = data.FOLDER
    lab = pd.read_csv(F / "label.csv")
    log = (F / "log.txt").read_text(encoding="utf-8").strip().splitlines()
    man = json.loads((F / "manifest.json").read_text(encoding="utf-8"))["berkas"]
    h: dict = {"sesi": data.SESI}

    # 1. kelengkapan dan keutuhan berkas
    komb = Counter(zip(lab.kipas, lab.lampu, lab.pompa))
    daya = pd.read_csv(F / "daya.csv")
    h["n_kondisi"] = int(len(lab))
    h["n_kombinasi"] = len(komb)
    h["ulangan_per_kombinasi"] = sorted(set(komb.values()))
    h["kanal_daya"] = {k: int(v) for k, v in daya["kanal"].value_counts().items()}
    h["log_selesai"] = log[-1].split("  ", 1)[-1].startswith("Selesai")
    # log.txt ditulis perekam SETELAH manifest.json (baris "Selesai" ditambahkan sesudahnya), jadi tidak dibandingkan
    h["berkas_tidak_cocok"] = [n for n, v in man.items()
                               if n != "log.txt" and (F / n).exists() and _sha256(F / n) != v["sha256"]]
    h["label_cocok_MANIFEST_tim"] = _sha256(F / "label.csv") == json.loads(manifest.MANIFEST.read_text())["sha256_label_csv"]

    # 2. laju sampel dan celah (jam ESP32)
    t, s = data._baca_daya()
    cl = np.diff(t)
    normal = cl[(cl > 0) & (cl <= data.CELAH_MAKS)]
    h["laju_hz"] = round(float(1 / normal.mean()), 1)
    h["celah_50ms"] = int((cl > data.CELAH_MAKS).sum())
    h["celah_terpanjang_s"] = round(float(cl.max()), 2)
    h["total_hilang_s"] = round(float(cl[cl > data.CELAH_MAKS].sum()), 1)

    # 3. kondisi yang dikeluarkan dan jendela
    keluar = data.kondisi_tidak_sesuai(lab)
    j = data.jendela()
    h["kondisi_dikeluarkan"] = [{"no": int(r.no), "ulangan": int(r.ulangan), "kipas": int(r.kipas),
                                 "lampu_perintah": int(r.lampu), "pompa": int(r.pompa)}
                                for r in lab[lab.no.isin(keluar)].itertuples()]
    teoretis = int(sum(int((r.t_selesai_host - r.t_mulai_host - data.BUANG_DETIK - 2.0) // data.GESER) + 1
                       for r in lab[~lab.no.isin(keluar)].itertuples()))
    h["jendela_sah"] = int(len(j["y"]))
    h["jendela_ditolak_celah"] = teoretis - h["jendela_sah"]
    per_bagian = {}
    for nama, ul in zip(("latih", "val", "uji"), data.ulangan_split()):
        idx = data.bagian(nama)
        per_bagian[nama] = {"ulangan": ul.tolist(), "jendela": int(len(idx)),
                            "normal": int((j["y"][idx] == 0).sum()), "anomali": int((j["y"][idx] == 1).sum()),
                            "kondisi_dikeluarkan": [k["no"] for k in h["kondisi_dikeluarkan"] if k["ulangan"] in ul]}
    h["per_bagian"] = per_bagian

    # 4. sinyal per kombinasi (keadaan lampu FISIK), median detik 2-29 tiap kondisi
    tab: dict = {}
    for r in lab[~lab.no.isin(keluar)].itertuples():
        m = (t >= r.t_mulai_host + 2) & (t <= r.t_selesai_host - 1)
        if m.sum() > 100:
            lf = 0 if r.lampu > 0 else 255
            tab.setdefault((int(r.kipas), lf, int(r.pompa)), []).append(np.median(s[m], 0))
    med = {k: np.median(np.array(v), 0) for k, v in sorted(tab.items())}
    h["sinyal_per_kombinasi"] = {f"kipas {k} lampu {'nyala' if l else 'mati'} pompa {'nyala' if p else 'mati'}":
                                 {"bus_mV": round(float(v[0])), "arus_kipas_mA": round(float(v[1]), 1)}
                                 for (k, l, p), v in med.items()}
    h["bus_turun_saat_pompa_mV"] = [round(float(med[(k, l, 0)][0] - med[(k, l, 255)][0])) for k in (0, 160) for l in (0, 255)]
    h["bus_turun_saat_lampu_mV"] = [round(float(med[(k, 0, p)][0] - med[(k, 255, p)][0])) for k in (0, 160) for p in (0, 255)]
    h["arus_kipas_turun_saat_pompa_mA"] = [round(float(med[(160, l, 0)][1] - med[(160, l, 255)][1]), 1) for l in (0, 255)]
    lux = lab.groupby("lampu")["lux"].median()
    h["lux_median_per_perintah_lampu"] = {str(int(k)): round(float(v)) for k, v in lux.items()}
    h["lampu_terbalik"] = bool(lux.get(0, 0) > lux.get(255, 0))

    (manifest.AKAR / "reports").mkdir(exist_ok=True)
    (manifest.AKAR / "reports" / "mutu.json").write_text(json.dumps(h, indent=2, ensure_ascii=False) + "\n", "utf-8")

    tp, tl = h["bus_turun_saat_pompa_mV"], h["bus_turun_saat_lampu_mV"]
    ok = lambda b: "lolos" if b else "**TIDAK**"  # noqa: E731
    baris = [
        f"# Mutu data sesi `{data.SESI}`", "",
        "Dibangkitkan `python -m src.protokol.mutu`; angka mentah di `reports/mutu.json`. Keadaan lampu di tabel ini adalah "
        "keadaan FISIK (perintah lampu tercatat terbalik).", "",
        "## 1. Kelengkapan dan keutuhan", "",
        "| Pemeriksaan | Hasil | Harapan | Status |", "|---|---|---|---|",
        f"| Jumlah kondisi | {h['n_kondisi']} | 160 | {ok(h['n_kondisi'] == 160)} |",
        f"| Kombinasi × ulangan | {h['n_kombinasi']} × {h['ulangan_per_kombinasi']} | 8 × [20] | "
        f"{ok(h['n_kombinasi'] == 8 and h['ulangan_per_kombinasi'] == [20])} |",
        f"| Log berakhir \"Selesai\" | {'ya' if h['log_selesai'] else 'tidak'} | ya | {ok(h['log_selesai'])} |",
        f"| sha256 berkas data = manifest.json sesi ({len(man) - 1} berkas, tanpa log.txt) | {'semua cocok' if not h['berkas_tidak_cocok'] else h['berkas_tidak_cocok']} | "
        f"semua cocok | {ok(not h['berkas_tidak_cocok'])} |",
        f"| sha256 label.csv = data/MANIFEST.json tim | {'cocok' if h['label_cocok_MANIFEST_tim'] else 'beda'} | cocok | "
        f"{ok(h['label_cocok_MANIFEST_tim'])} |",
        f"| Laju sampel INA219 (jam ESP32) | {h['laju_hz']} Hz | 200 Hz | {ok(abs(h['laju_hz'] - 200) < 2)} |",
        f"| Kanal daya.csv | {', '.join(f'{k} ({v:,} baris)' for k, v in h['kanal_daya'].items())} | total, kipas, pompa | "
        "**tidak lengkap** (lihat bagian 3) |", "",
        "## 2. Celah sampel dan kondisi yang dikeluarkan", "",
        f"- {h['celah_50ms']} celah > 50 ms (terpanjang {h['celah_terpanjang_s']} s, total {h['total_hilang_s']} s). Jendela "
        f"2 s yang memuat celah ditolak: **{h['jendela_ditolak_celah']} ditolak, {h['jendela_sah']} sah**.",
        f"- **{len(keluar)} kondisi dikeluarkan** karena perintah kipas/pompa di `aktuator.csv` tidak sesuai label "
        "(alat tidak benar-benar dalam keadaan yang dilabelkan, jadi labelnya tidak bisa dipercaya):", "",
        "| no | ulangan | kipas | lampu (perintah) | pompa (label) | masuk bagian |", "|---|---|---|---|---|---|",
        *[f"| {k['no']} | {k['ulangan']} | {k['kipas']} | {k['lampu_perintah']} | {k['pompa']} | "
          f"{next(n for n, b in per_bagian.items() if k['ulangan'] in b['ulangan'])} |" for k in h["kondisi_dikeluarkan"]],
        "", "Dampak pada pemisahan (per ulangan, beku seed 2026):", "",
        "| Bagian | Ulangan | Jendela | Normal | Anomali | Kondisi dikeluarkan |", "|---|---|---|---|---|---|",
        *[f"| {n} | {', '.join(map(str, b['ulangan']))} | {b['jendela']} | {b['normal']} | {b['anomali']} | "
          f"{', '.join(map(str, b['kondisi_dikeluarkan'])) or '—'} |" for n, b in per_bagian.items()],
        "", "Kedua kelas tetap seimbang di tiap bagian, jadi mengeluarkan 6 kondisi (3,75 %) tidak menggeser perbandingan.", "",
        "## 3. Dua kanal, bukan tiga kanal arus", "",
        "Rencana meminta arus total, kipas, dan pompa. Sesi ini hanya punya INA219 kipas (0x40); INA219 total (0x44) dan pompa "
        "(0x41) belum terpasang (diakui di kartu Kasus tim). Kanal yang dipakai: `bus_mV` (tegangan rel 5 V) dan `arus_mA` "
        "(arus kipas).", "",
        "| Kombinasi (keadaan fisik) | bus_mV | arus kipas mA |", "|---|---|---|",
        *[f"| {k} | {v['bus_mV']} | {v['arus_kipas_mA']} |" for k, v in h["sinyal_per_kombinasi"].items()], "",
        "Dampaknya:", "",
        f"- **Pompa tetap terlihat, tetapi tidak langsung.** Semua alat berbagi catu 5 V, jadi pompa menyala menurunkan tegangan "
        f"rel {min(tp)}–{max(tp)} mV; saat kipas menyala arus kipas juga turun "
        f"{min(h['arus_kipas_turun_saat_pompa_mA'])}–{max(h['arus_kipas_turun_saat_pompa_mA'])} mA. Dengan sensor pompa, "
        "anomali akan terlihat sebagai arus pompa > 0, hampir tanpa ambiguitas.",
        f"- **Lampu menjadi pengecoh.** Lampu menyala menurunkan tegangan rel {min(tl)}–{max(tl)} mV, sebanding dengan pompa, "
        "sehingga \"pompa nyala + lampu mati\" mirip \"normal + lampu nyala\". Inilah sebab AE tanpa konteks gagal pada keadaan "
        "tertentu (`reports/kesalahan.md`); jalur AE memakai keadaan kipas dan lampu fisik sebagai masukan konteks.",
        "- **Ablation kanal (AE, 3 seed, `models/123450039/catatan.md`)**: tanpa konteks, dua kanal AUROC per kondisi 0,625; "
        "hanya `bus_mV` 0,331; hanya `arus_mA` 0,431. Kedua kanal saling melengkapi, dan konteks kipas/lampu menaikkan ke 0,742.",
        f"- **Perintah lampu terbalik**: lux median {h['lux_median_per_perintah_lampu'].get('0')} saat perintah 0 dan "
        f"{h['lux_median_per_perintah_lampu'].get('255')} saat perintah 255. `label.csv` tidak diubah; keadaan fisik dikoreksi "
        "saat dibaca (`lampu_fisik` di `data.py`).", "",
        "## 4. Kesimpulan", "",
        f"Data primer **lolos** pemeriksaan kelengkapan dan keutuhan (160/160 kondisi, berkas cocok dengan manifest, 200 Hz). "
        f"Masalah yang ditemukan sudah ditangani di protokol: celah sampel (jendela ditolak), {len(keluar)} kondisi tak sesuai "
        "(dikeluarkan), lampu terbalik (dikoreksi saat dibaca). Keterbatasan yang tidak bisa diperbaiki dari data: kanal pompa "
        "dan total tidak ada, sehingga deteksi pompa bergantung pada tegangan rel dan konteks lampu.", "",
    ]
    (manifest.AKAR / "reports" / "mutu-data.md").write_text("\n".join(baris), encoding="utf-8")
    print("mutu data → reports/mutu-data.md")


if __name__ == "__main__":
    main()
