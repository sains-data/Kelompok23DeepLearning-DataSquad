"""Pembanding non-DL tim 23: Isolation Forest pada fitur statistik, dilatih HANYA dengan jendela normal.

    python models/non-dl/run.py --seed 1 [--final]

Fitur per kanal (bus_mV, arus_mA): rata-rata, simpangan, min, maks, rentang, kuartil, IQR, RMS, rata-rata
|selisih|, ditambah korelasi tegangan-arus (``ekstrak_fitur``, disusun Arielva). Skor anomali = -decision_function.

Perbaikan integrasi Sprint 1 (review PR #7):
- ambang = persentil 95 skor jendela NORMAL data latih, sama seperti jalur AE. Versi awal memilih ambang dengan F1
  terbaik pada label validasi, sehingga F1 validasinya optimis dan tidak berlaku di purwarupa;
- hasil ditulis ke ``results/non-dl/`` lewat penilai starter ``src.common.evaluate`` (skema metrik/seed/data_hash/
  perangkat/durasi). Versi awal menimpa ``results/baseline/`` milik baseline starter;
- ``random_state`` mengikuti ``--seed``; data uji hanya dengan ``--final`` (sprint terakhir, sekali).

Sprint 2 (tugas #23, saran pembimbing: perbaiki fitur level ``bus_mV``, bandingkan adil ke AE):
- satu Isolation Forest PER KEADAAN kipas x lampu fisik (keadaan diketahui pengendali, sama dengan konteks AE),
  dilatih hanya pada jendela normal latih keadaan itu. Level ``bus_mV`` tiap jendela lalu dibandingkan dengan level
  normal keadaannya sendiri, bukan dengan semua keadaan sekaligus;
- skor tiap keadaan dibakukan dengan rerata/simpangan skor normal latih keadaan itu, lalu satu ambang p95.

    python models/non-dl/run.py --seed 1                          # akhir Sprint 2: per keadaan, fitur tegangan rel
    python models/non-dl/run.py --seed 1 --kanal both --nama ablation-dua-kanal
    python models/non-dl/run.py --seed 1 --tanpa-keadaan --nama ablation-tanpa-keadaan
    python models/non-dl/run.py --seed 1 --kanal arus --nama ablation-kanal-arus
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

AKAR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(AKAR))
from src.protokol import data  # noqa: E402

FOLDER = Path(__file__).resolve().parent.name     # "non-dl"
AMBANG_PERSENTIL = 95


def ekstrak_fitur(X: np.ndarray) -> np.ndarray:
    """Ubah X [N, C, 400] menjadi fitur statistik [N, F] (11 per kanal + korelasi bila C = 2)."""
    fitur = []

    for jendela in X:
        baris = []

        for kanal in jendela:
            q25, median, q75 = np.percentile(
                kanal, [25, 50, 75]
            )

            baris.extend([
                np.mean(kanal),
                np.std(kanal),
                np.min(kanal),
                np.max(kanal),
                np.ptp(kanal),
                median,
                q25,
                q75,
                q75 - q25,
                np.sqrt(np.mean(kanal ** 2)),
                np.mean(np.abs(np.diff(kanal))),
            ])

        # Korelasi antara tegangan dan arus (hanya bila kedua kanal dipakai)
        if len(jendela) == 2:
            korelasi = np.corrcoef(jendela[0], jendela[1])[0, 1]
            if not np.isfinite(korelasi):
                korelasi = 0.0
            baris.append(korelasi)
        fitur.append(baris)

    return np.asarray(fitur, dtype=np.float64)



def main() -> None:
    from sklearn.ensemble import IsolationForest

    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--final", action="store_true", help="sprint terakhir: evaluasi data uji sekali")
    ap.add_argument("--perangkat", default="cpu laptop")
    ap.add_argument("--kanal", choices=["both", "bus", "arus"], default="bus",
                    help="bawaan Sprint 2: fitur tegangan rel saja (lihat catatan.md)")
    ap.add_argument("--tanpa-keadaan", dest="per_keadaan", action="store_false",
                    help="ablation: satu forest untuk semua keadaan (Sprint 1)")
    ap.add_argument("--n-estimators", type=int, default=300)
    ap.add_argument("--nama", default=None, help="nama folder hasil (bawaan: utama)")
    a = ap.parse_args()
    nama = a.nama or "utama"

    t0 = time.time()
    # ---- data dan fitur (urutan jendela sama dengan data.muat) ----
    j = data.jendela()
    il, iv, iu = data.bagian("latih"), data.bagian("val"), data.bagian("uji")
    kanal = {"both": [0, 1], "bus": [0], "arus": [1]}[a.kanal]
    pakai = np.concatenate([il, iv] + ([iu] if a.final else []))
    F = np.zeros((len(j["y"]), 11 * len(kanal) + (len(kanal) == 2)))
    F[pakai] = ekstrak_fitur(j["X"][pakai][:, kanal])
    keadaan = (j["kipas"] > 0).astype(int) * 2 + (j["lampu_fisik"] > 0).astype(int)
    if not a.per_keadaan:
        keadaan = np.zeros_like(keadaan)
    il_n = il[j["y"][il] == 0]                                # hanya jendela normal latih

    # ---- satu forest per keadaan; skor dibakukan dari skor normal latih keadaan itu ----
    skor = np.zeros(len(j["y"]))
    for k in np.unique(keadaan[il_n]):
        latih_k = il_n[keadaan[il_n] == k]
        model = IsolationForest(n_estimators=a.n_estimators, contamination="auto",
                                random_state=a.seed, n_jobs=1).fit(F[latih_k])
        s_lat = -model.decision_function(F[latih_k])
        idx = pakai[keadaan[pakai] == k]
        skor[idx] = (-model.decision_function(F[idx]) - s_lat.mean()) / (s_lat.std() + 1e-9)
    ambang = float(np.percentile(skor[il_n], AMBANG_PERSENTIL))
    skor_val, y_val = skor[iv], j["y"][iv]
    pred_val = (skor_val > ambang).astype(np.int64)
    pred_test = (skor[iu] > ambang).astype(np.int64) if a.final else None
    durasi = time.time() - t0

    # ---- metrik tim (AUROC per kondisi dihitung seragam juga oleh run_all.py) ----
    sys.path.insert(0, str(AKAR))
    from run_all import auroc, auroc_kondisi
    tp = int(((pred_val == 1) & (y_val == 1)).sum())
    fp = int(((pred_val == 1) & (y_val == 0)).sum())
    fn = int(((pred_val == 0) & (y_val == 1)).sum())
    per_keadaan = {}
    for kp in (0, 160):
        for lp in (0, 255):
            m = (j["kipas"][iv] == kp) & (j["lampu_fisik"][iv] == lp)
            per_keadaan[f"kipas{kp}_lampu{lp}"] = round(auroc_kondisi(y_val[m], skor_val[m], j["no"][iv][m]), 4)
    tambahan = {"jalur": "non-dl", "model": "IsolationForest", "seed": a.seed, "nama": nama,
                "konfigurasi": {"kanal": a.kanal, "per_keadaan": a.per_keadaan, "n_estimators": a.n_estimators},
                "n_fitur": int(F.shape[1]), "n_latih_normal": int(len(il_n)),
                "ambang": round(ambang, 6), "ambang_dari": f"persentil {AMBANG_PERSENTIL} skor normal latih",
                "auroc_kondisi": round(auroc_kondisi(y_val, skor_val, j["no"][iv]), 4),
                "auroc_jendela": round(auroc(y_val, skor_val), 4),
                "f1_anomali": round(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn), 4),
                "alarm_palsu_val": fp, "n_normal_val": int((y_val == 0).sum()),
                "auroc_kondisi_per_keadaan": per_keadaan, "durasi_detik": round(durasi, 2)}

    # ---- simpan per konfigurasi; berkas utama hanya dari konfigurasi akhir ----
    out = AKAR / "results" / FOLDER
    sub = out / nama / f"seed{a.seed}"
    sub.mkdir(parents=True, exist_ok=True)
    np.save(sub / "pred_val.npy", pred_val)
    np.save(sub / "skor_val.npy", skor_val.astype(np.float32))
    (sub / "tambahan.json").write_text(json.dumps(tambahan, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    perintah = [sys.executable, "-m", "src.common.evaluate", "--nim", FOLDER, "--model", "non-dl-iforest",
                "--seed", str(a.seed), "--pred-val", str(sub / "pred_val.npy"), "--durasi", f"{durasi:.1f}",
                "--perangkat", a.perangkat, "--out", str(sub / "metrics.json")]
    if pred_test is not None:
        np.save(sub / "pred_test.npy", pred_test)
        perintah += ["--pred-test", str(sub / "pred_test.npy")]
    subprocess.run(perintah, check=True, cwd=AKAR)
    if nama == "utama":
        for berkas in ("metrics.json", "pred_val.npy", "skor_val.npy", "tambahan.json") + (
                ("pred_test.npy",) if pred_test is not None else ()):
            (out / berkas).write_bytes((sub / berkas).read_bytes())
    print(f"[{nama} seed {a.seed}] AUROC kondisi {tambahan['auroc_kondisi']} | AUROC jendela "
          f"{tambahan['auroc_jendela']} | F1 anomali {tambahan['f1_anomali']} | alarm palsu {fp}")


if __name__ == "__main__":
    main()
