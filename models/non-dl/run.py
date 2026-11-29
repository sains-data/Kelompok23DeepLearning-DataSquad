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
    """Ubah X [N, 2, 400] menjadi fitur statistik [N, F]."""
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

        # Korelasi antara tegangan dan arus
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
    a = ap.parse_args()

    t0 = time.time()
    X_train, y_train, X_val, y_val, X_test, _ = data.muat()
    F_normal = ekstrak_fitur(X_train)[y_train == 0]          # hanya jendela normal latih
    model = IsolationForest(n_estimators=300, max_samples="auto", contamination="auto",
                            random_state=a.seed, n_jobs=1).fit(F_normal)
    skor_normal = -model.decision_function(F_normal)
    ambang = float(np.percentile(skor_normal, AMBANG_PERSENTIL))

    skor_val = -model.decision_function(ekstrak_fitur(X_val))
    pred_val = (skor_val > ambang).astype(np.int64)
    pred_test = None
    if a.final:
        pred_test = (-model.decision_function(ekstrak_fitur(X_test)) > ambang).astype(np.int64)
    durasi = time.time() - t0

    out = AKAR / "results" / FOLDER
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "pred_val.npy", pred_val)
    np.save(out / "skor_val.npy", skor_val.astype(np.float32))
    tp = int(((pred_val == 1) & (y_val == 1)).sum())
    fp = int(((pred_val == 1) & (y_val == 0)).sum())
    fn = int(((pred_val == 0) & (y_val == 1)).sum())
    tambahan = {"jalur": "non-dl", "model": "IsolationForest", "seed": a.seed, "n_estimators": 300,
                "n_fitur": int(F_normal.shape[1]), "n_latih_normal": int(len(F_normal)),
                "ambang": round(ambang, 6), "ambang_dari": f"persentil {AMBANG_PERSENTIL} skor normal latih",
                "f1_anomali": round(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn), 4),
                "alarm_palsu_val": fp, "n_normal_val": int((y_val == 0).sum()), "durasi_detik": round(durasi, 2)}
    (out / "tambahan.json").write_text(json.dumps(tambahan, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    perintah = [sys.executable, "-m", "src.common.evaluate", "--nim", FOLDER, "--model", "non-dl-iforest",
                "--seed", str(a.seed), "--pred-val", str(out / "pred_val.npy"), "--durasi", f"{durasi:.1f}",
                "--perangkat", a.perangkat]
    if pred_test is not None:
        np.save(out / "pred_test.npy", pred_test)
        perintah += ["--pred-test", str(out / "pred_test.npy")]
    subprocess.run(perintah, check=True, cwd=AKAR)


if __name__ == "__main__":
    main()
