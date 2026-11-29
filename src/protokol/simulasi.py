"""Data simulasi tim 23: jendela sintetis berformat SAMA dengan ``data.jendela()``.

Dipakai untuk menguji kerangka ``models/<nim>/run.py`` dan ``run_all.py --simulasi`` tanpa data meja
(tugas Sprint 1 "kerangka pada data simulasi"). Angkanya BUKAN pengukuran:

- 8 kombinasi rencana (kipas 0/160, lampu 0/255, pompa 0/255) x 20 ulangan, beberapa jendela per kondisi;
- tegangan rel turun bila kipas/lampu/pompa menyala, arus kipas naik bila kipas menyala, ditambah riak dan derau;
- ``lampu_perintah`` dibuat terbalik dari ``lampu_fisik``, sama seperti data meja asli.

Aktif lewat ``data.jendela()`` bila variabel lingkungan ``T23_SIMULASI=1`` (dipasang ``run_all.py --simulasi``).
"""
from __future__ import annotations

import numpy as np

FREKUENSI = 200
PANJANG = 400


def jendela(seed: int = 0, per_kondisi: int = 25) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    t = np.arange(PANJANG) / FREKUENSI
    X, meta, no = [], [], 0
    for ul in range(1, 21):
        for kp in (0, 160):
            for lp in (0, 255):
                for pp in (0, 255):
                    no += 1
                    for _ in range(per_kondisi):
                        bus = 5060 - 1.3 * kp - 0.7 * lp - 0.6 * pp + rng.normal(0, 8, PANJANG)
                        arus = (kp > 0) * (150 - 0.06 * pp + 30 * np.sin(2 * np.pi * 25 * t)) + rng.normal(0, 3, PANJANG)
                        X.append(np.stack([bus, arus]))
                        meta.append((no, ul, kp, lp, pp))
    m = np.array(meta, dtype=np.int64)
    return {"X": np.asarray(X, dtype=np.float32), "y": (m[:, 4] > 0).astype(np.int64), "no": m[:, 0],
            "ulangan": m[:, 1], "kipas": m[:, 2], "lampu_perintah": 255 - m[:, 3], "lampu_fisik": m[:, 3],
            "keluar": np.array([], dtype=np.int64)}
