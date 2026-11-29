"""Tes protokol tim 23: pemisahan tidak bocor, bentuk data, dan mode simulasi.

    python -m pytest -q
"""
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

AKAR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AKAR))
from src.protokol import data, simulasi  # noqa: E402


def test_ulangan_tidak_bocor_dan_lengkap():
    lat, val, uji = data.ulangan_split()
    assert (len(lat), len(val), len(uji)) == (10, 3, 7)
    assert not (set(lat) & set(val)) and not (set(lat) & set(uji)) and not (set(val) & set(uji))
    assert sorted([*lat, *val, *uji]) == list(range(1, 21))


def test_simulasi_berformat_sama_dengan_data_meja():
    j = simulasi.jendela(per_kondisi=2)
    assert j["X"].shape == (160 * 2, 2, data.PANJANG)
    assert set(j) >= {"X", "y", "no", "ulangan", "kipas", "lampu_perintah", "lampu_fisik", "keluar"}
    assert (j["lampu_perintah"] == 255 - j["lampu_fisik"]).all()      # perintah lampu terbalik seperti sesi asli


def test_mode_simulasi_lewat_variabel_lingkungan(monkeypatch):
    monkeypatch.setenv("T23_SIMULASI", "1")
    monkeypatch.setenv("T23_SIMULASI_PER_KONDISI", "2")
    Xtr, ytr, Xva, yva, Xte, yte = data.muat()
    assert Xtr.shape[1:] == (2, data.PANJANG) and len(Xtr) == 10 * 8 * 2
    assert set(ytr.tolist()) == {0, 1}


nyata = pytest.mark.skipif(not data.FOLDER.exists() or os.environ.get("T23_SIMULASI") == "1",
                           reason=f"data/{data.SESI}/ belum ada")


@nyata
def test_data_meja_bentuk_dan_kondisi_dikeluarkan():
    Xtr, ytr, Xva, yva, Xte, yte = data.muat()
    assert Xtr.shape[1:] == (2, 400) and (len(Xtr), len(Xva), len(Xte)) == (1754, 518, 1171)
    j = data.jendela()
    assert j["keluar"].tolist() == [12, 32, 46, 86, 136, 153]
    assert not np.isin(j["no"], j["keluar"]).any()
    for y in (ytr, yva, yte):
        assert set(y.tolist()) == {0, 1}


@nyata
def test_data_hash_sesuai_metrics_tim():
    from src.common import manifest, split
    assert manifest.data_hash(f"split:{split.SEED_SPLIT}".encode()) == "f232927dd68ea75affe1962704e487fd"
