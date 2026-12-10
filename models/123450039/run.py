"""Jalur AE (jalur utama Tim 23): autoencoder konvolusi 1-D untuk deteksi anomali konsumsi daya.

Pemilik: Feby Angelina (123450039).

    python models/123450039/run.py --seed 1                        # konfigurasi akhir Sprint 2
    python models/123450039/run.py --seed 1 --skor mse --nama ablation-skor-mse
    python models/123450039/run.py --seed 1 --tampilkan-level --nama ablation-tampilkan-level
    python models/123450039/run.py --seed 1 --tanpa-konteks --nama ablation-tanpa-konteks
    python models/123450039/run.py --seed 1 --kanal bus --nama ablation-kanal-bus      # / --kanal arus
    python models/123450039/run.py --seed 1 --final            # sprint terakhir: + data uji (SEKALI)

Sprint 2 (penyempurnaan, lihat catatan.md):
    --skor z-keadaan   skor = galat rekonstruksi (log) yang distandarkan per keadaan kipas x lampu
                       memakai rerata/simpangan skor normal latih di keadaan itu (konfigurasi akhir)
    --laten N          jumlah kanal bottleneck (bawaan 8)
    --nama NAMA        nama folder hasil untuk run pencarian, mis. cari-laten16

Ide: AE hanya melihat jendela NORMAL (pompa = 0) saat latih, sehingga pandai menyusun ulang pola
normal. Jendela saat pompa menyala tersusun ulang lebih buruk -> galat rekonstruksi (skor) besar.
Ambang = persentil 95 skor jendela normal latih (dipilih tanpa melihat contoh anomali).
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
from src.protokol import data  # noqa: E402  (protokol tim)

NIM = Path(__file__).resolve().parent.name
JALUR = "ae"


# ---- metrik tambahan (AUROC tidak dihitung penilai starter) ---------------------------
def auroc(y: np.ndarray, skor: np.ndarray) -> float:
    """AUROC berbasis peringkat (setara Mann-Whitney U), menangani nilai kembar."""
    y = np.asarray(y).astype(bool)
    n1, n0 = int(y.sum()), int((~y).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    urut = np.argsort(skor, kind="mergesort")
    peringkat = np.empty(len(skor), dtype=np.float64)
    s = np.asarray(skor)[urut]
    i = 0
    while i < len(s):                       # peringkat rata-rata untuk nilai kembar
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        peringkat[urut[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return float((peringkat[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def f1_anomali(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    tp = int(((p == 1) & (y == 1)).sum()); fp = int(((p == 1) & (y == 0)).sum())
    fn = int(((p == 0) & (y == 1)).sum()); tn = int(((p == 0) & (y == 0)).sum())
    pres = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * pres * rec / (pres + rec) if pres + rec else 0.0
    return {"f1_anomali": f1, "presisi": pres, "recall": rec, "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def auroc_kondisi(y: np.ndarray, skor: np.ndarray, no: np.ndarray) -> float:
    """Skor satu kondisi (30 s) = skor jendela tertinggi di kondisi itu."""
    u = np.unique(no)
    return auroc(np.array([y[no == k][0] for k in u]), np.array([skor[no == k].max() for k in u]))


# ---- model -----------------------------------------------------------------------------
def buat_model(c_masuk: int, c_keluar: int, dropout: float, laten: int = 8):
    import torch.nn as nn

    class AE(nn.Module):
        """Encoder: 400 -> 200 -> 100 -> 50 langkah; laten `laten` kanal x 50. Decoder: kebalikannya."""

        def __init__(self):
            super().__init__()
            self.enc = nn.Sequential(
                nn.Conv1d(c_masuk, 16, 7, stride=2, padding=3), nn.ReLU(), nn.Dropout(dropout),
                nn.Conv1d(16, 32, 5, stride=2, padding=2), nn.ReLU(), nn.Dropout(dropout),
                nn.Conv1d(32, 32, 5, stride=2, padding=2), nn.ReLU(),
                nn.Conv1d(32, laten, 3, padding=1),                  # bottleneck
            )
            self.dec = nn.Sequential(
                nn.ConvTranspose1d(laten, 32, 4, stride=2, padding=1), nn.ReLU(),
                nn.ConvTranspose1d(32, 16, 4, stride=2, padding=1), nn.ReLU(),
                nn.ConvTranspose1d(16, 16, 4, stride=2, padding=1), nn.ReLU(),
                nn.Conv1d(16, c_keluar, 7, padding=3),
            )

        def forward(self, x):
            return self.dec(self.enc(x))

    return AE()


# ---- persiapan masukan ------------------------------------------------------------------
def siapkan(X: np.ndarray, idx: np.ndarray, j: dict, kanal: list[int], konteks: bool,
            mu: np.ndarray, sd: np.ndarray, sembunyi_level: bool = False) -> np.ndarray:
    """Normalisasi per kanal (mu/sd dari data latih normal) + kanal konteks opsional.

    Konteks = keadaan kipas dan lampu FISIK (diketahui pengendali dari perintahnya sendiri);
    keadaan pompa TIDAK pernah dimasukkan karena itulah yang dideteksi.
    """
    z = (X[:, kanal] - mu[None, :, None]) / sd[None, :, None]
    if sembunyi_level:
        # Sprint 2: rerata tiap jendela dibuang dari MASUKAN (bentuk gelombang tetap ada). Target rekonstruksi
        # tetap sinyal lengkap, jadi level harus ditebak dari konteks kipas/lampu; turunnya tegangan karena
        # pompa tidak bisa lagi disalin dari masukan.
        # Susunan: [sinyal lengkap (target) | sinyal tanpa rerata | konteks]; model hanya melihat mulai kanal ke-c.
        z = np.concatenate([z, z - z.mean(axis=2, keepdims=True)], axis=1)
    if konteks:
        k = np.broadcast_to((j["kipas"][idx] > 0).astype(np.float32)[:, None, None], (len(idx), 1, z.shape[2]))
        l = np.broadcast_to((j["lampu_fisik"][idx] > 0).astype(np.float32)[:, None, None], (len(idx), 1, z.shape[2]))
        z = np.concatenate([z, k, l], axis=1)
    return z.astype(np.float32)


def skor_rekonstruksi(model, Z: np.ndarray, c_sinyal: int, o: int = 0) -> np.ndarray:
    """MSE rekonstruksi per jendela. Target = kanal [0, c_sinyal); masukan model = kanal mulai o."""
    import torch

    model.eval()
    hasil = []
    with torch.no_grad():
        for i in range(0, len(Z), 256):
            x = torch.from_numpy(Z[i:i + 256])
            r = model(x[:, o:])
            hasil.append(((r - x[:, :c_sinyal]) ** 2).mean(dim=(1, 2)).numpy())
    return np.concatenate(hasil)


# ---- skor ternormalisasi per keadaan (Sprint 2) ------------------------------------------
def kode_keadaan(j: dict, idx: np.ndarray) -> np.ndarray:
    """0..3 = keadaan kipas (mati/nyala) x lampu FISIK (mati/nyala); diketahui pengendali."""
    return (j["kipas"][idx] > 0).astype(int) * 2 + (j["lampu_fisik"][idx] > 0).astype(int)


def pembakuan_keadaan(skor_lat: np.ndarray, keadaan_lat: np.ndarray) -> dict[int, tuple[float, float]]:
    """Rerata dan simpangan log-skor jendela NORMAL latih untuk tiap keadaan (tanpa melihat anomali)."""
    ls = np.log(skor_lat + 1e-12)
    return {int(k): (float(ls[keadaan_lat == k].mean()), float(ls[keadaan_lat == k].std() + 1e-6))
            for k in np.unique(keadaan_lat)}


def skor_z(skor: np.ndarray, keadaan: np.ndarray, baku: dict[int, tuple[float, float]]) -> np.ndarray:
    ls = np.log(skor + 1e-12)
    m = np.array([baku[int(k)][0] for k in keadaan])
    s = np.array([baku[int(k)][1] for k in keadaan])
    return (ls - m) / s


# ---- data simulasi (uji kerangka tanpa data meja) ---------------------------------------
def jendela_simulasi(seed: int = 0) -> dict[str, np.ndarray]:
    """Jendela sintetis berformat SAMA dengan data.jendela() (lihat src/protokol/simulasi.py).

    Angkanya BUKAN pengukuran; dipakai hanya untuk memastikan kerangka run.py berjalan dan bentuk
    masukan/keluaran model sesuai. Sejak integrasi Sprint 1 pembangkitnya dipindah ke protokol tim
    agar semua jalur (dan run_all.py --simulasi) memakai data simulasi yang sama.
    """
    from src.protokol import simulasi
    return simulasi.jendela(seed)


def bagian_dari(j: dict, nama: str) -> np.ndarray:
    """Pemisahan per ulangan yang sama dengan protokol tim (data.ulangan_split)."""
    u = dict(zip(("latih", "val", "uji"), data.ulangan_split()))[nama]
    return np.flatnonzero(np.isin(j["ulangan"], u))


# ---- latih dan nilai ---------------------------------------------------------------------
def latih_dan_prediksi(a) -> tuple[np.ndarray, np.ndarray | None, dict]:
    import torch

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    torch.set_num_threads(max(1, torch.get_num_threads()))

    j = jendela_simulasi(a.seed) if a.simulasi else data.jendela()
    il, iv, iu = bagian_dari(j, "latih"), bagian_dari(j, "val"), bagian_dari(j, "uji")
    kanal = {"both": [0, 1], "bus": [0], "arus": [1]}[a.kanal]
    c_sinyal = len(kanal)

    # HANYA jendela normal latih yang dipakai untuk melatih AE (kekeliruan yang dihindari di panduan)
    il_normal = il[j["y"][il] == 0]
    mu = j["X"][il_normal][:, kanal].mean(axis=(0, 2))
    sd = j["X"][il_normal][:, kanal].std(axis=(0, 2)) + 1e-6

    Z_lat = siapkan(j["X"][il_normal], il_normal, j, kanal, a.konteks, mu, sd, a.sembunyi_level)
    o = c_sinyal if a.sembunyi_level else 0          # kanal pertama yang dilihat model
    model = buat_model(Z_lat.shape[1] - o, c_sinyal, a.dropout, a.laten)
    with torch.no_grad():
        contoh_keluaran = model(torch.from_numpy(Z_lat[:8, o:]))
    bentuk = {"jendela_mentah": list(j["X"].shape), "masukan_model": list(Z_lat[:8, o:].shape),
              "keluaran_model": list(contoh_keluaran.shape), "target_rekonstruksi": [8, c_sinyal, Z_lat.shape[2]]}
    print("Bentuk jendela mentah   :", bentuk["jendela_mentah"], "(N, kanal sinyal, sampel)")
    print("Bentuk masukan model    :", bentuk["masukan_model"], "(batch, kanal sinyal + konteks, sampel)")
    print("Bentuk keluaran model   :", bentuk["keluaran_model"], "(batch, kanal sinyal, sampel) = rekonstruksi")
    assert list(contoh_keluaran.shape) == bentuk["target_rekonstruksi"], "keluaran harus sama bentuk dengan sinyal masukan"
    opt = torch.optim.Adam(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)

    gen = torch.Generator().manual_seed(a.seed)
    Xt = torch.from_numpy(Z_lat)
    riwayat = []
    for ep in range(a.epoch):
        model.train()
        urut = torch.randperm(len(Xt), generator=gen)
        total = 0.0
        for i in range(0, len(Xt), a.batch):
            x = Xt[urut[i:i + a.batch]]
            loss = ((model(x[:, o:]) - x[:, :c_sinyal]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(x)
        riwayat.append(total / len(Xt))

    # skor dua cara: (1) MSE mentah, (2) log-MSE dibakukan per keadaan kipas x lampu (Sprint 2).
    # Ambang: persentil 95 skor jendela normal latih (tanpa melihat anomali / validasi / uji).
    mse_lat = skor_rekonstruksi(model, Z_lat, c_sinyal, o)
    baku = pembakuan_keadaan(mse_lat, kode_keadaan(j, il_normal))
    Z_val = siapkan(j["X"][iv], iv, j, kanal, a.konteks, mu, sd, a.sembunyi_level)
    mse_val = skor_rekonstruksi(model, Z_val, c_sinyal, o)
    skor_semua = {"mse": (mse_lat, mse_val),
                  "z-keadaan": (skor_z(mse_lat, kode_keadaan(j, il_normal), baku),
                                skor_z(mse_val, kode_keadaan(j, iv), baku))}
    skor_lat, skor_val = skor_semua[a.skor]
    ambang = float(np.percentile(skor_lat, 95))
    pred_val = (skor_val > ambang).astype(np.int64)
    y_val = j["y"][iv]

    # rincian AUROC per keadaan kipas x lampu fisik (untuk analisis kesalahan)
    per_keadaan = {}
    for kp in (0, 160):
        for lp in (0, 255):
            m = (j["kipas"][iv] == kp) & (j["lampu_fisik"][iv] == lp)
            per_keadaan[f"kipas{kp}_lampu{lp}"] = round(auroc_kondisi(y_val[m], skor_val[m], j["no"][iv][m]), 4)

    # latensi satu jendela (batch 1) di CPU
    model.eval()
    x1 = torch.from_numpy(Z_val[:1, o:])
    with torch.no_grad():
        for _ in range(20):
            model(x1)
        t0 = time.perf_counter()
        for _ in range(200):
            model(x1)
    latensi_ms = (time.perf_counter() - t0) / 200 * 1000

    tambahan = {
        "sumber_data": "simulasi sintetis" if a.simulasi else data.SESI,
        "bentuk": bentuk,
        "konfigurasi": {"kanal": a.kanal, "konteks": a.konteks, "sembunyi_level": a.sembunyi_level, "skor": a.skor, "laten": a.laten, "epoch": a.epoch,
                        "lr": a.lr, "weight_decay": a.weight_decay, "dropout": a.dropout, "batch": a.batch},
        "ulangan": {k: v.tolist() for k, v in zip(("latih", "val", "uji"), data.ulangan_split())},
        "n_latih_normal": int(len(il_normal)), "n_val": int(len(iv)),
        "ambang": ambang,
        "auroc_jendela": round(auroc(y_val, skor_val), 4),
        "auroc_kondisi": round(auroc_kondisi(y_val, skor_val, j["no"][iv]), 4),
        # pembanding dua cara skor pada model yang sama (dipakai memilih konfigurasi di catatan.md)
        "auroc_kondisi_per_skor": {k: round(auroc_kondisi(y_val, v[1], j["no"][iv]), 4) for k, v in skor_semua.items()},
        **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in f1_anomali(y_val, pred_val).items()},
        "auroc_kondisi_per_keadaan": per_keadaan,
        "n_parameter": int(sum(p.numel() for p in model.parameters())),
        "latensi_ms": round(latensi_ms, 3),
        "loss_latih_akhir": round(riwayat[-1], 5),
        "_skor_val": skor_val.astype(np.float32),
        # Untuk purwarupa (purwarupa/run.py): cara mengulang praproses dan skor di luar skrip ini
        "praproses": {"kanal": kanal, "mu": [float(v) for v in mu], "sd": [float(v) for v in sd],
                      "sembunyi_level": a.sembunyi_level, "konteks": a.konteks,
                      "urutan_masukan": ("sinyal tanpa rerata per jendela, lalu kipas>0, lampu_fisik>0"
                                         if a.sembunyi_level else "sinyal, lalu kipas>0, lampu_fisik>0"),
                      "keadaan": "kode = 2*(kipas>0) + (lampu_fisik>0)",
                      "skor": a.skor,
                      "pembakuan_keadaan": {str(k): [m, sd_] for k, (m, sd_) in baku.items()}},
    }

    # ukuran ONNX (KB), bila paket onnx tersedia
    try:
        import warnings
        warnings.filterwarnings("ignore", category=DeprecationWarning)
        out_dir = AKAR / "results" / NIM
        out_dir.mkdir(parents=True, exist_ok=True)
        jalur_onnx = out_dir / "_model.onnx"
        torch.onnx.export(model, x1, str(jalur_onnx), input_names=["x"], output_names=["r"],
                          dynamic_axes={"x": {0: "n"}, "r": {0: "n"}}, dynamo=False)
        tambahan["ukuran_onnx_kb"] = round(jalur_onnx.stat().st_size / 1024, 1)
    except Exception as e:  # onnx belum terpasang: tidak menggagalkan run
        tambahan["ukuran_onnx_kb"] = None
        tambahan["catatan_onnx"] = type(e).__name__

    pred_test = None
    if a.final:
        Z_uji = siapkan(j["X"][iu], iu, j, kanal, a.konteks, mu, sd, a.sembunyi_level)
        mse_uji = skor_rekonstruksi(model, Z_uji, c_sinyal, o)
        skor_uji = skor_z(mse_uji, kode_keadaan(j, iu), baku) if a.skor == "z-keadaan" else mse_uji
        pred_test = (skor_uji > ambang).astype(np.int64)
    return pred_val, pred_test, tambahan


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--final", action="store_true", help="sprint terakhir: evaluasi data uji sekali")
    ap.add_argument("--perangkat", default="cpu laptop")
    ap.add_argument("--kanal", choices=["both", "bus", "arus"], default="both")
    ap.add_argument("--tanpa-konteks", dest="konteks", action="store_false",
                    help="ablation: tanpa keadaan kipas & lampu fisik sebagai masukan (bawaan: dengan konteks)")
    ap.add_argument("--skor", choices=["mse", "z-keadaan"], default="z-keadaan",
                    help="cara skor anomali (bawaan Sprint 2: z-keadaan; Sprint 1: mse)")
    ap.add_argument("--laten", type=int, default=8, help="jumlah kanal bottleneck")
    ap.add_argument("--tampilkan-level", dest="sembunyi_level", action="store_false",
                    help="ablation: rerata jendela ikut masuk ke model (Sprint 1); bawaan Sprint 2: level disembunyikan")
    ap.add_argument("--nama", default=None, help="nama folder hasil (bawaan: utama / ablation-...)")
    ap.add_argument("--epoch", type=int, default=40)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--simulasi", action="store_true",
                    help="uji kerangka pada data sintetis (tidak menulis metrics.json resmi)")
    a = ap.parse_args()

    # konfigurasi utama dipilih dari validasi Sprint 1 (lihat catatan.md): 2 kanal + konteks
    nama = a.nama or ("utama" if (a.kanal == "both" and a.konteks and a.skor == "z-keadaan") else
                      f"ablation-{a.kanal}{'' if a.konteks else '-tanpa-konteks'}{'-skor-mse' if a.skor == 'mse' else ''}")
    t0 = time.time()
    pred_val, pred_test, tambahan = latih_dan_prediksi(a)
    durasi = time.time() - t0

    if a.simulasi:
        # penilai resmi memakai label data meja, jadi hasil simulasi disimpan terpisah
        sim = AKAR / "results" / NIM / "simulasi"
        sim.mkdir(parents=True, exist_ok=True)
        tambahan.pop("_skor_val")
        (sim / f"seed{a.seed}.json").write_text(json.dumps({"seed": a.seed, "durasi_detik": round(durasi, 1), **tambahan},
                                                           indent=2) + "\n", encoding="utf-8")
        print(f"[simulasi seed {a.seed}] selesai {durasi:.0f} s | AUROC kondisi {tambahan['auroc_kondisi']} | "
              f"jendela val {tambahan['n_val']} -> results/{NIM}/simulasi/seed{a.seed}.json")
        return

    out = AKAR / "results" / NIM
    sub = out / nama / f"seed{a.seed}"
    sub.mkdir(parents=True, exist_ok=True)
    np.save(sub / "pred_val.npy", pred_val)
    np.save(sub / "skor_val.npy", tambahan.pop("_skor_val"))    # skor anomali per jendela (AUROC di run_all.py)
    (sub / "tambahan.json").write_text(json.dumps({"seed": a.seed, **tambahan}, indent=2) + "\n", encoding="utf-8")

    perintah = [sys.executable, "-m", "src.common.evaluate", "--nim", NIM, "--model", JALUR, "--seed", str(a.seed),
                "--pred-val", str(sub / "pred_val.npy"), "--durasi", f"{durasi:.1f}", "--perangkat", a.perangkat,
                "--out", str(sub / "metrics.json")]
    if pred_test is not None:
        np.save(sub / "pred_test.npy", pred_test)
        perintah += ["--pred-test", str(sub / "pred_test.npy")]
    subprocess.run(perintah, check=True, cwd=AKAR)
    # berkas utama (diperiksa Local Runner, dibaca run_all.py) = run konfigurasi utama terakhir;
    # run ablation/pencarian tidak menimpanya (Sprint 1: pred_val/skor_val ikut tertimpa ablation)
    if nama == "utama":
        for berkas in ("metrics.json", "pred_val.npy", "skor_val.npy", "tambahan.json") + (
                ("pred_test.npy",) if pred_test is not None else ()):
            (out / berkas).write_bytes((sub / berkas).read_bytes())
    print(f"[{nama} seed {a.seed}] AUROC kondisi {tambahan['auroc_kondisi']} | AUROC jendela "
          f"{tambahan['auroc_jendela']} | F1 anomali {tambahan['f1_anomali']} | {durasi:.0f} s")


if __name__ == "__main__":
    main()
