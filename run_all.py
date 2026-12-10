"""Satu perintah reproduksi tim 23.

    python run_all.py [--seeds 1 2 3] [--final] [--hanya <folder> ...]
    python run_all.py --simulasi            # uji kerangka semua jalur pada data simulasi (hasil asli tidak disentuh)
    python run_all.py --rakit-saja          # hanya merakit tabel dari results/ yang ada (seed terakhir saja)

Menjalankan baseline starter dan ``models/<folder>/run.py`` setiap anggota untuk tiap seed, lalu merakit
``reports/hasil_komparasi.md`` (tabel komparasi) dan ``reports/kesalahan.md`` (AUROC per keadaan kipas x lampu).

AUROC dihitung DI SINI dengan cara yang sama untuk semua jalur, dari skor anomali per jendela validasi yang
disimpan tiap run: ``skor_val.npy`` (AE, Isolation Forest), ``prob_val.npy`` (RNN, Transformer), atau kolom
kelas 1 dari ``pred_val.npy`` berbentuk [N, 2] (CNN). AUROC per kondisi = skor jendela tertinggi dalam satu
kondisi 30 s (metrik utama, PROTOKOL.md); AUROC per jendela juga dilaporkan.

Perubahan dari starter:
- baseline dipanggil sebagai ``src.common.baseline`` (starter menulis ``baseline_mlp``, modul itu tidak ada);
- AUROC per kondisi/jendela, F1 anomali, rata-rata ± simpangan bila lebih dari satu seed;
- ``--simulasi``: semua jalur dijalankan di salinan sementara repo dengan ``T23_SIMULASI=1`` dan manifest
  berisi berkas simulasi, sehingga ``results/`` asli tidak tertimpa; ringkasan ke ``reports/simulasi-run-all.md``.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

AKAR = Path(__file__).resolve().parent
LABEL_JALUR = {"123450017": "CNN 1-D (Nayla)", "123450025": "RNN GRU (Daffa)", "123450039": "AE anomali (Feby)",
               "123450105": "Transformer (Arielva)", "non-dl": "Isolation Forest", "baseline": "Baseline starter"}
TANPA_ANOMALI_SAAT_LATIH = {"123450039", "non-dl"}


def jalankan(perintah: list[str], cwd: Path = AKAR, env: dict | None = None) -> None:
    print("$", " ".join(perintah), flush=True)
    subprocess.run(perintah, check=True, cwd=cwd, env=env)


def daftar_model(akar: Path, hanya: list[str] | None) -> list[str]:
    return sorted(p.name for p in (akar / "models").iterdir() if p.is_dir() and (p / "run.py").exists()
                  and p.name != "TEMPLATE" and (hanya is None or p.name in hanya))


# ---- metrik tim (sama untuk semua jalur) --------------------------------------------------------
def auroc(y: np.ndarray, skor: np.ndarray) -> float:
    """AUROC berbasis peringkat (Mann-Whitney), nilai seri diberi peringkat rata-rata."""
    y = np.asarray(y).astype(int)
    skor = np.asarray(skor, dtype=np.float64)
    n1, n0 = int(y.sum()), int((1 - y).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    urut = np.argsort(skor, kind="mergesort")
    s = skor[urut]
    pk = np.empty(len(s))
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        pk[i:j + 1] = (i + j) / 2 + 1
        i = j + 1
    peringkat = np.empty(len(s))
    peringkat[urut] = pk
    return float((peringkat[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def auroc_kondisi(y: np.ndarray, skor: np.ndarray, no: np.ndarray) -> float:
    u = np.unique(no)
    return auroc(np.array([y[no == k][0] for k in u]), np.array([skor[no == k].max() for k in u]))


def skor_anomali(folder: Path) -> np.ndarray | None:
    for nama in ("skor_val.npy", "prob_val.npy"):
        if (folder / nama).exists():
            return np.load(folder / nama).astype(np.float64).ravel()
    if (folder / "pred_val.npy").exists():
        p = np.load(folder / "pred_val.npy")
        if p.ndim == 2 and p.shape[1] == 2:
            return p[:, 1].astype(np.float64)
    return None


def metrik_tim(folder: Path, akar: Path = AKAR) -> dict:
    """AUROC per kondisi/jendela, F1 anomali, dan AUROC per keadaan dari hasil satu run."""
    sys.path.insert(0, str(akar))
    from src.protokol import data
    j = data.jendela()
    iv = data.bagian("val")
    y, no = j["y"][iv], j["no"][iv]
    hasil: dict = {}
    s = skor_anomali(folder)
    if s is not None and len(s) == len(iv):
        hasil["auroc_kondisi"] = auroc_kondisi(y, s, no)
        hasil["auroc_jendela"] = auroc(y, s)
        hasil["per_keadaan"] = {}
        for kp in (0, 160):
            for lp in (0, 255):
                m = (j["kipas"][iv] == kp) & (j["lampu_fisik"][iv] == lp)
                hasil["per_keadaan"][f"kipas {kp}, lampu {'nyala' if lp else 'mati'}"] = auroc_kondisi(y[m], s[m], no[m])
    p = np.load(folder / "pred_val.npy")
    p = p.argmax(1) if p.ndim == 2 else p.astype(int)
    tp, fp, fn = int(((p == 1) & (y == 1)).sum()), int(((p == 1) & (y == 0)).sum()), int(((p == 0) & (y == 1)).sum())
    hasil["f1_anomali"] = 0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn)
    return hasil


def ringkas(nilai: list[float]) -> str:
    nilai = [v for v in nilai if v == v]
    if not nilai:
        return "—"
    if len(nilai) == 1:
        return f"{nilai[0]:.3f}"
    return f"{statistics.mean(nilai):.3f} ± {statistics.stdev(nilai):.3f}"


def baca_metrics(akar: Path, nama: str) -> dict:
    return json.loads((akar / "results" / nama / "metrics.json").read_text("utf-8"))


# ---- rakit laporan ------------------------------------------------------------------------------
def rakit(per_seed: dict[str, list[dict]], akar: Path = AKAR) -> None:
    for d in sorted((akar / "results").iterdir()):        # folder yang tidak dijalankan kali ini
        if d.is_dir() and (d / "metrics.json").exists() and d.name not in per_seed:
            m = baca_metrics(akar, d.name)
            per_seed[d.name] = [{"metrics": m, **(metrik_tim(d, akar) if d.name != "baseline" else {})}]

    urutan = ["123450039", "non-dl", "123450017", "123450025", "123450105", "baseline"]
    urutan += [n for n in sorted(per_seed) if n not in urutan]
    baris = ["| Jalur | Folder | Lihat anomali saat latih? | seed | AUROC per kondisi | AUROC per jendela | "
             "F1 anomali | val_acc | val_macro_f1 | durasi (s) |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    keadaan = ["| Jalur | " + " | ".join(f"kipas {k}, lampu {l}" for k in (0, 160) for l in ("mati", "nyala")) + " |",
               "|---|---|---|---|---|"]
    for nama in urutan:
        if nama not in per_seed:
            continue
        daftar = per_seed[nama]
        ms = [h["metrics"] for h in daftar]
        lihat = "tidak" if nama in TANPA_ANOMALI_SAAT_LATIH else "ya"
        baris.append(
            f"| {LABEL_JALUR.get(nama, nama)} | `{nama}` | {lihat} | {','.join(str(m['seed']) for m in ms)} | "
            f"{ringkas([h.get('auroc_kondisi', float('nan')) for h in daftar])} | "
            f"{ringkas([h.get('auroc_jendela', float('nan')) for h in daftar])} | "
            f"{ringkas([h.get('f1_anomali', float('nan')) for h in daftar])} | "
            f"{ringkas([m['metrik']['val_acc'] for m in ms])} | {ringkas([m['metrik']['val_macro_f1'] for m in ms])} | "
            f"{statistics.mean(m.get('durasi_detik', 0) for m in ms):.0f} |")
        if "per_keadaan" in daftar[-1]:
            pk = daftar[-1]["per_keadaan"]
            keadaan.append(f"| {LABEL_JALUR.get(nama, nama)} | " + " | ".join(f"{v:.3f}" for v in pk.values()) + " |")

    sys.path.insert(0, str(akar))
    from src.protokol import data
    lat, val, uji = data.ulangan_split()
    (akar / "reports").mkdir(exist_ok=True)
    teks = [
        "# Hasil komparasi (dibangkitkan `python run_all.py`)", "",
        f"Data sesi `{data.SESI}`. Validasi = ulangan {', '.join(map(str, val))} ({len(data.bagian('val'))} jendela). "
        f"Uji (ulangan {', '.join(map(str, uji))}) belum disentuh.", "",
        *baris, "",
        "Cara membaca:",
        "- Metrik utama: AUROC per kondisi (skor kondisi = skor jendela tertinggi dalam kondisi 30 s).",
        "- Bandingkan dalam kelompok yang sama. AE dan Isolation Forest tidak pernah melihat pompa menyala saat latih "
        "(sesuai tujuan kasus); CNN/RNN/Transformer dilatih terawasi sebagai pembanding, jadi angkanya lebih tinggi "
        "karena sudah melihat contoh anomali yang sama.",
        "- val_acc / val_macro_f1 dari penilai starter (`metrics.json`) memakai prediksi 0/1 pada ambang tiap jalur.",
        "- Bila lebih dari satu seed: rata-rata ± simpangan baku (konfigurasi akhir Sprint 2: seed 1, 2, 3).", "",
    ]
    (akar / "reports" / "hasil_komparasi.md").write_text("\n".join(teks), encoding="utf-8")
    (akar / "reports" / "kesalahan.md").write_text("\n".join([
        "# AUROC per kondisi menurut keadaan kipas dan lampu (validasi, seed terakhir)", "",
        "Keadaan lampu = keadaan FISIK (perintah lampu tercatat terbalik, dikoreksi di `src/protokol/data.py`).", "",
        *keadaan, "",
        "Lampu menyala menurunkan tegangan rel sebesar pompa menyala (lihat `reports/mutu-data.md`), sehingga keadaan "
        "lampu adalah pengecoh utama untuk jalur yang hanya mengenal pola normal.", ""]), encoding="utf-8")
    print("tabel komparasi →", (akar / "reports" / "hasil_komparasi.md").relative_to(akar))


# ---- mode simulasi --------------------------------------------------------------------------------
def simulasi(seeds: list[int], hanya: list[str] | None) -> None:
    from src.protokol import simulasi as sim

    with tempfile.TemporaryDirectory(prefix="t23-simulasi-") as tmp:
        akar = Path(tmp)
        for bagian in ("src", "models"):
            shutil.copytree(AKAR / bagian, akar / bagian, ignore=shutil.ignore_patterns("__pycache__"))
        shutil.copy(AKAR / "run_all.py", akar / "run_all.py")   # non-dl memakai fungsi AUROC dari sini
        (akar / "results").mkdir()
        (akar / "data" / "_simulasi").mkdir(parents=True)
        per_kondisi = int(os.environ.get("T23_SIMULASI_PER_KONDISI", "6"))
        np.savez_compressed(akar / "data" / "_simulasi" / "jendela.npz", **sim.jendela(per_kondisi=per_kondisi))
        (akar / "data" / "MANIFEST.json").write_text(json.dumps(
            {"sumber": "simulasi sintetis (src/protokol/simulasi.py)", "berkas": ["data/_simulasi/jendela.npz"]}))
        env = {**os.environ, "T23_SIMULASI": "1", "T23_SIMULASI_PER_KONDISI": str(per_kondisi), "PYTHONPATH": str(akar)}
        baris = ["| Folder | seed | berjalan | durasi (s) | metrics.json | val_acc | AUROC per kondisi |", "|---|---|---|---|---|---|---|"]
        gagal = 0
        for nama in daftar_model(akar, hanya):
            for s in seeds:
                t0 = time.time()
                try:
                    jalankan([sys.executable, str(akar / "models" / nama / "run.py"), "--seed", str(s)], cwd=akar, env=env)
                    m = baca_metrics(akar, nama)
                    sah = all(k in m for k in ("metrik", "seed", "data_hash", "perangkat", "durasi_detik"))
                    mt = subprocess.run([sys.executable, "-c", (
                        "import json,sys; sys.path.insert(0, sys.argv[1]); import run_all; from pathlib import Path; "
                        "print(json.dumps(run_all.metrik_tim(Path(sys.argv[1]) / 'results' / sys.argv[2], Path(sys.argv[1]))))"),
                        str(akar), nama], cwd=AKAR, env={**env, "PYTHONPATH": f"{akar}{os.pathsep}{AKAR}"},
                        capture_output=True, text=True, check=True)
                    ak = json.loads(mt.stdout.strip().splitlines()[-1]).get("auroc_kondisi", float("nan"))
                    baris.append(f"| `{nama}` | {s} | ya | {time.time() - t0:.0f} | {'sah' if sah else 'TIDAK SAH'} | "
                                 f"{m['metrik']['val_acc']:.3f} | {ak:.3f} |")
                    gagal += 0 if sah else 1
                except Exception as e:  # catat lalu lanjut ke jalur berikutnya
                    gagal += 1
                    baris.append(f"| `{nama}` | {s} | GAGAL ({type(e).__name__}) | {time.time() - t0:.0f} | — | — | — |")
        (AKAR / "reports").mkdir(exist_ok=True)
        (AKAR / "reports" / "simulasi-run-all.md").write_text("\n".join([
            "# run_all.py pada data simulasi", "",
            "Dibangkitkan `python run_all.py --simulasi`. Semua jalur dijalankan di salinan sementara repo dengan data "
            f"sintetis `src/protokol/simulasi.py` ({per_kondisi} jendela per kondisi, 160 kondisi); `results/` asli tidak "
            "disentuh. Angka di sini BUKAN hasil eksperimen, hanya bukti kerangka `run.py` tiap anggota berjalan dari satu "
            "perintah dan menulis `metrics.json` berskema baku.", "", *baris, "",
            f"Ringkas: {'semua jalur berjalan' if not gagal else f'{gagal} run gagal'}.", ""]), encoding="utf-8")
        print("ringkasan simulasi → reports/simulasi-run-all.md")
        if gagal:
            raise SystemExit(f"{gagal} run gagal pada data simulasi")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--final", action="store_true", help="sprint terakhir: data uji dievaluasi sekali (seed terakhir)")
    ap.add_argument("--hanya", nargs="*", default=None, help="folder model tertentu saja")
    ap.add_argument("--tanpa-baseline", action="store_true")
    ap.add_argument("--simulasi", action="store_true", help="uji kerangka semua jalur pada data simulasi")
    ap.add_argument("--rakit-saja", action="store_true", help="tidak melatih; rakit tabel dari results/ yang ada")
    ap.add_argument("--perangkat", default="cpu laptop", help="dicatat di metrics.json tiap run")
    a = ap.parse_args()
    sys.path.insert(0, str(AKAR))

    if a.simulasi:
        simulasi(a.seeds, a.hanya)
        return
    per_seed: dict[str, list[dict]] = {}
    if not a.rakit_saja:
        if not a.tanpa_baseline:
            jalankan([sys.executable, "-m", "src.common.baseline", "--seed", "2026"])  # starter: perangkat tetap "cpu laptop"
        for nama in daftar_model(AKAR, a.hanya):
            for s in a.seeds:
                perintah = [sys.executable, str(AKAR / "models" / nama / "run.py"), "--seed", str(s),
                            "--perangkat", a.perangkat]
                if a.final and s == a.seeds[-1]:
                    perintah.append("--final")
                jalankan(perintah)
                per_seed.setdefault(nama, []).append({"metrics": baca_metrics(AKAR, nama),
                                                      **metrik_tim(AKAR / "results" / nama)})
    rakit(per_seed)


if __name__ == "__main__":
    main()
