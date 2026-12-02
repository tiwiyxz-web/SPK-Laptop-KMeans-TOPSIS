"""
Inti SPK Pemilihan Laptop bagi Mahasiswa
K-Means (preferensi) -> bobot TOPSIS adaptif -> TOPSIS per cluster.
Mengikuti alur penelitian (Gambar 1) dan notebook SPK_Laptop_KMeans_TOPSIS_Adaptif.ipynb.
"""
import os
import re
import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PATH_KUESIONER = os.path.join(BASE_DIR, "data", "kuesioner.csv")
PATH_LAPTOP = os.path.join(BASE_DIR, "data", "laptop_price.csv")

KRITERIA = ["C1 Harga", "C2 Prosesor", "C3 RAM", "C4 Penyimpanan", "C5 GPU", "C6 Layar", "C7 Bobot"]
# Ubah "benefit" -> "cost" pada C6 bila Anda memutuskan layar kecil lebih diutamakan.
JENIS = ["cost", "benefit", "benefit", "benefit", "benefit", "benefit", "cost"]
IS_COST = np.array([j == "cost" for j in JENIS])


# ---------------------------------------------------------------- 1-2. Data & preprocessing
def muat_kuesioner(path=PATH_KUESIONER):
    df = pd.read_csv(path, index_col=0)
    return df[KRITERIA]


def muat_laptop(path=PATH_LAPTOP):
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"File '{path}' tidak ditemukan. Unduh laptop_price.csv dari "
            "https://www.kaggle.com/datasets/muhammetvarl/laptop-price lalu letakkan di folder data/.")
    return pd.read_csv(path, encoding="latin-1")


def cek_kuesioner(df):
    return {
        "Nilai kosong": int(df.isna().sum().sum()),
        "Semua bilangan bulat": bool((df % 1 == 0).all().all()),
        "Semua dalam skala 1-5": bool(df.isin([1, 2, 3, 4, 5]).all().all()),
        "Jumlah responden": len(df),
    }


def cek_laptop(df):
    fmt = {
        "Ram (mis. 8GB)": df["Ram"].str.fullmatch(r"\d+GB"),
        "Weight (mis. 1.37kg)": df["Weight"].str.fullmatch(r"[\d.]+kg"),
        "Memory (mis. 256GB SSD)": df["Memory"].str.contains(r"[\d.]+\s*(?:GB|TB)"),
        "Cpu tidak kosong": df["Cpu"].str.len() > 0,
        "Gpu tidak kosong": df["Gpu"].str.len() > 0,
        "Inches > 0": df["Inches"] > 0,
        "Price_euros > 0": df["Price_euros"] > 0,
    }
    hasil = {
        "Total nilai kosong": int(df.isna().sum().sum()),
        "laptop_ID unik": bool(df["laptop_ID"].is_unique),
        "Baris duplikat penuh": int(df.drop(columns="laptop_ID").duplicated().sum()),
    }
    for k, v in fmt.items():
        hasil[k] = f"{int(v.sum())}/{len(v)} sesuai"
    ok = all(bool(v.all()) for v in fmt.values())
    return hasil, ok


# ---------------------------------------------------------------- 6. Konversi spesifikasi -> angka
def parse_ram(s):
    return float(re.match(r"(\d+)GB", s).group(1))


def parse_weight(s):
    return float(s.replace("kg", ""))


def parse_memori(s):
    """Total kapasitas (GB); 1 TB = 1024 GB; '128GB SSD + 1TB HDD' dijumlahkan."""
    total = 0.0
    for bagian in s.split("+"):
        m = re.search(r"([\d.]+)\s*(TB|GB)", bagian.strip())
        total += float(m.group(1)) * (1024 if m.group(2) == "TB" else 1)
    return total


def skor_cpu(c):
    s = c.lower()
    if "core i7" in s or "xeon" in s or "ryzen 1700" in s:
        return 4
    if "core i5" in s or "ryzen 1600" in s or "a10-series" in s or "a12-series" in s or " fx " in s:
        return 3
    if "core i3" in s or "core m" in s or "a8-series" in s or "a9-series" in s:
        return 2
    return 1


def skor_gpu(g):
    s = g.lower()
    if "iris" in s:
        return 2
    if "radeon pro" in s:
        return 4
    if "firepro" in s:
        return 4 if "w6150m" in s else 3
    if "quadro" in s:
        n = int(re.search(r"(\d{3,4})", s).group(1))
        return 2 if n < 600 else 3 if n < 3000 else 4
    if "gtx" in s:
        n = int(re.search(r"(\d{3,4})", s).group(1))
        return 4 if n in (970, 980, 1060, 1070, 1080) else 3 if n in (950, 960, 965, 1050) else 2
    if "geforce" in s:
        return 2
    if re.search(r"\brx\s*(\d{3})", s):
        n = int(re.search(r"\brx\s*(\d{3})", s).group(1))
        return 4 if n >= 570 else 3 if n >= 550 else 2
    if "intel" in s or "arm" in s:
        return 1
    if re.fullmatch(r"amd (radeon )?r[2-7]( graphics)?", s):
        return 1
    return 2


def susun_matriks(df_laptop):
    """Matriks keputusan (persamaan 7): 1 baris = 1 laptop, 7 kolom kriteria."""
    d = df_laptop.copy()
    d["Laptop"] = d["Company"] + " " + d["Product"]
    d["C1 Harga"] = d["Price_euros"]
    d["C2 Prosesor"] = d["Cpu"].map(skor_cpu)
    d["C3 RAM"] = d["Ram"].map(parse_ram)
    d["C4 Penyimpanan"] = d["Memory"].map(parse_memori)
    d["C5 GPU"] = d["Gpu"].map(skor_gpu)
    d["C6 Layar"] = d["Inches"]
    d["C7 Bobot"] = d["Weight"].map(parse_weight)
    return d


# ---------------------------------------------------------------- 3. K-Means manual
def euclid(a, b):
    return np.sqrt(((a - b) ** 2).sum(axis=-1))                       # (1)


def kmeans_manual(X, K, max_iter=100):
    """Centroid awal = K responden pertama; jarak imbang -> cluster berindeks lebih kecil."""
    cent = X[:K].copy()
    label_lama = None
    for it in range(1, max_iter + 1):
        d = np.stack([euclid(X, c) for c in cent], axis=1)
        label = d.argmin(axis=1)
        if label_lama is not None and np.array_equal(label, label_lama):
            break
        for k in range(K):                                              # (2)
            if (label == k).any():
                cent[k] = X[label == k].mean(axis=0)
        label_lama = label.copy()
    return cent, label, it, d


# ---------------------------------------------------------------- 4. Evaluasi K
def wcss(X, cent, label):                                               # (3)
    return float(sum(((X[label == k] - cent[k]) ** 2).sum() for k in range(len(cent))))


def silhouette_manual(X, label):                                        # (4)
    D = euclid(X[:, None, :], X[None, :, :])
    n, s = len(X), np.zeros(len(X))
    for i in range(n):
        own = label[i]
        sama = (label == own) & (np.arange(n) != i)
        if sama.sum() == 0:
            continue
        a = D[i, sama].mean()
        b = min(D[i, label == k].mean() for k in np.unique(label) if k != own)
        s[i] = (b - a) / max(a, b)
    return s


def dbi_manual(X, cent, label):                                         # (5)
    K = len(cent)
    S = np.array([euclid(X[label == k], cent[k]).mean() for k in range(K)])
    R = [max((S[i] + S[j]) / euclid(cent[i], cent[j]) for j in range(K) if j != i) for i in range(K)]
    return float(np.mean(R))


def evaluasi_k(X, k_max=5):
    hasil, tabel = {}, []
    for K in range(1, k_max + 1):
        if K == 1:
            cent, label = X.mean(axis=0, keepdims=True), np.zeros(len(X), int)
        else:
            cent, label, _, _ = kmeans_manual(X, K)
        hasil[K] = (cent, label)
        tabel.append({
            "K": K, "WCSS": wcss(X, cent, label),
            "Silhouette": silhouette_manual(X, label).mean() if K > 1 else np.nan,
            "DBI": dbi_manual(X, cent, label) if K > 1 else np.nan,
            "Ukuran cluster terkecil": int(np.bincount(label).min()),
        })
    tabel = pd.DataFrame(tabel)
    tabel["Penurunan WCSS"] = -tabel["WCSS"].diff()
    tabel["Penurunan (%)"] = tabel["Penurunan WCSS"] / tabel["WCSS"].shift(1) * 100
    kand = tabel[(tabel["K"] >= 2) & (tabel["Ukuran cluster terkecil"] >= 2)]
    k_terpilih = int(kand.loc[kand["Silhouette"].idxmax(), "K"])
    return tabel, hasil, k_terpilih


# ---------------------------------------------------------------- 5 & 7. Bobot adaptif + TOPSIS
def bobot_adaptif(centroid):
    return centroid / centroid.sum(axis=1, keepdims=True)               # (6)


def topsis(M, w, is_cost=IS_COST):
    M = np.asarray(M, float)
    R = M / np.sqrt((M ** 2).sum(axis=0))                               # (8)
    V = R * w                                                           # (9)
    A_plus = np.where(is_cost, V.min(axis=0), V.max(axis=0))            # (10)
    A_minus = np.where(is_cost, V.max(axis=0), V.min(axis=0))           # (11)
    Dp = np.sqrt(((V - A_plus) ** 2).sum(axis=1))                       # (12)
    Dm = np.sqrt(((V - A_minus) ** 2).sum(axis=1))                      # (13)
    return {"R": R, "V": V, "A+": A_plus, "A-": A_minus, "D+": Dp, "D-": Dm,
            "skor": Dm / (Dp + Dm)}                                     # (14)


def peringkat(skor):
    return pd.Series(skor).rank(ascending=False, method="min").astype(int).values


# ---------------------------------------------------------------- 8. Sistem
class SPKLaptop:
    """Melatih sekali (K-Means, bobot, TOPSIS tiap cluster), lalu melayani rekomendasi."""

    def __init__(self, df_kuesioner=None, df_laptop=None, k=None):
        self.df_kuesioner = muat_kuesioner() if df_kuesioner is None else df_kuesioner
        self.df_laptop = muat_laptop() if df_laptop is None else df_laptop
        self.X = self.df_kuesioner.values.astype(float)

        self.tabel_k, self.hasil_k, k_auto = evaluasi_k(self.X)
        self.K = int(k) if k else k_auto
        self.centroid, self.label = self.hasil_k[self.K]
        self.nama_cluster = [f"Cluster {i + 1}" for i in range(self.K)]
        self.bobot = bobot_adaptif(self.centroid)
        self.bobot_tanpa_kmeans = np.full(len(KRITERIA), 1 / len(KRITERIA))

        self.df_alt = susun_matriks(self.df_laptop)
        self.matriks = self.df_alt[KRITERIA].values.astype(float)

        self.df_hasil = self.df_alt[["laptop_ID", "Laptop", "Cpu", "Ram", "Memory", "Gpu",
                                     "Inches", "Weight", "Price_euros"]].copy()
        for k in range(self.K):
            out = topsis(self.matriks, self.bobot[k])
            self.df_hasil[f"V_Cluster{k + 1}"] = out["skor"]
            self.df_hasil[f"Rank_Cluster{k + 1}"] = peringkat(out["skor"])
        out0 = topsis(self.matriks, self.bobot_tanpa_kmeans)
        self.df_hasil["V_TanpaKMeans"] = out0["skor"]
        self.df_hasil["Rank_TanpaKMeans"] = peringkat(out0["skor"])

    @staticmethod
    def validasi_input(skor):
        if not isinstance(skor, (list, tuple, np.ndarray)) or len(skor) != len(KRITERIA):
            raise ValueError(f"Input harus berisi {len(KRITERIA)} nilai (urutan: {', '.join(KRITERIA)}).")
        try:
            x = np.array(skor, float)
        except (TypeError, ValueError):
            raise ValueError("Semua nilai harus berupa angka.")
        if np.isnan(x).any() or not np.all(np.isin(x, [1, 2, 3, 4, 5])):
            raise ValueError("Setiap nilai harus bilangan bulat pada skala Likert 1-5.")
        return x

    def cluster_terdekat(self, skor):
        x = self.validasi_input(skor)
        return int(euclid(x, self.centroid).argmin())

    def rekomendasi(self, skor, top_n=5, harga_maks=None):
        """Keluaran: (nomor cluster, {kriteria: bobot}, DataFrame rekomendasi).
        harga_maks (opsional, Euro) hanya menyaring tampilan; peringkat TOPSIS tidak berubah."""
        if not (isinstance(top_n, int) and top_n >= 1):
            raise ValueError("top_n harus bilangan bulat >= 1.")
        k = self.cluster_terdekat(skor)
        kv, kr = f"V_Cluster{k + 1}", f"Rank_Cluster{k + 1}"
        d = self.df_hasil.sort_values(kr)
        if harga_maks is not None:
            d = d[d["Price_euros"] <= harga_maks]
        rek = (d.head(top_n)[["Laptop", "Cpu", "Ram", "Memory", "Gpu", "Inches", "Weight",
                              "Price_euros", kv, kr]]
               .rename(columns={kv: "Nilai preferensi (V)", kr: "Peringkat cluster"}))
        rek.index = range(1, len(rek) + 1)
        rek.index.name = "No"
        bobot = {kr_: round(float(w), 4) for kr_, w in zip(KRITERIA, self.bobot[k])}
        return k + 1, bobot, rek


if __name__ == "__main__":
    spk = SPKLaptop()
    print(f"K terpilih = {spk.K}")
    print(spk.tabel_k.round(4).to_string(index=False))
