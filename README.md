# SPK Pemilihan Laptop dengan K-Means dan TOPSIS Adaptif

## Deskripsi Proyek

Repositori ini berisi dokumentasi penelitian, dataset, source code, dan eksperimen Sistem Pendukung Keputusan (SPK) pemilihan laptop bagi mahasiswa dengan mengintegrasikan metode K-Means dan TOPSIS Adaptif.

Sistem ini dikembangkan untuk menghasilkan rekomendasi laptop berdasarkan tingkat kepentingan tujuh kriteria yang digunakan dalam penelitian, yaitu harga, prosesor, RAM, penyimpanan, GPU, ukuran layar, dan bobot laptop.

## Tujuan Penelitian

Penelitian ini bertujuan mengembangkan sistem pendukung keputusan yang dapat mengelompokkan preferensi mahasiswa menggunakan algoritma K-Means dan menghasilkan rekomendasi laptop menggunakan metode TOPSIS dengan pembobotan adaptif berdasarkan hasil clustering.

## Metode yang Digunakan

1. **K-Means:** Mengelompokkan mahasiswa berdasarkan preferensi terhadap tujuh kriteria.
2. **Elbow Method:** Digunakan untuk membantu menentukan jumlah cluster.
3. **Silhouette Score dan Davies-Bouldin Index:** Digunakan untuk mengevaluasi kualitas hasil clustering.
4. **TOPSIS Adaptif:** Menghasilkan bobot kriteria berdasarkan centroid setiap cluster dan melakukan pemeringkatan alternatif laptop.
5. **TOPSIS tanpa K-Means:** Digunakan sebagai metode pembanding dengan bobot sama rata.

## Dataset

Penelitian menggunakan dua jenis data:

- **Data primer:** Data preferensi dari 17 responden mahasiswa menggunakan skala Likert 1–5.
- **Data sekunder:** Data 1.303 alternatif laptop dengan 13 variabel dari dataset Laptop Price.

**Sumber dataset:**  
[Kaggle – Dataset Laptop Price](https://www.kaggle.com/code/luthfimuthathohirin/spk-pemilihan-laptop-saw-topsis-waspas/input)

Nama file dataset yang digunakan dalam notebook adalah `laptop_price.csv`.

## Hasil Penelitian

Berdasarkan hasil eksperimen yang dicantumkan dalam penelitian, diperoleh hasil sebagai berikut:

- Jumlah cluster yang terbentuk sebanyak 2 cluster, masing-masing terdiri dari 11 dan 6 responden.
- Silhouette Score sebesar 0,2932.
- Davies-Bouldin Index sebesar 1,4093.
- Asus ROG G701VO memperoleh peringkat pertama pada kedua cluster.
- Pengujian Black Box berhasil pada 10 dari 10 skenario.
- Validasi perhitungan sistem terhadap perhitungan manual mencapai 100% (13 dari 13 komponen).

## Struktur Repositori

```text
SPK-Laptop-KMeans-TOPSIS/
│
├── data/
│   ├── .gitkeep
│   └── laptop_price.csv
│
├── notebooks/
│   ├── .gitkeep
│   └── SPK_Laptop_KMeans_TOPSIS_Adaptif.ipynb
│
├── src/
│   ├── .gitkeep
│   ├── app.py
│   └── spk_core.py
│
├── docs/
│   ├── .gitkeep
│   └── Artikel_Penelitian_SPK_Laptop.pdf
│
├── .gitignore
├── README.md
└── requirements.txt
```

## Instalasi dan Penggunaan

### 1. Clone Repository

```bash
git clone https://github.com/tiwiyxz-web/SPK-Laptop-KMeans-TOPSIS.git
cd SPK-Laptop-KMeans-TOPSIS
```

### 2. Instalasi Library

Pastikan Python sudah terinstal, kemudian jalankan perintah berikut:

```bash
pip install -r requirements.txt
```

### 3. Menjalankan Notebook

Buka file berikut menggunakan Jupyter Notebook atau Google Colab:

```text
notebooks/SPK_Laptop_KMeans_TOPSIS_Adaptif.ipynb
```

Pastikan dataset `laptop_price.csv` tersedia dan lokasi path dataset sudah disesuaikan dengan struktur folder repository.

### 4. Menjalankan Aplikasi

Jalankan aplikasi menggunakan Streamlit melalui perintah:

```bash
streamlit run src/app.py
```

Pastikan seluruh library yang diperlukan telah terinstal dan konfigurasi path dataset pada aplikasi sudah sesuai.

## Dokumentasi Penelitian

Dokumen artikel penelitian lengkap tersedia dalam folder `docs/` dengan nama:

`Artikel_Penelitian_SPK_Laptop.pdf`

## Penulis

- Naisya Nabila Pratiwi
- Muja Adila Setiawan
- Nur Hikmah Salam

Program Studi Teknik Komputer  
Universitas Negeri Makassar
