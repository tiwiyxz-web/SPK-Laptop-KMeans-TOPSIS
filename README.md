# SPK Pemilihan Laptop dengan K-Means dan TOPSIS Adaptif

## Deskripsi Proyek
Repositori ini berisi dokumentasi, source code, dan eksperimen penelitian Sistem Pendukung Keputusan (SPK) pemilihan laptop bagi mahasiswa dengan mengintegrasikan metode K-Means dan TOPSIS Adaptif.

Sistem ini dirancang untuk memberikan rekomendasi laptop berdasarkan tingkat kepentingan tujuh kriteria yang diinputkan pengguna, yaitu harga, prosesor, RAM, penyimpanan, GPU, ukuran layar, dan bobot laptop.

## Tujuan Penelitian
Mengembangkan sistem pendukung keputusan yang dapat mengelompokkan preferensi mahasiswa menggunakan K-Means dan menghasilkan rekomendasi laptop menggunakan TOPSIS dengan bobot adaptif berdasarkan hasil clustering.

## Metode yang Digunakan
1. **K-Means:** Mengelompokkan mahasiswa berdasarkan preferensi terhadap tujuh kriteria.
2. **Elbow Method:** Membantu menentukan jumlah cluster.
3. **Silhouette Score dan Davies-Bouldin Index:** Mengevaluasi kualitas clustering.
4. **TOPSIS Adaptif:** Menghasilkan bobot berdasarkan centroid setiap cluster dan melakukan pemeringkatan laptop.
5. **TOPSIS tanpa K-Means:** Digunakan sebagai pembanding dengan bobot sama rata.

## Dataset
Penelitian menggunakan:
- Data primer: 17 responden mahasiswa dengan skala Likert 1–5.
- Data sekunder: 1.303 alternatif laptop dengan 13 variabel dari dataset Laptop Price.

Sumber dataset:
https://www.kaggle.com/code/luthfimuthathohirin/spk-pemilihan-laptop-saw-topsis-waspas/input

Nama file dataset yang digunakan dalam notebook: `laptop_price.csv`.

## Hasil Penelitian
- Terbentuk 2 cluster, masing-masing beranggotakan 11 dan 6 responden.
- Silhouette Score: 0,2932.
- Davies-Bouldin Index: 1,4093.
- Laptop dengan peringkat pertama pada kedua cluster adalah Asus ROG G701VO.
- Pengujian Black Box berhasil pada 10 dari 10 skenario.
- Validasi perhitungan sistem terhadap perhitungan manual mencapai 100% (13 dari 13 komponen).

## Struktur Repositori
- `data/` : Dataset penelitian.
- `notebooks/` : Notebook eksperimen K-Means dan TOPSIS Adaptif.
- `src/` : Source code aplikasi sistem.
- `docs/` : Artikel penelitian dalam format PDF.
- `requirements.txt` : Daftar library Python yang diperlukan.

## Instalasi dan Penggunaan

### 1. Clone repositori
```bash
git clone URL_REPOSITORI_GITHUB
cd SPK-Laptop-KMeans-TOPSIS
```

### 2. Instal library
```bash
pip install -r requirements.txt
```

### 3. Jalankan notebook
Buka file notebook di folder `notebooks/` menggunakan Jupyter Notebook atau Google Colab.

Pastikan dataset `laptop_price.csv` tersedia pada lokasi yang sesuai dengan konfigurasi path di notebook.

### 4. Jalankan aplikasi
Jika source code aplikasi Streamlit tersedia:
```bash
streamlit run src/app.py
```

## Dokumentasi Penelitian
Artikel penelitian lengkap tersedia pada folder `docs/` dengan nama `Artikel_Penelitian_SPK_Laptop.pdf`.

## Penulis
Naisya Nabila Pratiwi, Muja Adila Setiawan, dan Nur Hikmah Salam.

Program Studi Teknik Komputer, Universitas Negeri Makassar.
