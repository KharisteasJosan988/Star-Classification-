# Star Classification - Machine Learning

Implementasi machine learning untuk mengklasifikasikan kelas spektral bintang
berdasarkan fitur fisik seperti temperatur, luminositas, radius, dan jarak.

**Live Demo:** https://demo-starclassification.streamlit.app/ 

## Deskripsi
Proyek ini bertujuan untuk mengklasifikasikan kelas spektral bintang berdasarkan
karakteristik fisik seperti temperatur dan luminositas menggunakan metode machine
learning.

Model yang digunakan adalah **Random Forest Classifier**, dengan tahapan lengkap
mulai dari eksplorasi data, training, evaluasi, hingga aplikasi web interaktif
untuk mencoba prediksi secara langsung.

## Struktur File
- `app.py` → Aplikasi web (Streamlit) untuk mencoba prediksi secara interaktif — model dilatih otomatis saat aplikasi dijalankan (di-cache, hanya sekali per sesi)
- `star_classification.ipynb` → Notebook utama (EDA, training, evaluasi)
- `star_dataset.csv` → Dataset bintang
- `requirements.txt` → Daftar dependency

---

## Tahapan Proyek

### 1. Data Loading
Memuat dataset bintang dari file CSV.

### 2. Exploratory Data Analysis (EDA)
- Informasi dataset (`info`)
- Statistik deskriptif (`describe`)
- Analisis nilai unik
- Visualisasi hubungan fitur (Temperature vs Luminosity)

### 3. Data Preprocessing
- Menghapus kolom yang tidak relevan (`Name`)
- Encoding label (`Spectral Class`)
- Normalisasi fitur menggunakan **StandardScaler**

### 4. Data Splitting
- Train-test split (80:20)
- Stratified sampling untuk menjaga distribusi kelas

### 5. Model Training
Menggunakan:
- **Random Forest Classifier**
- Cross-validation untuk validasi performa

### 6. Model Evaluation
Evaluasi dilakukan menggunakan:
- Accuracy
- Classification Report (Precision, Recall, F1-score)

### 7. Deployment
Aplikasi web **Streamlit** (`app.py`) melatih model secara otomatis saat pertama
kali dijalankan (langsung dari `star_dataset.csv`). Input jarak,
luminositas, radius, dan temperatur bintang menghasilkan prediksi kelas
spektral beserta probabilitasnya.

---

## Hasil & Catatan Evaluasi
Model mencapai akurasi 100% baik pada cross-validation maupun test set.

Ini bukan diklaim sebagai model "sempurna" tanpa catatan — kelas spektral bintang
secara astronomis memang sangat berkorelasi langsung dengan temperatur (urutan
O-B-A-F-G-K-M dari panas ke dingin), sehingga kelasnya relatif mudah dipisahkan
oleh model. Ditemukan juga indikasi dataset ini bersifat sintetis (nilai luminositas
minimum negatif, yang secara fisika tidak mungkin terjadi pada data observasi asli).
Langkah lanjutan yang masuk akal adalah menguji model ini pada dataset observasi
astronomi nyata (misal SDSS) untuk mengukur performa yang lebih realistis.

---

## Cara Menjalankan

### Jalankan aplikasi web secara lokal
```bash
pip install -r requirements.txt
streamlit run app.py
```

### Jalankan notebook
```bash
jupyter notebook star_classification.ipynb
```

---

## Model yang Digunakan
- Random Forest Classifier (Scikit-learn)

---

## Tools & Library
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Streamlit
- Joblib
