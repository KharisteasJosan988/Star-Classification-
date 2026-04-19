# Star-Classification-
Merupakan implementasi machine learning untuk mengklasifikasikan kelas spektral bintang berdasarkan fitur fisik seperti temperatur dan luminositas.

# Star Classification - Machine Learning

## Deskripsi
Proyek ini bertujuan untuk mengklasifikasikan kelas spektral bintang berdasarkan karakteristik fisik seperti temperatur dan luminositas menggunakan metode machine learning.

Model yang digunakan adalah **Random Forest Classifier**, dengan tahapan lengkap mulai dari eksplorasi data hingga evaluasi model.

## 📂 Struktur File
- `star_classification.ipynb` → Notebook utama
- `star_dataset.csv` → Dataset bintang (tidak disertakan jika di-ignore)

---

## ⚙️ Tahapan Proyek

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

---

## 📊 Model yang Digunakan
- Random Forest Classifier (Scikit-learn)

---

## 🛠️ Tools & Library
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn

---

## 🚀 Cara Menjalankan

1. Clone repository:
   ```bash
   git clone https://github.com/username/nama-repo.git
