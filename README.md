Klasifikasi Preferensi Gaya Belajar (Felder–Silverman) & Prediksi Nilai IPK

Repositori ini berisi implementasi pemodelan Machine Learning untuk dua permasalahan utama berbasis data kuesioner mahasiswa (skala Likert 1–5) pada kerangka Felder–Silverman, beserta aplikasi web interaktif berbasis Streamlit.

Penyusun: Devin Oktarian (240712795)

Mata Kuliah: Pembelajaran Mesin (Machine Learning) — Ujian Akhir Semester (UAS)

Aplikasi Web Aktif: https://klasifikasi-dan-regresi-f7ekm7cqvnjdzuppzzvmck.streamlit.app/

Ringkasan Proyek

Proyek A — Klasifikasi Preferensi Gaya Belajar (Active, Reflective, Setara)

Menggunakan 32 indikator survei Felder–Silverman dari 192 data bersih (pembagian latih:uji 80:20).

Model terbaik: Random Forest Classifier (Accuracy: 0,8205, Macro-F1: 0,8205), disimpan ke Model_klasifikasi.joblib.

Proyek B — Regresi Prediksi Nilai IPK

Menggunakan 32 indikator survei Felder–Silverman dari 173 data valid (pembagian latih:uji 80:20).

Model terbaik: Random Forest Regressor (MAE: 0,3608, RMSE: 0,4402, R²: 0,0061), disimpan ke Model_regresi.joblib.

Struktur Repositori & Berkas

├── app.py                        # Aplikasi web Streamlit (2 tab: Klasifikasi & Regresi)
├── requirements.txt              # Daftar dependensi Python untuk deployment
├── Model_klasifikasi.joblib      # Model klasifikasi terlatih (Random Forest)
├── Model_regresi.joblib          # Model regresi terlatih (Random Forest Regressor)
├── Notebook_A_Klasifikasi.ipynb  # Notebook eksplorasi, pelatihan, & evaluasi klasifikasi
├── Notebook_B_Regresi_IPK.ipynb  # Notebook eksplorasi, pelatihan, & evaluasi regresi IPK
├── Dataset_klasifikasi.csv       # Dataset bersih klasifikasi (192 baris, tanpa PII)
├── Dataset_regresi.csv           # Dataset bersih regresi (173 baris, tanpa PII)
├── Laporan_UAS.pdf               # Laporan dokumentasi akhir proyek
├── anggota_dan_tautan.txt        # Informasi penyusun dan tautan akses proyek
└── README.md                     # Dokumentasi repositori


Cara Menjalankan Aplikasi Secara Lokal

Kloning repositori ini:

git clone https://github.com/devinoktarian/klasifikasi-dan-regresi.git
cd klasifikasi-dan-regresi


Pasang seluruh dependensi yang diperlukan:

pip install -r requirements.txt


Jalankan aplikasi Streamlit:

streamlit run app.py


Catatan Privasi & Penyangkalan (Disclaimer)

Perlindungan Privasi (Zero-PII): Seluruh dataset yang digunakan telah dibersihkan dari nama, NIM, alamat surel, maupun pengenal langsung lainnya. Aplikasi web tidak mengumpulkan atau menyimpan identitas pribadi pengguna.

Penyangkalan Akademik: Nilai prediksi IPK yang dihasilkan oleh aplikasi merupakan estimasi statistik dari model machine learning berdasarkan respons kuesioner gaya belajar, dan bukan merupakan nilai IPK resmi maupun jaminan capaian akademik mahasiswa.
