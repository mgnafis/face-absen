# Realtime Face Recognition App (Streamlit)

Aplikasi ini adalah contoh implementasi *realtime face recognition* menggunakan Streamlit dan `streamlit-webrtc`.

**PENTING:**
Karena kendala teknis dalam instalasi library `dlib` dan `face_recognition` di lingkungan *sandbox*, aplikasi ini menggunakan metode **simulasi** pengenalan wajah yang sangat sederhana (berbasis perbandingan rata-rata piksel wajah yang dideteksi oleh OpenCV Haar Cascade). Metode ini **TIDAK AKURAT** dan hanya bertujuan untuk mendemonstrasikan alur kerja aplikasi Streamlit *realtime* dengan fitur pendaftaran dan deteksi.

## Cara Menjalankan Aplikasi

### A. Menjalankan Secara Lokal (Disarankan)

1.  **Pastikan Anda berada di dalam Virtual Environment** yang sudah dibuat:
    ```bash
    source venv/bin/activate
    ```

2.  **Instal Dependensi:**
    ```bash
    pip install -r requirements.txt
    ```

3.  **Jalankan Aplikasi Streamlit:**
    ```bash
    streamlit run app.py
    ```

### B. Menjalankan di Streamlit Cloud (Jika mengalami `ImportError: cv2`)

Jika Anda mengunggah ke Streamlit Cloud dan mendapatkan `ImportError` untuk `cv2`, ini biasanya karena dependensi sistem OpenCV tidak terinstal.

1.  Pastikan file `requirements.txt` dan **`packages.txt`** sudah diunggah bersama dengan `app.py`.
2.  File **`packages.txt`** berisi daftar dependensi sistem Linux yang dibutuhkan OpenCV untuk berjalan di lingkungan Streamlit Cloud.

## Fitur Aplikasi

1.  **Pendaftaran Wajah:**
    *   Buka *sidebar* di sebelah kiri.
    *   Masukkan nama orang yang akan didaftarkan.
    *   Klik **"Mulai Pendaftaran Wajah"**.
    *   Gunakan **"Ambil gambar wajah Anda"** untuk mengambil foto wajah Anda.
    *   Aplikasi akan mendeteksi wajah, membuat "encoding" sederhana, dan menyimpannya.

2.  **Deteksi Realtime:**
    *   Klik **"START"** pada bagian **Deteksi Wajah Realtime** untuk mengaktifkan kamera.
    *   Aplikasi akan mencoba mendeteksi wajah di *feed* kamera.
    *   Jika wajah yang terdeteksi cocok dengan salah satu wajah yang terdaftar (berdasarkan "encoding" sederhana), nama yang terdaftar akan ditampilkan. Jika tidak, akan ditampilkan **"Unknown"**.

3.  **Penyimpanan Data:**
    *   Data "encoding" wajah disimpan dalam file `data/face_encodings.pkl`.
    *   Anda dapat menghapus semua data yang terdaftar dengan mengklik tombol **"Hapus Semua Data Wajah Terdaftar"**.
