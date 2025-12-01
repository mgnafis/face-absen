import streamlit as st
import cv2
import numpy as np
import os
import pickle
from streamlit_webrtc import webrtc_streamer, VideoTransformerBase, WebRtcMode

# --- Konfigurasi ---
DATA_DIR = "data"
ENCODINGS_FILE = os.path.join(DATA_DIR, "face_encodings.pkl")
CASCADE_PATH = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")

# Pastikan direktori data ada
if not os.path.exists(DATA_DIR):
    os.makedirs(DATA_DIR)

# Muat data wajah yang sudah di-encode (jika ada)
if os.path.exists(ENCODINGS_FILE):
    with open(ENCODINGS_FILE, "rb") as f:
        known_face_encodings, known_face_names = pickle.load(f)
else:
    known_face_encodings = []
    known_face_names = []

# Inisialisasi Face Detector (menggunakan Haar Cascade)
face_cascade = cv2.CascadeClassifier(CASCADE_PATH)

# Fungsi untuk mendapatkan "encoding" sederhana (hanya untuk simulasi)
# Dalam implementasi nyata, ini akan diganti dengan model yang lebih canggih (misalnya dlib/face_recognition)
# Karena kendala instalasi, kita akan menggunakan fitur sederhana dari OpenCV
def get_face_encoding(face_image):
    """
    Mengambil rata-rata nilai piksel dari area wajah sebagai "encoding" sederhana.
    Ini BUKAN metode pengenalan wajah yang akurat, hanya untuk demonstrasi alur kerja.
    """
    # Ubah ke grayscale
    gray = cv2.cvtColor(face_image, cv2.COLOR_BGR2GRAY)
    
    # Deteksi wajah
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
    
    if len(faces) == 1:
        (x, y, w, h) = faces[0]
        # Potong wajah
        face_crop = face_image[y:y+h, x:x+w]
        # Resize ke ukuran tetap (misalnya 100x100)
        face_resized = cv2.resize(face_crop, (100, 100))
        # Konversi ke array numpy dan ratakan (flatten)
        encoding = face_resized.flatten()
        return encoding, (x, y, w, h)
    return None, None

# Fungsi untuk membandingkan "encoding" sederhana
def compare_face_encodings(known_encodings, current_encoding, threshold=1000000):
    """
    Membandingkan encoding wajah saat ini dengan encoding yang diketahui menggunakan
    jarak Euclidean (L2 norm) sederhana.
    """
    if not known_encodings:
        return "Unknown"
    
    # Hitung jarak Euclidean (L2 norm)
    distances = np.linalg.norm(known_encodings - current_encoding, axis=1)
    
    # Temukan jarak terdekat
    min_distance_index = np.argmin(distances)
    min_distance = distances[min_distance_index]
    
    if min_distance < threshold:
        return known_face_names[min_distance_index]
    else:
        return "Unknown"

# --- Streamlit UI ---
st.set_page_config(page_title="Realtime Face Recognition", layout="wide")
st.title("Aplikasi Realtime Face Recognition (Simulasi)")
st.warning("PERHATIAN: Karena kendala instalasi library `face_recognition` di lingkungan ini, fitur pengenalan wajah ini menggunakan metode 'encoding' dan perbandingan yang sangat sederhana (rata-rata piksel) dari OpenCV. Ini hanya untuk mendemonstrasikan alur kerja Streamlit dan WebRTC, dan BUKAN solusi pengenalan wajah yang akurat.")

# Sidebar untuk Pendaftaran Wajah
st.sidebar.header("Pendaftaran Wajah Baru")
new_name = st.sidebar.text_input("Nama Wajah Baru", key="new_name_input")
register_button = st.sidebar.button("Mulai Pendaftaran Wajah")

if register_button and new_name:
    st.sidebar.info(f"Mulai pendaftaran untuk: **{new_name}**. Pastikan wajah Anda terlihat jelas di kamera.")
    
    # Menggunakan st.camera_input untuk mengambil gambar statis
    st.sidebar.subheader("Ambil Gambar Wajah")
    picture = st.sidebar.camera_input("Ambil gambar wajah Anda", key="register_camera")
    
    if picture is not None:
        # Konversi gambar Streamlit ke array numpy OpenCV
        file_bytes = np.asarray(bytearray(picture.read()), dtype=np.uint8)
        img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        
        # Dapatkan encoding wajah
        encoding, (x, y, w, h) = get_face_encoding(img)
        
        if encoding is not None:
            # Simpan encoding
            known_face_encodings.append(encoding)
            known_face_names.append(new_name)
            
            # Simpan ke file pickle
            with open(ENCODINGS_FILE, "wb") as f:
                pickle.dump((known_face_encodings, known_face_names), f)
            
            st.sidebar.success(f"Wajah **{new_name}** berhasil didaftarkan!")
            
            # Tampilkan wajah yang didaftarkan
            cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)
            st.sidebar.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), caption=f"Wajah {new_name} berhasil didaftarkan", use_column_width=True)
            
        else:
            st.sidebar.error("Wajah tidak terdeteksi. Coba lagi dengan pencahayaan yang lebih baik.")

# Tampilkan daftar wajah yang sudah terdaftar
st.sidebar.header("Wajah Terdaftar")
if known_face_names:
    st.sidebar.write(known_face_names)
else:
    st.sidebar.info("Belum ada wajah yang terdaftar.")

# --- Realtime Face Recognition ---
st.header("Deteksi Wajah Realtime")

class FaceRecognitionTransformer(VideoTransformerBase):
    def __init__(self, known_encodings, known_names, face_cascade):
        self.known_face_encodings = known_encodings
        self.known_face_names = known_names
        self.face_cascade = face_cascade

    def transform(self, frame):
        img = frame.to_ndarray(format="bgr24")
        
        # Ubah ke grayscale untuk deteksi wajah
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # Deteksi wajah
        faces = self.face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
        
        for (x, y, w, h) in faces:
            # Potong wajah
            face_crop = img[y:y+h, x:x+w]
            
            # Dapatkan encoding sederhana
            encoding, _ = get_face_encoding(face_crop)
            
            name = "Unknown"
            if encoding is not None:
                # Bandingkan dengan wajah yang diketahui
                name = compare_face_encodings(np.array(self.known_face_encodings), encoding)
            
            # Gambar kotak dan label
            cv2.rectangle(img, (x, y), (x + w, y + h), (255, 0, 0), 2)
            cv2.putText(img, name, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 0, 0), 2)
            
        return img

# Streamer WebRTC
webrtc_ctx = webrtc_streamer(
    key="face-recognition-stream",
    mode=WebRtcMode.SENDRECV,
    video_transformer_factory=lambda: FaceRecognitionTransformer(known_face_encodings, known_face_names, face_cascade),
    rtc_configuration={"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]},
    media_stream_constraints={"video": True, "audio": False},
    async_transform=True,
)

if webrtc_ctx.state.playing:
    st.success("Stream kamera aktif. Silakan daftarkan wajah Anda di sidebar.")
else:
    st.info("Kamera belum aktif. Klik 'START' untuk memulai deteksi realtime.")

# Tombol untuk menghapus data (opsional)
if st.button("Hapus Semua Data Wajah Terdaftar"):
    if os.path.exists(ENCODINGS_FILE):
        os.remove(ENCODINGS_FILE)
        st.experimental_rerun()
    st.success("Semua data wajah telah dihapus.")
