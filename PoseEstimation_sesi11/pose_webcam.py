import cv2
from ultralytics import YOLO

# 1. Muat model YOLOv8-Pose versi nano (paling ringan & cepat buat webcam)
model = YOLO('yolov8n-pose.pt')

# 2. Nyalakan webcam (angka 0 berarti kamera bawaan laptop)
cap = cv2.VideoCapture(0)

# Cek apakah webcam berhasil dibuka
if not cap.isOpened():
    print("Error: Webcam tidak bisa dibuka.")
    exit()

print("Webcam aktif! Tekan tombol 'q' di keyboard untuk keluar.")

# 3. Looping untuk membaca video frame demi frame
while True:
    ret, frame = cap.read()
    if not ret:
        print("Gagal membaca frame.")
        break

    # 4. Lakukan prediksi Pose Estimation pada frame saat ini
    results = model(frame)

    # 5. Gambar titik sendi (keypoints) dan garis rangka (skeleton) di atas frame
    annotated_frame = results[0].plot()

    # 6. Tampilkan hasilnya ke jendela layar
    cv2.imshow("YOLOv8 Pose Estimation - Webcam", annotated_frame)

    # 7. Berhenti jika tombol 'q' ditekan
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Bersihkan memori dan tutup jendela
cap.release()
cv2.destroyAllWindows()