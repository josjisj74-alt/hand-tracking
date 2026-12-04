# Hand Tracking Efek Visual

Aplikasi webcam yang memunculkan efek visual dari gestur tangan, dibuat dengan Python, OpenCV, MediaPipe, dan NumPy.

## Daftar gestur

| Gestur | Efek |
|---|---|
| Telunjuk | Partikel hati |
| Dua telunjuk berdekatan | Love besar |
| Jempol atas | Bintang emas |
| Jempol bawah | Hujan petir |
| Metal | Disko laser |
| Peace | Confetti |
| Telapak terbuka | Bola sihir |
| Kepalan | Api |
| OK | Cincin neon |

## Cara menjalankan (Windows, Python 3.12)

```
py -3.12 -m venv venv
.\venv\Scripts\python.exe -m pip install mediapipe==0.10.21 numpy==1.26.4 opencv-python==4.11.0.86 opencv-contrib-python==4.11.0.86
.\venv\Scripts\python.exe main.py
```

Tekan **H** untuk menampilkan panduan gestur, **Q** untuk keluar.
