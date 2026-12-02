
import cv2
import numpy as np

def ekstrak_fitur(nama_file):
    gambar = cv2.imread(nama_file)

    if gambar is None:
        print("Gambar tidak ditemukan:", nama_file)
        exit()

    gambar = cv2.resize(gambar, (256, 256))
    hsv = cv2.cvtColor(gambar, cv2.COLOR_BGR2HSV)

    hist = cv2.calcHist([hsv], [0, 1, 2], None, [8, 8, 8],
                        [0, 180, 0, 256, 0, 256])

    fitur = hist.flatten()
    return fitur / fitur.sum()


def cosine_similarity(a, b):
    return float(np.dot(a, b) /
                 (np.linalg.norm(a) * np.linalg.norm(b)))


gambar_a = "pantai1.jpg"
gambar_b = "hutan.jpg"

fitur1 = ekstrak_fitur(gambar_a)
fitur2 = ekstrak_fitur(gambar_b)

skor = cosine_similarity(fitur1, fitur2)
print(f"Skor kemiripan {gambar_a} vs {gambar_b}: {skor:.4f} ({skor * 100:.2f}%)")

skor_sama = cosine_similarity(fitur1, fitur1)
print(f"Skor kemiripan {gambar_a} vs dirinya sendiri: {skor_sama:.4f}")
