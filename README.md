# SipakarPisang: Layanan Flask (CNN)

Layanan Flask untuk SipakarPisang. Ia menerima foto daun pisang, menjalankan model EfficientNetB0, lalu membalas JSON berisi probabilitas tiap penyakit, status penolakan, dan gejala yang terdeteksi. Layanan ini dipanggil oleh aplikasi Laravel.

- Aplikasi Laravel: https://github.com/UsmanFauzi47/sipakar_pisang
- Tutorial video: [LINK PLAYLIST]. Model dilatih di Episode 2, layanan ini dibangun di Episode 3.

## Isi repositori

| File | Fungsi |
| --- | --- |
| `app.py` | Layanan Flask (`/health` dan `/analyze`) |
| `sipakar-model-v3-finetuned.keras` | Model EfficientNetB0 hasil fine-tuning (versi 3) |
| `sipakar-class-indices-v3.json` | Pasangan nomor kelas dan nama kelas |
| `requirements.txt` | Pustaka Python beserta versinya |
| `test_*.jpg` | Foto contoh untuk uji cepat |

## Kebutuhan

- Python 3.11 sampai 3.13 (`requirements.txt` memakai `numpy==2.4.0`, yang butuh Python 3.11 ke atas)
- Windows, macOS, atau Linux. TensorFlow di Windows berjalan di CPU, jadi peringatan tentang GPU boleh diabaikan.

## Menjalankan

Contoh untuk Windows PowerShell:

```powershell
git clone https://github.com/UsmanFauzi47/sipakar_pisang_py.git
cd sipakar_pisang_py
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python app.py
```

Server menyala di `http://127.0.0.1:5000`. Model dimuat saat server menyala, jadi start pertama agak lama. Karena `app.py` memakai `debug=True`, Flask memulai ulang dirinya sendiri sehingga pesan `Loading model...` muncul dua kali. Itu normal. Biarkan jendela ini tetap terbuka selama Laravel dipakai.

Cek dari terminal lain:

```powershell
curl.exe http://127.0.0.1:5000/health
curl.exe -F "image=@test_black.jpg" http://127.0.0.1:5000/analyze
```

## API

### `GET /health`

Mengembalikan `status` (`ok`), `message`, nama `model`, dan daftar `classes`.

### `POST /analyze`

Menerima form multipart dengan satu field bernama `image` (file gambar).

Langkah di dalamnya:

1. Foto diubah ke RGB berukuran 224 x 224, lalu dipersiapkan dengan `preprocess_input` EfficientNet.
2. Model menghasilkan probabilitas untuk tujuh kelas: enam kondisi daun dan `not_banana`.
3. Jika kelas teratas adalah `not_banana` dan probabilitasnya 0,5 ke atas, foto ditolak.
4. Jika tidak, setiap penyakit dengan probabilitas 0,15 ke atas ikut menyumbang gejalanya. Nilai `confidence` sebuah gejala adalah probabilitas terbesar di antara penyakit yang menyumbangnya.

Balasan sukses (bentuknya, nilainya dipersingkat):

```
{
  "success": true,
  "rejected": false,
  "top_disease": "P1",
  "top_confidence": ...,
  "ml_probabilities": { "P1": ..., "P2": ..., "P3": ..., "P4": ..., "P5": ..., "P7": ... },
  "symptoms": { "G1": true, "G2": true, "G3": true, "G4": false, ... "G10": false },
  "confidence": { "G1": ..., "G2": ..., ... "G10": 0.0 },
  "detected": ["G1", "G2", "G3", "G7"]
}
```

Balasan jika foto bukan daun pisang (status HTTP tetap 200):

```
{
  "success": false,
  "rejected": true,
  "reason": "not_banana",
  "message": "Gambar terdeteksi bukan daun pisang.",
  "ml_probabilities": { ... },
  "top_detected": "not_banana",
  "top_confidence": ...
}
```

Balasan error:

- `400` dengan `{"error": "No image uploaded"}` jika field `image` tidak ada.
- `500` dengan `{"error": "<pesan>"}` untuk kesalahan lain di dalam proses, termasuk file yang bukan gambar.

### Kelas dan gejala

| Kode | Kondisi | Gejala yang dikirim |
| --- | --- | --- |
| P1 | Black Sigatoka | G1, G2, G3, G7 |
| P2 | Yellow Sigatoka | G1, G3, G4, G7 |
| P3 | Fusarium Wilt | G4, G5, G6 |
| P4 | Bacterial Wilt | G4, G5, G6 |
| P5 | Healthy Leaf | G8 |
| P7 | Insect Pest | G6, G9, G10 |

Kelas `not_banana` tidak punya kode penyakit. Ia hanya dipakai untuk menolak foto.

## Model

Model dan daftar kelas dibaca dari `MODEL_PATH` dan `CLASS_PATH` di bagian atas `app.py`. `sipakar-class-indices-v3.json` berisi nomor lalu nama (misalnya `0` untuk `bacterial-wilt`). Model dilatih di Google Colab pada Episode 2.

Kalau Anda mengganti file model atau daftar kelas, pastikan keduanya sepasang. Daftar kelas versi mentah dari Colab berbentuk nama-lalu-nomor, dan kalau tertukar akan muncul `KeyError` saat foto dikirim.

## Menyambung ke Laravel

Di `.env` aplikasi Laravel, isi:

```
PYTHON_API_URL=http://127.0.0.1:5000
```

Laravel memanggil `PYTHON_API_URL` + `/analyze`. Jalankan layanan Flask ini lebih dulu sebelum mencoba diagnosa dari Laravel.

## Dataset dan kredit

Model dilatih dari:

Mafi, M. M. H. M., Sifat, R. M., Moazzam, M. G., & Uddin, M. S. (2023). *Banana Disease Recognition Dataset* (Version 1) [Data set]. Mendeley Data. https://doi.org/10.17632/79w2n6b4kf.1

Dataset berlisensi [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## Catatan

- Dibuat untuk pembelajaran dan penelitian, bukan pengganti penilaian ahli tanaman. Angka akurasi berasal dari data validasi dan tidak menjamin hasil yang sama pada foto lapangan.
- `app.run(debug=True)` hanya cocok untuk dijalankan di komputer sendiri. Untuk server publik, gunakan server WSGI dan matikan mode debug.

## Lisensi

Kode berlisensi MIT, lihat [LICENSE](LICENSE). Dataset mengikuti lisensinya sendiri (CC BY 4.0).
