# Rekty AI Tools — Checkpoint LoRA Merger

App Gradio offline yang **menggabungkan (merge) 1+ file LoRA langsung ke dalam base checkpoint** diffusion model (Krea 2, Z-Image Turbo, Flux 1 & 2, SD 1.5/SDXL-Illustrious, SD3, Hunyuan, dsb). Hasilnya file `.safetensors` mandiri — **tidak perlu LoRA loader lagi** saat generate.

Fully offline: tidak butuh internet untuk menjalankannya, semua jalan di komputer lokal.

---

## 1. Persyaratan (Requirements)

Sebelum mulai, pastikan:

- **Windows** (skrip `.bat` khusus Windows)
- **Python 3.10 atau 3.11** sudah terinstall & masuk PATH.
  - Download: https://www.python.org/downloads/
  - Saat install **WAJIB centang "Add python.exe to PATH"**.
  - Cek: buka CMD/PowerShell, ketik `python --version`.
- File **base checkpoint** (`.safetensors` / `.ckpt` / `.pt` / `.pth` / `.gguf`)
- File **LoRA** (`.safetensors` / `.pt` / `.pth`) — sudah didownload dari CivitAI/TensorArt dsb.

---

## 2. Install

1. Ekstrak folder tool ini ke mana saja (misal `D:\rektyaitools`).
2. **Double-click `install.bat`** (atau jalankan dari terminal).
   Prosesnya:
   - Membuat virtual environment di folder `.venv`
   - Install Gradio, PyTorch (versi **CPU**), safetensors, gguf, numpy
   - Tunggu sampai muncul tulisan *"Installation complete! Run the app using run.bat"*
3. **Opsional — kalau punya GPU NVIDIA** (biar merge lebih cepat):
   Setelah `install.bat` selesai, buka CMD di folder ini lalu jalankan:
   ```
   .venv\Scripts\activate
   pip install torch --index-url https://download.pytorch.org/whl/cu121
   ```
   Ganti `cu121` dengan versi CUDA yang cocok untuk GPU kamu — cek di
   https://pytorch.org/get-started/locally/
   (Kalau tidak punya GPU, **lewati langkah ini** — versi CPU sudah cukup.)

---

## 3. Menjalankan App

**Double-click `run.bat`.**

Browser akan terbuka otomatis di `http://127.0.0.1:7860`.
Jangan tutup jendela CMD selama app masih dipakai.

---

## 4. Cara Penggunaan (Step by Step)

Tampilan app terbagi jadi kolom kiri (load & setting) dan kolom kanan (check & merge).

### Langkah 1 — Load base model
Ada 2 cara (pilih salah satu):
- **Upload**: tombol *"Base model (upload)"* → pilih file checkpoint.
- **Path** (disarankan untuk file besar): klik kanan file di Windows Explorer →
  **"Copy as path"** → paste ke kolom *"…atau tempel path base model"* →
  **hapus tanda kutip** `"` di awal & akhir. Contoh: `D:\models\checkpoint.safetensors`

### Langkah 2 — Load LoRA
- Bisa **lebih dari satu** file LoRA sekaligus (upload multiple / path dipisah enter).
- Caranya sama seperti base model: upload **atau** paste path.

### Langkah 3 — Atur berat (weight) tiap LoRA
Setiap LoRA yang terload otomatis muncul slider-nya:
- `1.0` = kekuatan asli saat dilatih
- nilai lebih kecil = efek lebih halus (misal `0.5`)
- nilai negatif = membalik efek LoRA (misal `-0.8`)
- Max 8 LoRA.

### Langkah 4 — Settings
| Setting | Keterangan |
|---------|-----------|
| **Compute precision** | Presisi saat hitung merge. `fp32` = paling aman & akurat; `fp16`/`bf16` = lebih cepat, hemat RAM, sedikit kurang presisi. |
| **Output precision** | Presisi file hasil. `keep original` = ikut presisi checkpoint asli. |
| **Device** | `cpu` = pasti jalan; `cuda` = lebih cepat kalau GPU + PyTorch CUDA terinstall. |
| **Output folder** | Folder tujuan file hasil. Default `./output`. |
| **Output filename** | Nama file hasil (tanpa ekstensi bebas, otomatis jadi `.safetensors`). Kosongkan → dibuat otomatis dengan timestamp. |

### Langkah 5 — Check compatibility (dry run) ⭐ WAJIB pertama kali
Klik **"Check compatibility (dry run)"** sebelum merge untuk kombinasi baru.
Hasilnya menunjukkan berapa layer LoRA yang cocok dengan base model:
- `✅ Full match` → aman di-merge
- `⚠️ Partial match` → tetap jalan, tapi beberapa layer dilewati
- `❌ No layers matched` → LoRA TIDAK kompatibel dengan base ini, jangan di-merge

### Langkah 6 — Merge & Save
Klik **"Merge & Save"**. Tunggu sampai selesai (file besar butuh beberapa menit).
Log menampilkan jumlah layer yang di-merge, dilewati, dan yang shape-nya mismatch.
File hasil muncul di bawah sebagai **"Merged model output"** dan tersimpan di Output folder.

### Bonus — Tools: Cek integritas file
Di kolom kanan bawah ada tab **"Tools — check output file"** untuk memeriksa
apakah sebuah checkpoint rusak (broken) atau tidak. Centang *"Deep check"* untuk
membaca semua tensor (lebih teliti, tapi lambat untuk file besar).

---

## 5. Format yang Didukung

**Checkpoint (base):** `.safetensors` (termasuk fp8-scaled), `.ckpt` / `.pt` / `.pth` / `.bin` (pickle — hati-hati, hanya buka file tepercaya), `.gguf`.

**LoRA:** `.safetensors`, `.pt`, `.pth`, `.ckpt`.

| Format LoRA | Suffix key | Matematika merge |
|-------------|-----------|------------------|
| Linear LoRA (Kohya/ComfyUI) | `lora_down.weight` / `lora_up.weight` | `up @ down * (alpha/rank)` |
| Linear LoRA (Diffusers/PEFT) | `lora_A.weight` / `lora_B.weight` | `up @ down * (alpha/rank)` |
| Conv2d LoRA | suffix sama, tensor 4D | flattened matmul, reshaped |
| LyCORIS LoKr | `lokr_w1` / `lokr_w2` | `kron(w1, w2)` |
| LyCORIS LoHa | `hada_w1_a/b`, `hada_w2_a/b` | Hadamard products |
| DoRA | `lora_magnitude_vector` / `dora_scale` | magnitude-normalized |

**Output selalu `.safetensors`**, apa pun format inputnya.

---

## 6. Catatan & Batasan

- Full model dimuat ke RAM (atau VRAM kalau `cuda`). Pastikan RAM cukup — patokkan ukuran file checkpoint.
- GGUF input di-dequantize dan disimpan sebagai safetensors; output GGUF **belum** didukung.
- Conv LoHa dengan `hada_t1`/`t2` dan LoHa 4D belum di-merge (dilaporkan sebagai shape mismatch, tidak dilewati diam-diam).
- Untuk file >10 GB, merge memakai metode streaming: RAM terpakai kira-kira sebesar satu tensor + file LoRA. Checkpoint 31 GB tetap bisa di-merge dengan RAM bebas 4–5 GB.
- Selalu jalankan *Check compatibility* dulu sebelum percaya hasil merge.

---

## 7. Utilitas Pendukung

Beberapa skrip baris perintah ikut disediakan (jalankan setelah `install.bat`):

- **`dump_keys.py`** — mencetak semua key + shape + dtype dari file `.safetensors` ke `.txt`:
  ```
  .venv\Scripts\python dump_keys.py "D:\models\ZImageTurbo_Rekty.safetensors"
  ```
  Berguna untuk inspeksi arsitektur / bikin tabel translasi key.
- **`diagnostics\`** — kumpulan script + `.bat` untuk debug format tertentu (fp8 scale, Comfy quant, LoKr, metadata). Lihat `diagnostics\readme.md`.

---

## 8. Troubleshooting

| Masalah | Solusi |
|---------|--------|
| `python` tidak dikenali saat install | Install ulang Python, centang **"Add python.exe to PATH"**. |
| Browser tidak terbuka otomatis | Buka manual: `http://127.0.0.1:7860` |
| `run.bat` bilang venv tidak ada | Jalankan `install.bat` dulu. |
| Merge lambat di laptop biasa | Wajar untuk file besar. Pakai `fp16` compute + tetap `cpu` kalau tanpa GPU. |
| LoRA tidak match sama sekali | LoRA memang untuk arsitektur lain. Coba base model yang cocok. |

---

## 9. Roadmap

Sedang aktif dikembangkan: algoritma merge lanjutan, utilitas checkpoint lain,
alat inspeksi model, dan fitur workflow.

---

*Author: Raxephion · rekty anjany*
