# Lisensi Checkpoint — Rekty AI Tools

Checkpoint yang dikembangkan/dirilis adalah **turunan (derivative)** dari model
dasar tertentu. Karena itu, setiap checkpoint wajib menyertakan lisensi dari
**model dasar** yang dipakainya, sesuai ketentuan lisensi tersebut. File di
folder `licenses/` ini adalah teks lisensi resmi per arsitektur, diambil dari
sumber resmi (Hugging Face / situs pembuat model).

> Catatan: ini bukan nasihat hukum. Baca & patuhi lisensi asli masing-masing
> model dasar sebelum merilis checkpoint turunan.

## Daftar lisensi

| Arsitektur / model dasar | Developer | Lisensi | File | Syarat singkat |
|---|---|---|---|---|
| Krea 2 (Raw / Turbo) | Krea.ai | Krea 2 Community License | [`LICENSE-Krea-2-Community.txt`](licenses/LICENSE-Krea-2-Community.txt) | Komersial gratis s.d. $1 jt/thn; nama model wajib diawali "Krea 2 ..."; wajib content filter; ada Acceptable Use Policy |
| Z-Image Turbo | Tongyi-MAI / Alibaba | Apache 2.0 | [`LICENSE-Z-Image-Turbo.txt`](licenses/LICENSE-Z-Image-Turbo.txt) | Permisif; pertahankan salinan lisensi & notice saat redistribusi |
| FLUX.1 [dev] | Black Forest Labs | FLUX.1 [dev] Non-Commercial License v1.1.1 | [`LICENSE-FLUX-1-dev.txt`](licenses/LICENSE-FLUX-1-dev.txt) | Non-komersial saja; sertakan Attribution Notice & salinan lisensi |
| SD 1.5 (dan turunannya) | RunwayML / CompVis | CreativeML Open RAIL-M | [`LICENSE-SD-1.5-RAIL-M.txt`](licenses/LICENSE-SD-1.5-RAIL-M.txt) | Boleh komersial; wajib sertakan larangan penggunaan (Attachment A) di semua turunan |
| SDXL (incl. Illustrious) | Stability AI | CreativeML Open RAIL++-M | [`LICENSE-SDXL-RAIL-pp-M.txt`](licenses/LICENSE-SDXL-RAIL-pp-M.txt) | Boleh komersial; wajib sertakan larangan penggunaan (Attachment A) di semua turunan |
| SD3 / SD3.5 | Stability AI | Stability AI Community License | [`LICENSE-SD3-StabilityAI-Community.txt`](licenses/LICENSE-SD3-StabilityAI-Community.txt) | Komersial gratis s.d. $1 jt/thn + wajib registrasi; atribusi "Powered by Stability AI"; dilarang untuk create/improve foundational gen AI |
| Hunyuan (Image/Video) | Tencent | Tencent Hunyuan Community License | [`LICENSE-Hunyuan-Community.txt`](licenses/LICENSE-Hunyuan-Community.txt) | **TIDAK berlaku di EU, UK, Korea Selatan**; wajib sertakan Notice "Tencent Hunyuan ..."; larangan pakai di luar Territory; syarat 100 jt MAU utk komersial besar |

## Cara pakai saat rilis checkpoint

1. Tentukan arsitektur model dasar dari checkpoint yang dirilis (lihat
   `dump_keys.py` / hasil merge).
2. Salin file lisensi yang sesuai dari folder `licenses/` ke folder release
   checkpoint (letakkan sebagai `LICENSE.md` atau `LICENSE.txt`).
3. Ikuti kewajiban tambahan model dasar, mis.:
   - **Krea 2**: nama model diawali `Krea 2` + wajib Notice + content filter.
   - **FLUX.1 dev**: sertakan Attribution Notice BFL di file `Notice`.
   - **SD3/SD3.5**: atribusi "This Stability AI Model is licensed under the
     Stability AI Community License, Copyright © Stability AI Ltd." + tampilkan
     "Powered by Stability AI".
   - **Hunyuan**: sertakan Notice "Tencent Hunyuan is licensed under the Tencent
     Hunyuan Community License Agreement, Copyright © 2024 Tencent." + pastikan
     distribusi sesuai Territory.
4. Checkpoint hasil merge yang mengandung beberapa arsitektur/LoRA: sertakan
   **semua** lisensi model dasar yang relevan.

## Sumber resmi

- Krea 2: https://huggingface.co/krea/Krea-2-Turbo
- Z-Image Turbo: https://huggingface.co/Tongyi-MAI/Z-Image-Turbo
- FLUX.1-dev: https://huggingface.co/black-forest-labs/FLUX.1-dev
- SD 1.5: https://github.com/CompVis/stable-diffusion
- SDXL: https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0
- SD3/SD3.5: https://huggingface.co/stabilityai/stable-diffusion-3.5-medium
- Hunyuan: https://github.com/Tencent-Hunyuan/HunyuanVideo

## Catatan per arsitektur

- **FLUX.2**: belum ada lisensi resmi yang terkonfirmasi di sumber ini. Sebelum
  merilis turunan FLUX.2, cek lisensi resmi dari Black Forest Labs / halaman
  model yang kamu pakai, lalu tambahkan file lisensinya ke folder ini.
- **Illustrious** adalah turunan SDXL → ikut lisensi CreativeML Open RAIL++-M.
