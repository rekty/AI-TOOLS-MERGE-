r"""
dump_keys.py
------------
Utilitas kecil buat "ngintip" isi file .safetensors (base checkpoint ATAU
LoRA) -- nampilin semua key + shape + dtype-nya, lalu simpan ke file .txt.

Cara pakai:
    python dump_keys.py "D:\path\ke\ZImageTurbo_Rekty.safetensors"
    python dump_keys.py "D:\path\ke\zit-R-somelora.safetensors"

Hasilnya disimpan otomatis sebagai <nama_file>_keys.txt di folder yang sama
tempat kamu jalanin skrip ini. File itu yang nanti tinggal di-paste isinya
ke chat, biar bisa dibikinin tabel translasi presisi (kayak Krea2) buat
arsitektur itu.

Cukup butuh library `safetensors` (biasanya udah ada kalau kamu udah pakai
ComfyUI / AI Toolkit). Kalau belum ada:
    pip install safetensors
"""

import sys
import os

try:
    from safetensors import safe_open
except ImportError:
    print("Library 'safetensors' belum ke-install. Jalankan dulu:")
    print("    pip install safetensors")
    sys.exit(1)


def dump(path: str) -> str:
    if not os.path.isfile(path):
        print(f"File nggak ketemu: {path}")
        sys.exit(1)

    lines = []
    lines.append(f"FILE: {path}")
    lines.append(f"SIZE: {os.path.getsize(path) / (1024**2):.1f} MB")
    lines.append("")

    with safe_open(path, framework="pt", device="cpu") as f:
        meta = f.metadata()
        if meta:
            lines.append("=== METADATA ===")
            for k, v in meta.items():
                # metadata value bisa panjang banget (kadang isi training config) -> potong
                v_short = (v[:200] + "...(dipotong)") if isinstance(v, str) and len(v) > 200 else v
                lines.append(f"  {k}: {v_short}")
            lines.append("")

        keys = sorted(f.keys())
        lines.append(f"=== TOTAL KEYS: {len(keys)} ===")
        lines.append("")

        for k in keys:
            slice_ = f.get_slice(k)
            shape = tuple(slice_.get_shape())
            dtype = slice_.get_dtype()
            lines.append(f"{k}\tshape={shape}\tdtype={dtype}")

    out_path = os.path.splitext(path)[0] + "_keys.txt"
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))

    print(f"✅ Selesai. {len(keys)} key ditemukan.")
    print(f"   Disimpan ke: {out_path}")
    print()
    print("Preview 15 key pertama:")
    for k in keys[:15]:
        print(f"  {k}")
    if len(keys) > 15:
        print(f"  ... ({len(keys) - 15} key lainnya, cek file txt-nya)")

    return out_path


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Cara pakai: python dump_keys.py <path_ke_file.safetensors>")
        print('Contoh    : python dump_keys.py "D:\\models\\ZImageTurbo_Rekty.safetensors"')
        sys.exit(1)

    dump(sys.argv[1])
