"""Re-encode only token_embd.weight of a Qwen4 UD-Q6_K shard 1 from Q6_K to Q8_0.

strata-split-2 refuses a non-Q8_0 token embedding (`fnx: token_embd.weight is not Q8_0`).
Unsloth Dynamic v3.5 UD-Q6_K stores that tensor as Q6_K. This writes a compatibility copy
of shard 1 and hard-links (or copies) shard 2. Originals are only read.

The Q6_K dequant and Q8_0 requant math is the proven conversion: relative RMSE vs the
dequantized Q6_K values is about 0.5%.

  python conv_emb.py --shard1 SRC1.gguf --out-dir OUT_DIR [--shard2 SRC2.gguf] [--copy-shard2]
"""
from __future__ import annotations

import argparse
import os
import shutil
import struct
import sys

import numpy as np


def sibling_shard2(shard1: str) -> str:
    base = os.path.basename(shard1)
    if "00001-of-00002" not in base:
        raise SystemExit("shard 1 name must contain 00001-of-00002 so shard 2 can be found next to it")
    return os.path.join(os.path.dirname(os.path.abspath(shard1)), base.replace("00001-of-00002", "00002-of-00002"))


def link_or_copy(src: str, dst: str, force_copy: bool) -> str:
    if os.path.exists(dst):
        return "already present"
    if not force_copy:
        try:
            os.link(src, dst)
            return "hard-linked"
        except OSError:
            pass
    shutil.copy2(src, dst)
    return "copied"


def convert(src: str, src2: str, out_dir: str, force_copy: bool) -> None:
    os.makedirs(out_dir, exist_ok=True)
    dst = os.path.join(out_dir, os.path.basename(src))
    dst2 = os.path.join(out_dir, os.path.basename(src2))
    src_abs, src2_abs = os.path.abspath(src), os.path.abspath(src2)
    if os.path.abspath(dst) == src_abs or os.path.abspath(dst2) == src2_abs:
        raise SystemExit("refusing to write the converted files on top of the originals; pick a different --out-dir")

    f = open(src, "rb")
    if f.read(4) != b"GGUF":
        raise SystemExit(f"{src} is not a GGUF file")
    ver, nt, nkv = struct.unpack("<IQQ", f.read(20))

    def rs():
        n = struct.unpack("<Q", f.read(8))[0]
        return f.read(n).decode("utf-8", "replace")

    align = 32

    def sv(t):
        nonlocal align
        sz = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
        if t in sz:
            b = f.read(sz[t])
            return struct.unpack({0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}[t], b)[0]
        if t == 8:
            return rs()
        if t == 9:
            et = struct.unpack("<I", f.read(4))[0]
            n = struct.unpack("<Q", f.read(8))[0]
            for _ in range(n):
                sv(et)
            return None
        raise SystemExit(f"unsupported GGUF value type {t}")

    for _ in range(nkv):
        k = rs()
        t = struct.unpack("<I", f.read(4))[0]
        v = sv(t)
        if k == "general.alignment":
            align = v
    ts = []
    for _ in range(nt):
        n = rs()
        nd = struct.unpack("<I", f.read(4))[0]
        d = struct.unpack("<" + "Q" * nd, f.read(8 * nd))
        tpos = f.tell()
        t = struct.unpack("<I", f.read(4))[0]
        off = struct.unpack("<Q", f.read(8))[0]
        ts.append(dict(name=n, dims=d, tpos=tpos, type=t, off=off))
    hdr_end = f.tell()
    data0 = (hdr_end + align - 1) // align * align
    emb_list = [t for t in ts if t["name"] == "token_embd.weight"]
    if not emb_list:
        raise SystemExit("token_embd.weight not found in shard 1")
    emb = emb_list[0]
    if emb["type"] == 8:
        raise SystemExit("token_embd.weight is already Q8_0; this conversion is only for the v3.5 UD-Q6_K file")
    if emb["type"] != 14:
        raise SystemExit(f"token_embd.weight has GGUF type {emb['type']}, expected Q6_K (14)")
    if max(t["off"] for t in ts) != emb["off"]:
        raise SystemExit("embedding is not last")
    nel = int(np.prod(emb["dims"]))
    fsize = os.path.getsize(src)
    src_bytes = fsize - (data0 + emb["off"])
    print("align", align, "data0", data0, "emb off", emb["off"], "nel", nel, "src bytes", src_bytes, "expect", nel // 256 * 210)
    if src_bytes != nel // 256 * 210:
        raise SystemExit("token_embd.weight size does not match Q6_K packing")
    f.seek(data0 + emb["off"])
    raw = np.frombuffer(f.read(src_bytes), dtype=np.uint8).reshape(-1, 210)
    nb = raw.shape[0]
    ql = raw[:, 0:128]
    qh = raw[:, 128:192]
    sc = raw[:, 192:208].view(np.int8).astype(np.float32)
    d = raw[:, 208:210].copy().view(np.float16).astype(np.float32)[:, 0]
    y = np.empty((nb, 256), dtype=np.float32)
    for half in range(2):
        qlh = ql[:, half * 64:(half + 1) * 64]
        qhh = qh[:, half * 32:(half + 1) * 32]
        sch = sc[:, half * 8:(half + 1) * 8]
        for l in range(32):
            is_ = l // 16
            h = qhh[:, l]
            q1 = ((qlh[:, l] & 0xF) | (((h >> 0) & 3) << 4)).astype(np.int32) - 32
            q2 = ((qlh[:, l + 32] & 0xF) | (((h >> 2) & 3) << 4)).astype(np.int32) - 32
            q3 = ((qlh[:, l] >> 4) | (((h >> 4) & 3) << 4)).astype(np.int32) - 32
            q4 = ((qlh[:, l + 32] >> 4) | (((h >> 6) & 3) << 4)).astype(np.int32) - 32
            base = half * 128
            y[:, base + l] = d * sch[:, is_] * q1
            y[:, base + l + 32] = d * sch[:, is_ + 2] * q2
            y[:, base + l + 64] = d * sch[:, is_ + 4] * q3
            y[:, base + l + 96] = d * sch[:, is_ + 6] * q4
    # requantize to Q8_0 (blocks of 32), ggml reference: d = max/127, q = round(x/d)
    b8 = y.reshape(-1, 32)
    amax = np.max(np.abs(b8), axis=1)
    dd = amax / 127.0
    idd = np.where(dd != 0, 1.0 / np.where(dd != 0, dd, 1), 0).astype(np.float32)
    q = np.rint(b8 * idd[:, None]).clip(-127, 127).astype(np.int8)
    dh = dd.astype(np.float16)
    deq = q.astype(np.float32) * dh.astype(np.float32)[:, None]
    err = deq - b8
    rel = float(np.sqrt((err ** 2).sum()) / np.sqrt((b8 ** 2).sum()))
    print("requant relative RMSE vs Q6_K values: %.5f" % rel, "max abs err", float(np.abs(err).max()))
    out = np.empty((b8.shape[0], 34), dtype=np.uint8)
    out[:, 0:2] = dh.view(np.uint8).reshape(-1, 2) if dh.dtype == np.float16 else dh.view(np.uint8).reshape(-1, 2)
    out[:, 2:] = q.view(np.uint8)
    f.close()
    with open(src, "rb") as fi, open(dst, "wb") as fo:
        left = data0 + emb["off"]
        while left:
            chunk = fi.read(min(left, 64 << 20))
            fo.write(chunk)
            left -= len(chunk)
        fo.write(out.tobytes())
    with open(dst, "r+b") as fo:
        fo.seek(emb["tpos"])
        fo.write(struct.pack("<I", 8))
    print("wrote", dst, os.path.getsize(dst), "delta", os.path.getsize(dst) - fsize)
    how = link_or_copy(src2, dst2, force_copy)
    print("part2", how, os.path.getsize(dst2))
    print("relative error %.5f (about 0.5%% is expected)" % rel)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Re-encode UD-Q6_K shard 1 token_embd.weight from Q6_K to Q8_0")
    ap.add_argument("--shard1", required=True, help="Unsloth UD-Q6_K shard 1 (read only)")
    ap.add_argument("--shard2", help="Unsloth UD-Q6_K shard 2 (default: sibling of --shard1)")
    ap.add_argument("--out-dir", required=True, help="folder for the converted shard 1 and the linked/copied shard 2")
    ap.add_argument("--copy-shard2", action="store_true", help="copy shard 2 instead of hard-linking it")
    a = ap.parse_args(argv)
    shard2 = a.shard2 or sibling_shard2(a.shard1)
    if not os.path.isfile(a.shard1):
        raise SystemExit(f"shard 1 not found: {a.shard1}")
    if not os.path.isfile(shard2):
        raise SystemExit(f"shard 2 not found: {shard2}")
    convert(a.shard1, shard2, a.out_dir, a.copy_shard2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
