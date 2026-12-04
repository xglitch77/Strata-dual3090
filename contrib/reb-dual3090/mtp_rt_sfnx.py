"""reb-dual3090: the split engine's (sFNX) draft-layer files for Qwen4-35B-A3B, from tools/qwen4_mtp_rt.py's rt dir + the MTP GGUF.
Adds what sFNX's MtpFiles reads that the main engine's pack leaves out (the draft layer's QSA indexer), and writes the
routed experts as experts-q4_0.bin ([gate all][up all][down all], FNX_MTP_EXPERTS=q4_0) from the per-expert blobs.
    python mtp_rt_sfnx.py --rt RT_DIR --gguf mtp-Qwen4-35B-A3B-Q8_0.gguf --out OUT_DIR
"""
import argparse, shutil, sys
from pathlib import Path
import numpy as np
import gguf

H, FF, NE = 2048, 512, 256

def q8_0_bytes(x):
    b = np.ascontiguousarray(x, dtype=np.float32).reshape(-1, 32)
    amax = np.abs(b).max(axis=1); d = amax / 127.0
    inv = np.where(d > 0, 1.0 / np.where(d > 0, d, 1.0), 0.0).astype(np.float32)
    q = np.round(b * inv[:, None]).astype(np.int8)
    out = np.empty((b.shape[0], 34), dtype=np.uint8)
    out[:, :2] = d.astype(np.float16).view(np.uint8).reshape(-1, 2); out[:, 2:] = q.view(np.uint8)
    return out.tobytes()

def deq(t):
    raw = np.ascontiguousarray(t.data)
    name = gguf.GGMLQuantizationType(int(t.tensor_type)).name
    if name == "F32": v = raw.view(np.float32)
    elif name == "BF16": v = (raw.view(np.uint16).astype(np.uint32) << 16).view(np.float32)
    else: v = gguf.quants.dequantize(raw, t.tensor_type)
    return np.asarray(v, dtype=np.float32).reshape([int(s) for s in reversed(t.shape)])

ap = argparse.ArgumentParser(); ap.add_argument("--rt", required=True); ap.add_argument("--gguf", required=True); ap.add_argument("--out", required=True)
a = ap.parse_args()
rt, out = Path(a.rt), Path(a.out); out.mkdir(parents=True, exist_ok=True)
tens = {t.name: t for t in gguf.GGUFReader(a.gguf).tensors}
dense = bytearray((rt / "dense.bin").read_bytes())
lines = (rt / "dense.txt").read_text().strip().splitlines()
def emit(name, kind, rows, cols, raw):
    pad = (-len(dense)) % 256
    dense.extend(b"\0" * pad); off = len(dense); dense.extend(raw)
    lines.append(f"{name} {kind} {rows} {cols} {off} {len(raw)}")
qp, kp = deq(tens["blk.40.indexer.q_proj.weight"]), deq(tens["blk.40.indexer.k_proj.weight"])
assert qp.shape == (512, H) and kp.shape == (128, H), (qp.shape, kp.shape)
emit("self_attn.indexer.index_qk_proj.weight", "q8_0", 640, H, q8_0_bytes(np.concatenate([qp, kp], 0)))
for src, dst in [("blk.40.indexer.q_norm.weight", "self_attn.indexer.q_layernorm.weight"), ("blk.40.indexer.k_norm.weight", "self_attn.indexer.k_layernorm.weight")]:
    v = deq(tens[src]).reshape(-1); emit(dst, "f32", 1, v.size, v.astype(np.float32).tobytes())
(out / "dense.bin").write_bytes(bytes(dense)); (out / "dense.txt").write_text("\n".join(lines) + "\n")
# experts: per-expert [gate FF rows | up FF rows | down H rows] Q4_0 blobs -> planes
gu_row, d_row = H // 32 * 18, FF // 32 * 18
blob = 2 * FF * gu_row + H * d_row
e = np.fromfile(rt / "experts.bin", dtype=np.uint8)
assert e.size == NE * blob, (e.size, NE * blob)
e = e.reshape(NE, blob)
with open(out / "experts-q4_0.bin", "wb") as f:
    f.write(np.ascontiguousarray(e[:, :FF * gu_row]).tobytes())
    f.write(np.ascontiguousarray(e[:, FF * gu_row:2 * FF * gu_row]).tobytes())
    f.write(np.ascontiguousarray(e[:, 2 * FF * gu_row:]).tobytes())
shutil.copy(rt / "draft_vocab.bin", out / "draft_vocab.bin") if (rt / "draft_vocab.bin").exists() else None
print("OK", out, len(lines), "dense tensors")
