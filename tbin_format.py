"""Custom Q4_0 .tbin v1.1 binary container writer/reader with CRC32C verification."""
from __future__ import annotations

import json
import struct
from typing import Dict, List, Tuple

import numpy as np

TBIN_MAGIC = b"TBIN"
TBIN_VERSION = 11  # v1.1
DTYPE_F32 = 0
DTYPE_Q4_0 = 1
Q4_BLOCK_SIZE = 32

# Precomputed Castagnoli CRC32C table
def _make_crc32c_table() -> List[int]:
    poly = 0x82F63B78
    table = []
    for i in range(256):
        c = i
        for _ in range(8):
            c = (c >> 1) ^ poly if (c & 1) else (c >> 1)
        table.append(c)
    return table


_CRC32C_TABLE = _make_crc32c_table()


def crc32c(data: bytes) -> int:
    c = 0xFFFFFFFF
    tbl = _CRC32C_TABLE
    for b in data:
        c = tbl[(c ^ b) & 0xFF] ^ (c >> 8)
    return c ^ 0xFFFFFFFF


def quantize_q4_0(arr: np.ndarray) -> Tuple[bytes, int]:
    """Pack float32 tensor into Q4_0 blocks (2-byte fp16 scale + 16-byte nibbles per 32 floats)."""
    flat = np.asarray(arr, dtype=np.float32).ravel()
    pad = (-flat.size) % Q4_BLOCK_SIZE
    if pad:
        flat = np.pad(flat, (0, pad), mode="constant")
    blocks = flat.reshape(-1, Q4_BLOCK_SIZE)
    amax = np.max(np.abs(blocks), axis=1, keepdims=True)
    scales = np.where(amax > 0.0, amax / 7.0, 0.0).astype(np.float16)
    inv_scales = np.where(scales.astype(np.float32) > 0.0, 1.0 / scales.astype(np.float32), 0.0)
    q = np.clip(np.rint(blocks * inv_scales), -8, 7).astype(np.int16) + 8  # [0, 15]
    lo = q[:, :16].astype(np.uint8)
    hi = q[:, 16:].astype(np.uint8)
    packed = (lo | (hi << 4)).astype(np.uint8)
    scale_bytes = scales.tobytes()
    out = np.empty((blocks.shape[0], 18), dtype=np.uint8)
    out[:, :2] = np.frombuffer(scale_bytes, dtype=np.uint8).reshape(-1, 2)
    out[:, 2:] = packed
    return out.tobytes(), int(flat.size)


def dequantize_q4_0(raw: bytes, shape: Tuple[int, ...]) -> np.ndarray:
    """Unpack Q4_0 bytes back to float32 ndarray of the given shape."""
    n_blocks = len(raw) // 18
    buf = np.frombuffer(raw, dtype=np.uint8).reshape(n_blocks, 18)
    scales = buf[:, :2].copy().view(np.float16).astype(np.float32)  # (n_blocks, 1)
    packed = buf[:, 2:]
    lo = (packed & 0x0F).astype(np.float32) - 8.0
    hi = (packed >> 4).astype(np.float32) - 8.0
    vals = np.concatenate([lo, hi], axis=1) * scales
    total = int(np.prod(shape))
    return vals.ravel()[:total].reshape(shape)


def write_tbin(path: str, metadata: Dict, tensors: Dict[str, np.ndarray], quant: str = "q4_0") -> Dict:
    """Write a complete .tbin v1.1 file with CRC32C checksum."""
    manifest = []
    payload_parts: List[bytes] = []
    offset = 0

    for name, arr in tensors.items():
        arr_f32 = np.asarray(arr, dtype=np.float32)
        use_q4 = quant == "q4_0" and arr_f32.ndim >= 2 and arr_f32.size >= Q4_BLOCK_SIZE
        if use_q4:
            blob, _ = quantize_q4_0(arr_f32)
            dtype_code = DTYPE_Q4_0
        else:
            blob = arr_f32.tobytes()
            dtype_code = DTYPE_F32
        manifest.append(
            {
                "name": name,
                "dtype": dtype_code,
                "shape": list(arr_f32.shape),
                "offset": offset,
                "length": len(blob),
            }
        )
        payload_parts.append(blob)
        offset += len(blob)

    meta_full = dict(metadata)
    meta_full["quant"] = quant
    meta_full["tensors"] = manifest
    meta_bytes = json.dumps(meta_full, separators=(",", ":")).encode("utf-8")

    # Header: magic(4) + version(u16) + flags(u16) + meta_len(u32) + n_tensors(u32) + crc32c(u32) = 20 bytes
    body = meta_bytes + b"".join(payload_parts)
    checksum = crc32c(body)
    header = struct.pack("<4sHHIII", TBIN_MAGIC, TBIN_VERSION, 0, len(meta_bytes), len(manifest), checksum)

    with open(path, "wb") as f:
        f.write(header)
        f.write(body)

    return {
        "path": path,
        "bytes": len(header) + len(body),
        "n_tensors": len(manifest),
        "crc32c": f"{checksum:08x}",
        "quant": quant,
    }


def read_tbin(path: str, verify_crc: bool = True) -> Tuple[Dict, Dict[str, np.ndarray]]:
    """Read and optionally CRC32C-verify a .tbin v1.1 file."""
    with open(path, "rb") as f:
        header = f.read(20)
        if len(header) != 20:
            raise ValueError("Truncated .tbin header")
        magic, version, _flags, meta_len, n_tensors, expected_crc = struct.unpack("<4sHHIII", header)
        if magic != TBIN_MAGIC:
            raise ValueError(f"Invalid .tbin magic: {magic!r}")
        if version != TBIN_VERSION:
            raise ValueError(f"Unsupported .tbin version: {version}")
        body = f.read()

    if verify_crc:
        actual_crc = crc32c(body)
        if actual_crc != expected_crc:
            raise ValueError(f"CRC32C mismatch: expected {expected_crc:08x}, got {actual_crc:08x}")

    meta = json.loads(body[:meta_len].decode("utf-8"))
    payload = body[meta_len:]
    tensors: Dict[str, np.ndarray] = {}
    for entry in meta["tensors"]:
        raw = payload[entry["offset"] : entry["offset"] + entry["length"]]
        shape = tuple(entry["shape"])
        if entry["dtype"] == DTYPE_Q4_0:
            tensors[entry["name"]] = dequantize_q4_0(raw, shape)
        else:
            tensors[entry["name"]] = np.frombuffer(raw, dtype=np.float32).reshape(shape).copy()

    if len(tensors) != n_tensors:
        raise ValueError(f"Tensor count mismatch: expected {n_tensors}, got {len(tensors)}")
    return meta, tensors
