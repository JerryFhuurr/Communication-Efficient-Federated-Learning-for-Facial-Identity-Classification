"""One scale per block, one symbol stream per tensor (CIFAR-10, s <= 127)."""
import struct
import numpy as np
from compression import llz_p, qsgd

HEADER = struct.Struct("<4sIBbH")  # block length, intervals, p (-1 dense), window


def quantize(x, block, levels, rng):
    if block < 1 or not 1 <= levels <= 127:
        raise ValueError("Invalid block length or signed-byte quantizer")
    flat = x.ravel()
    norms = np.empty((flat.size + block - 1) // block, dtype="<f8")
    codes = np.empty(flat.size, dtype=np.int8)
    for i, start in enumerate(range(0, flat.size, block)):
        q = qsgd.quantize(flat[start:start+block], levels=levels, rng=rng)
        norms[i] = q.norm
        codes[start:start+block] = q.codes
    return codes, norms


def reconstruct(codes, norms, block, levels, dtype):
    values = codes.astype(np.float64) / levels
    n = (values.size // block) * block
    values[:n].reshape(-1, block)[:] *= norms[:n//block, None]
    if n < values.size:
        values[n:] *= norms[-1]
    result = values.astype(dtype)
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite block reconstruction")
    return result


def pack(codes, norms, block, levels, p, window):
    # LLZ sees the entire tensor, including matches that cross scale boundaries.
    stream = codes.tobytes() if p == -1 else llz_p.encode(
        codes, alphabet_bound=levels, p=p, window_size=window)
    return HEADER.pack(b'BQ01', block, levels, p, window) + norms.tobytes() + stream


def unpack(packet, count, block, levels, p, window):
    if block <= 0 or HEADER.unpack_from(packet) != (b'BQ01', block, levels, p, window):
        raise ValueError("Wrong block configuration")
    num = (count + block - 1) // block
    norms = np.frombuffer(packet, '<f8', num, HEADER.size)
    if not np.isfinite(norms).all() or (norms < 0).any():
        raise ValueError("Invalid norm")
    body = packet[HEADER.size + norms.nbytes:]
    if p == -1:
        codes = np.frombuffer(body, np.int8)
    else:
        decoded = llz_p.unpack(body, max_symbols=count)
        if (decoded.p, decoded.alphabet_bound, decoded.window_size) != (p, levels, window):
            raise ValueError("LLZ metadata mismatch")
        codes = decoded.symbols
    if codes.shape != (count,) or (codes < -levels).any() or (codes > levels).any():
        raise ValueError("Invalid symbol stream")
    return codes, norms
