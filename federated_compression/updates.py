"""PyTorch/Flower adapter for standalone QSGD model-delta packets.

This module deliberately contains no dataset or model-class imports. Any
Flower application using named floating PyTorch state dictionaries can reuse
it without depending on the CelebA demonstration task.
"""

import math

from flwr.app import ConfigRecord, MetricRecord
import numpy as np
import torch

from compression import qsgd, qsgd_llz
from compression.registry import REGISTRY, get_codec

CODEC = "qsgd-l2-dense-v1"
CODECS = {name: codec.wire_id for name, codec in REGISTRY.items()}
CODECS["topk-ef"] = "topk-f32-u32-ef-v1"
CODECS["qsgd-llz-adaptive"] = "qsgd-llz-adaptive-v1"
__all__ = ["CODEC", "CODECS", "compression_settings", "llz_settings",
           "update_metadata", "encode_update", "encode_update_with_stats",
           "decode_update"]


def compression_settings(config):
    method = config.get("compression", "none")
    levels = config.get("qsgd-levels", 127)
    if method not in ("none", "qsgd", "qsgd-llz", "qsgd-llz-adaptive", "topk-ef"):
        raise ValueError("compression must be none, qsgd, qsgd-llz, qsgd-llz-adaptive, or topk-ef")
    if isinstance(levels, bool) or not isinstance(levels, int) or not 1 <= levels <= 65535:
        raise ValueError("qsgd-levels must be an integer in [1, 65535]")
    if method == "qsgd-llz":
        llz_settings(config, levels=levels)
    if method == "qsgd-llz-adaptive":
        from federated_compression.adaptive_llz import settings
        settings(config, levels=levels)
    if method == "topk-ef":
        k = config.get("topk-k", 124000)
        if type(k) is not int or not 1 <= k < 2**32:
            raise ValueError("topk-k must be a positive uint32 integer")
    return method, levels


def llz_settings(config, *, levels=None):
    p, window = config.get("llz-p", 0), config.get("llz-window", 128)
    if type(p) is not int or p < 0:
        raise ValueError("llz-p must be a nonnegative integer")
    if levels is not None and p > 2 * levels:
        raise ValueError("llz-p must not exceed twice qsgd-levels")
    if type(window) is not int or not 1 <= window <= 65535:
        raise ValueError("llz-window must be an integer in [1, 65535]")
    return p, window


def update_metadata(*, method="qsgd", levels, server_round, llz_p=0, llz_window=128):
    if method not in CODECS:
        raise ValueError("Expected a supported QSGD upload method")
    metadata = {"codec": CODECS[method], "server-round": server_round, "levels": levels}
    if method == "qsgd-llz":
        llz_settings({"llz-p": llz_p, "llz-window": llz_window}, levels=levels)
        metadata.update({"llz-p": llz_p, "llz-window": llz_window})
    return metadata


def encode_update(trained, reference, *, levels, seed, server_round, client_id,
                  method="qsgd", llz_p=0, llz_window=128):
    """Encode a named model delta, one self-contained packet per tensor."""
    packets, _ = encode_update_with_stats(
        trained, reference, levels=levels, seed=seed, server_round=server_round,
        client_id=client_id, method=method, llz_p=llz_p, llz_window=llz_window)
    return packets


def encode_update_with_stats(trained, reference, *, levels, seed, server_round,
                             client_id, method="qsgd", llz_p=0, llz_window=128):
    """Encode a model delta and measure LLZ error relative to QSGD codes.

    The reported reconstruction error is introduced by LLZ only: its reference
    is the dequantized QSGD tensor, rather than the original full-precision delta.
    """
    update_metadata(method=method, levels=levels, server_round=server_round,
                    llz_p=llz_p, llz_window=llz_window)
    if set(trained) != set(reference):
        raise ValueError("Model tensor names differ from reference")
    rng = np.random.default_rng(np.random.SeedSequence(
        [seed, server_round, client_id, 0x51534744]))
    packets = {}
    stats = dict(qsgd_quantization_squared_error=0.0,
                 qsgd_input_squared_norm=0.0, qsgd_max_abs_error=0.0,
                 qsgd_coordinate_count=0,
                 llz_code_squared_error=0.0, llz_reconstruction_squared_error=0.0,
                 llz_qsgd_squared_norm=0.0, llz_max_code_error=0,
                 llz_symbol_count=0)
    for name in sorted(reference):
        value, base = trained[name].detach().cpu(), reference[name].detach().cpu()
        if value.shape != base.shape or value.dtype != base.dtype:
            raise ValueError(f"Model shape/dtype mismatch: {name}")
        if value.dtype not in (torch.float32, torch.float64):
            raise ValueError(f"QSGD requires floating model tensors: {name}")
        delta = (value - base).numpy()
        quantized = qsgd.quantize(delta, levels=levels, rng=rng)
        qsgd_values = qsgd.dequantize(quantized).astype(np.float64)
        full_values = delta.astype(np.float64)
        quantization_error = qsgd_values - full_values
        stats["qsgd_quantization_squared_error"] += float(
            np.sum(quantization_error * quantization_error, dtype=np.float64))
        stats["qsgd_input_squared_norm"] += float(
            np.sum(full_values * full_values, dtype=np.float64))
        stats["qsgd_max_abs_error"] = max(
            stats["qsgd_max_abs_error"],
            float(np.max(np.abs(quantization_error), initial=0.0)))
        stats["qsgd_coordinate_count"] += int(quantized.codes.size)
        codec = get_codec(method)
        packet = codec.pack(quantized, llz_p, llz_window)
        if codec.secondary:
            restored = codec.unpack(packet, base.numel(), llz_p, llz_window)
            code_error = (restored.codes.astype(np.int64) -
                          quantized.codes.astype(np.int64))
            llz_values = qsgd.dequantize(restored).astype(np.float64)
            reconstruction_error = llz_values - qsgd_values
            stats["llz_code_squared_error"] += float(
                np.sum(code_error * code_error, dtype=np.float64))
            stats["llz_reconstruction_squared_error"] += float(
                np.sum(reconstruction_error * reconstruction_error, dtype=np.float64))
            stats["llz_qsgd_squared_norm"] += float(
                np.sum(qsgd_values * qsgd_values, dtype=np.float64))
            stats["llz_max_code_error"] = max(
                stats["llz_max_code_error"],
                int(np.max(np.abs(code_error), initial=0)))
            stats["llz_symbol_count"] += int(quantized.codes.size)
        packets[name] = packet
    return ConfigRecord(packets), stats


def decode_update(content, reference, *, levels, server_round, method="qsgd",
                  llz_p=0, llz_window=128):
    """Validate and decode a complete update before weighted aggregation."""
    if set(content) != {"qsgd", "update", "metrics", "client"}:
        raise ValueError("Expected QSGD packets, update metadata, and metrics only")
    packets, metadata, metrics = content["qsgd"], content["update"], content["metrics"]
    if not isinstance(packets, ConfigRecord) or not isinstance(metadata, ConfigRecord):
        raise ValueError("QSGD payload and metadata must be ConfigRecords")
    expected = update_metadata(method=method, levels=levels, server_round=server_round,
                               llz_p=llz_p, llz_window=llz_window)
    if (dict(metadata) != expected
            or any(type(metadata[key]) is not type(value) for key, value in expected.items())):
        raise ValueError("QSGD codec, round, or level metadata mismatch")
    if not isinstance(metrics, MetricRecord):
        raise ValueError("Expected client metrics")
    count = metrics.get("num-examples")
    if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
        raise ValueError("Client sample count must be a positive integer")
    loss = metrics.get("train_loss")
    if not isinstance(loss, (float, int)) or not math.isfinite(loss):
        raise ValueError("Client training loss must be finite")
    if set(packets) != set(reference):
        raise ValueError("QSGD tensor names differ from reference")
    decoded = {}
    for name, base in reference.items():
        q = get_codec(method).unpack(packets[name], base.numel(), llz_p, llz_window)
        if q.levels != levels or q.codes.shape != tuple(base.shape) or q.dtype != str(base.numpy().dtype):
            raise ValueError(f"QSGD packet levels/shape/dtype mismatch: {name}")
        decoded[name] = torch.from_numpy(qsgd.dequantize(q))
    return decoded


def block_candidates(trained, reference, previous, *, seed, step, client,
                     block, levels, window, tolerances):
    """Use one QSGD draw for every trial. -1 denotes dense QSGD without LLZ."""
    from compression import block_qsgd as codec

    if set(reference) != set(trained) or (previous is not None and set(previous) != set(reference)):
        raise ValueError("Missing or unexpected tensor")
    rng = np.random.default_rng(np.random.SeedSequence([seed, step, client, 0x51534744]))
    trials = {p: dict(packets={}, residual={}, added=0., energy=0., max_error=0)
              for p in tolerances}
    energy = qerror = norm_bytes = 0

    def sq(a):
        return float(np.sum(np.square(a, dtype=np.float64)))

    for name in sorted(reference):
        x = trained[name].detach().cpu() - reference[name]
        if previous is not None:
            r = previous[name]
            if r.shape != x.shape or r.dtype != x.dtype:
                raise ValueError("Residual shape or dtype mismatch")
            x = x + r
        a = x.numpy().ravel()
        codes, norms = codec.quantize(a, block, levels, rng)
        z = codec.reconstruct(codes, norms, block, levels, a.dtype)
        norm_bytes += norms.nbytes
        energy += sq(a)
        qerror += sq(z.astype(float) - a)
        for p, trial in trials.items():
            packet = codec.pack(codes, norms, block, levels, p, window)
            recovered, scales = codec.unpack(packet, a.size, block, levels, p, window)
            change = int(np.max(np.abs(recovered.astype(np.int32) - codes), initial=0))
            if change > max(0, p):
                raise ValueError("Symbol tolerance violation")
            y = codec.reconstruct(recovered, scales, block, levels, a.dtype)
            trial['max_error'] = max(trial['max_error'], change)
            trial['packets'][name] = packet
            trial['added'] += sq(y.astype(float) - z)
            # Includes quantisation error, even for dense QSGD and exact LLZ.
            trial['residual'][name] = torch.from_numpy((a - y).reshape(x.shape))
            trial['energy'] += sq(a.astype(float) - y)
    for trial in trials.values():
        trial.update(input_energy=energy, q_error=qerror, norm_bytes=norm_bytes,
                     D_Q=qerror / energy if energy else 0.,
                     D_add=trial['added'] / energy if energy else 0.,
                     D_total=trial['energy'] / energy if energy else 0.)
    return trials


def decode_block_update(packets, reference, *, block, levels, p, window):
    from compression import block_qsgd as codec

    if set(packets) != set(reference):
        raise ValueError("Model keys differ")
    state = {}
    for key, base in reference.items():
        codes, norms = codec.unpack(packets[key], base.numel(), block, levels, p, window)
        values = codec.reconstruct(codes, norms, block, levels, base.numpy().dtype)
        state[key] = torch.from_numpy(values.reshape(base.shape))
    return state
