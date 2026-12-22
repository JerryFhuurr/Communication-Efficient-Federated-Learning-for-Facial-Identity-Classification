"""Verify or resume the scheduled branch from the constant-budget checkpoint."""

import argparse
import fcntl
import hashlib
import shutil
from pathlib import Path

import torch

from flower_face import block_pilot as b

from .schedule import (
    BRANCH,
    CONTROL,
    INITIAL_BUDGET,
    check_choice,
    overrides,
    read,
    require,
    settings,
)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify(dest, step, state, row, parent):
    assert row["round"] == step and row["parent"] == parent
    assert b.model_hash(state) == row["model_sha256"]
    lr, tau = settings(step)
    assert row.get("learning_rate", lr) == lr and row.get("budget", tau) == tau
    assert len(row["train_clients"]) == 4
    for i, client in enumerate(row["train_clients"]):
        assert client["client"] == i and client["step"] == step
        check_choice(client, tau)
        residual = torch.load(
            dest / "residuals" / f"{step:02}-{i}.pt", weights_only=True
        )
        assert residual.keys() == state.keys()
        assert all(
            v.shape == state[k].shape
            and v.dtype == state[k].dtype
            and torch.isfinite(v).all()
            for k, v in residual.items()
        )
        energy = sum(float(v.double().square().sum()) for v in residual.values())
        assert abs(energy - client["energy"]) <= max(energy, 1.0) * 1e-6


def summary(rows):
    last = rows[-1]
    return {
        "completed": last["round"],
        "accuracy": last["validation_accuracy"],
        "train_loss": last["train_loss"],
        "D_total": last["D_total"],
        "residual_energy": last["residual_energy"],
        "mean_compression_s": sum(r["compression_s_per_reply"] for r in rows)
        / len(rows),
        "upload_bytes": sum(r["upload_bytes"] for r in rows),
        "total_bytes": sum(r["total_bytes"] for r in rows),
        "seconds": sum(r["seconds"] for r in rows),
        "counts": [
            sum(c["selected"] == p for r in rows for c in r["train_clients"])
            for p in range(3)
        ],
    }


def report(rows):
    data = {"adaptive": summary(rows)}
    if len(rows) > 40:
        data["new_rounds"] = summary(rows[40:])
    b.publish("adaptive.json", rows)
    b.publish("summary.json", data)
    return data


def run(source, check):
    origin = source / "adaptive"
    dest = b.WORK / "adaptive"
    b.seed_everything(42)
    old = read(source / "protocol.json")
    cfg = read(origin / "config.json")
    assert cfg == old["configs"]["adaptive"]
    assert cfg["llz-budget"] == old["frozen_budget"] == INITIAL_BUDGET
    assert cfg["compression"] == "qsgd-llz-adaptive"
    assert cfg["block-size"] == 1024 and cfg["error-feedback"] and cfg["seed"] == 42
    assert cfg["qsgd-levels"] == 127 and cfg["llz-window"] == 128
    assert cfg["num-server-rounds"] == 60 and cfg["num-clients"] == 4
    assert digest(Path(cfg["manifest"])) == old["manifest"]
    b.cifar10_task.read_manifest(cfg["manifest"])
    hist = read(source / "adaptive.json")[:40]
    assert len(hist) == 40
    parent40 = hist[-1]["model_sha256"]
    for i, r in enumerate(hist):
        assert r["round"] == i + 1 and r["parent"] == (
            hist[i - 1]["model_sha256"] if i else old["initial"]
        )
        assert r.get("learning_rate", 0.03) == 0.03
    inputs = ["round-40.pt"] + [f"residuals/40-{i}.pt" for i in range(4)]
    hashes = {rel: digest(origin / rel) for rel in inputs}
    cfg = dict(cfg, **{"output-dir": str(dest)})
    schedule = overrides()
    proto = {
        "source": str(origin),
        "start_after": 40,
        "source_hashes": hashes,
        "parent40": parent40,
        "base_config": cfg,
        "per_round_overrides": schedule,
        "manifest": old["manifest"],
        "design": "Exploratory schedule chosen using original adaptive replay. Rounds 1-40 shared.",
        "timing": old["timing"],
        "accounting": old["accounting"],
    }
    # A missing destination in check mode means preflight the source only.
    local = b.WORK / "protocol.json"
    if not local.exists() and dest.exists() and any(dest.glob("round-*.pt")):
        raise ValueError("Branch has checkpoints but no protocol")
    for directory in [b.WORK] if check else [b.WORK, b.MIRROR]:
        protocol = directory / "protocol.json"
        if protocol.exists():
            require(read(protocol) == proto, f"Different protocol in {directory}")
    if not check:
        (dest / "residuals").mkdir(parents=True, exist_ok=True)
        b.publish("protocol.json", proto)
    start = origin if check and not local.exists() else dest
    for rel in inputs:
        target = start / rel
        if not check and not target.exists():
            tmp = target.with_suffix(".copy")
            shutil.copyfile(origin / rel, tmp)
            tmp.replace(target)
        require(digest(target) == hashes[rel], f"Checkpoint copy mismatch: {rel}")
    ck = torch.load(start / "round-40.pt", weights_only=True)
    state = ck["state"]
    assert dict(ck["row"], learning_rate=0.03) == hist[-1]
    verify(start, 40, state, hist[-1], hist[-2]["model_sha256"])
    b.log("Verified round 40 model, manifest and four residuals")
    for step in range(41, 61):
        path = dest / f"round-{step}.pt"
        if not path.exists():
            require(
                not any((dest / f"round-{i}.pt").exists() for i in range(step + 1, 61)),
                f"Missing intermediate checkpoint at round {step}",
            )
            break
        ck = torch.load(path, weights_only=True)
        state, row = ck["state"], ck["row"]
        verify(dest, step, state, row, hist[-1]["model_sha256"])
        row["learning_rate"], row["budget"] = settings(step)
        hist.append(row)
    b.log("Verified through round", len(hist))
    if check:
        return
    data = report(hist)
    with b.ProcessPoolExecutor(
        max_workers=2, mp_context=b.mp.get_context("spawn")
    ) as pool:
        for step in range(len(hist) + 1, 61):
            lr, tau = settings(step)
            run = dict(cfg, **schedule[str(step)])
            parent = hist[-1]["model_sha256"]
            b.log("time-dependent budget", step, "lr", lr, "tau", tau)
            state, row = b.round_state(pool, run, dest, step, state, parent)
            verify(dest, step, state, row, parent)
            row.update(learning_rate=lr, budget=tau)
            hist.append(row)
            data = report(hist)
            b.log(
                "verified",
                step,
                "selected",
                [c["selected"] for c in row["train_clients"]],
            )
    assert len(hist) == 60 and sum(data["new_rounds"]["counts"]) == 80
    assert all(digest(origin / rel) == h for rel, h in hashes.items())
    b.publish("progress.json", {"status": "completed", "round": 60})
    b.publish("result.json", {"status": "completed", "results": data})
    b.log("finished time-dependent run", data)


def validate_paths(source, work, mirror):
    for path in (work, mirror):
        require(
            not (source == path or source in path.parents or path in source.parents),
            "Keep source and branch directories separate",
        )
    require(
        work != mirror and work not in mirror.parents and mirror not in work.parents,
        "Keep mirror and branch directories separate",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control", type=Path, default=CONTROL)
    parser.add_argument("--branch", type=Path, default=BRANCH)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--check",
        action="store_true",
        help="Verify existing checkpoints without writing or training",
    )
    mode.add_argument(
        "--run", action="store_true", help="Resume verified state through round 60"
    )
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Checkpoint verification requires Python assertions")
    source = args.control.resolve()
    b.WORK = args.branch.resolve()
    b.MIRROR = (b.MIRROR.parent / b.WORK.name).resolve()
    validate_paths(source, b.WORK, b.MIRROR)
    if args.check:
        run(source, True)
        return
    b.WORK.mkdir(exist_ok=True, parents=True)
    with (b.WORK / "batch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(source, False)


if __name__ == "__main__":
    main()
