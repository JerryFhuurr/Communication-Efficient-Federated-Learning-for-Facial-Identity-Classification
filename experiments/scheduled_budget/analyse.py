"""Verify and plot the scheduled branch against the three blockwise controls."""

import argparse
import csv
from itertools import accumulate
from pathlib import Path
from statistics import mean

from .schedule import (
    BRANCH,
    CONTROL,
    INITIAL_BUDGET,
    check_choice,
    overrides,
    read,
    require,
)


def analyse(base, branch, output, final_only):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    proto = read(branch / "protocol.json")
    old = read(base / "protocol.json")
    require(
        proto["manifest"] == old["manifest"] and proto["start_after"] == 40,
        "wrong split or branch",
    )
    tau0 = proto["base_config"]["llz-budget"]
    require(
        proto["per_round_overrides"] == overrides()
        and old["frozen_budget"] == tau0 == INITIAL_BUDGET,
        "unexpected budget schedule",
    )
    names = ["QSGD", "Fixed p=1", "Constant budget", "Scheduled budget"]
    q, f, a, s = names
    hist = dict(
        zip(
            names,
            [read(base / (k + ".json")) for k in ("qsgd", "p1", "adaptive")]
            + [read(branch / "adaptive.json")],
        )
    )
    n = len(hist[s])
    require(
        40 < n <= 60 and all(len(hist[k]) == 60 for k in names[:3]),
        "incomplete sources",
    )
    final = (
        n == 60
        and (branch / "result.json").exists()
        and read(branch / "result.json")["status"] == "completed"
    )
    if final_only and not final:
        raise ValueError(
            f"Final output withheld. Verified branch history ends at round {n}, completion record required."
        )
    require(
        hist[a][:40] == hist[s][:40]
        and hist[s][39]["model_sha256"] == proto["parent40"],
        "shared prefix mismatch",
    )

    def budget(i):
        return proto["per_round_overrides"][str(i)]["llz-budget"]

    rows = []
    for k in names:
        hist[k] = hist[k][:n]
        parent = old["initial"]
        for i, r in enumerate(hist[k], 1):
            context = f"{k} round {i}"
            require(r["round"] == i and r["parent"] == parent, context + " chain")
            parent = r["model_sha256"]
            cs = r["train_clients"]
            require(
                [c["client"] for c in cs] == list(range(4))
                and len(r["validation_clients"]) == 4,
                context,
            )
            require(
                sum(c["up"] for c in cs) == r["upload_bytes"]
                and sum(c["down"] + c["up"] for c in cs + r["validation_clients"])
                == r["total_bytes"],
                context + " traffic",
            )
            tau = budget(i) if k == s else tau0
            if k == s and i > 40:
                require(
                    r["budget"] == tau
                    and r["learning_rate"]
                    == proto["per_round_overrides"][str(i)]["learning-rate"],
                    context,
                )
            if k in (a, s):
                for c in cs:
                    check_choice(c, tau)
            rows.append(
                dict(
                    method=k,
                    round=i,
                    tau=tau if k in (a, s) else "",
                    **{
                        x: r[x]
                        for x in (
                            "validation_accuracy",
                            "train_loss",
                            "validation_loss",
                            "D_total",
                            "D_add",
                            "residual_energy",
                            "upload_bytes",
                            "total_bytes",
                            "compression_s_per_reply",
                        )
                    },
                    **{
                        f"p{p}": sum(c["selected"] == p for c in cs) if k != q else ""
                        for p in range(3)
                    },
                )
            )

    def total(k, lo, hi, x):
        return sum(r[x] for r in hist[k][lo - 1 : hi])

    if final:
        published = read(branch / "result.json")["results"]
        for lo, section in [(1, "adaptive"), (41, "new_rounds")]:
            for field in ("total_bytes", "upload_bytes"):
                require(
                    total(s, lo, n, field) == published[section][field],
                    section + " " + field,
                )

    out = output / ("final" if final else f"preview-r{n}")
    out.mkdir(parents=True, exist_ok=True)

    def export(name, data):
        with (out / (name + ".csv")).open(
            "w", newline="", encoding="utf-8-sig"
        ) as file:
            writer = csv.DictWriter(file, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)

    export("rounds", rows)
    summary = []
    for lo, hi in sorted(
        {(1, n), (41, n), (41, min(n, 50)), (51, n), (51, 51), (60, 60)}
    ):
        if not lo <= hi <= n:
            continue
        for k in names:
            part = hist[k][lo - 1 : hi]
            clients = [c for r in part for c in r["train_clients"]]
            acc = part[-1]["validation_accuracy"]
            floor = hist[q][hi - 1]["validation_accuracy"] - 1
            line = dict(
                first=lo,
                last=hi,
                method=k,
                end_accuracy_pct=acc,
                mean_accuracy_pct=mean(r["validation_accuracy"] for r in part),
                end_gap_vs_constant_pp=acc - hist[a][hi - 1]["validation_accuracy"],
                end_floor_pct=floor,
                within_margin_at_60=acc >= floor - 1e-9 if hi == 60 and final else "",
                end_train_loss=part[-1]["train_loss"],
                mean_s_per_reply=mean(c["compression_s"] for c in clients),
                **{
                    f"p{p}": sum(c["selected"] == p for c in clients) if k != q else ""
                    for p in range(3)
                },
            )
            for x in ("upload_bytes", "total_bytes"):
                line[x] = total(k, lo, hi, x)
                for ref, label in [(q, "qsgd"), (f, "fixed_p1"), (a, "constant")]:
                    line[x + "_saving_pct_vs_" + label] = 100 * (
                        1 - line[x] / total(ref, lo, hi, x)
                    )
            summary.append(line)
    export("summary", summary)
    decisions = []
    for i in range(41, n + 1):
        for c, orig in zip(
            hist[s][i - 1]["train_clients"], hist[a][i - 1]["train_clients"]
        ):
            decisions.append(
                {
                    "round": i,
                    "client": c["client"],
                    "tau": budget(i),
                    "actual_p": c["selected"],
                    "actual_D1": c["trial_ratios"]["1"],
                    "actual_D2": c["trial_ratios"]["2"],
                    "original_D1": orig["trial_ratios"]["1"],
                    "original_p": orig["selected"],
                    "replay_p1_excluded": orig["trial_ratios"]["1"] > budget(i),
                    "extra_vs_own_p1_B": c["up"] - c["trial_bytes"]["1"],
                    "actual_gap_vs_constant_B": c["up"] - orig["up"],
                }
            )
    export("decisions", decisions)

    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "axes.titlelocation": "left",
            "axes.titleweight": "bold",
        }
    )
    colours = ["#475569", "#d97706", "#2563a6", "#087969"]
    styles = [":", "--", "-.", "-"]

    def canvas(title):
        fig, axes = plt.subplots(2, 2, figsize=(9, 5.9))
        fig.subplots_adjust(
            left=0.095, right=0.97, bottom=0.1, top=0.825, hspace=0.53, wspace=0.31
        )
        fig.suptitle(
            title + ("" if final else f"   |   Interim through round {n}"),
            fontsize=12,
            weight="bold",
            y=0.985,
        )
        for ax in axes.flat:
            ax.grid(axis="y", color="#dde4ea", lw=0.6)
            ax.set_axisbelow(True)
            ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=6))
            ax.set_xlabel("Communication round")
            if n >= 51:
                ax.axvline(50.5, lw=0.9, color="#98a3b3", ls="--")
        return fig, axes.ravel()

    def save(fig, file):
        for ext in ("pdf", "png"):
            fig.savefig(out / (file + "." + ext), dpi=200)
        plt.close(fig)

    fig, axes = canvas("CIFAR-10   /   Blockwise training with feedback, seed 42")
    for ax, (field, title, unit) in zip(
        axes,
        [
            ("validation_accuracy", "(a) Validation accuracy", "Accuracy (%)"),
            ("train_loss", "(b) Training loss", "Cross-entropy"),
            ("upload_bytes", "(c) Training uploads per round", "MB"),
            ("total_bytes", "(d) Total traffic since round 40", "Cumulative GB"),
        ],
    ):
        ax.set_title(title, fontsize=10)
        ax.set_ylabel(unit)
        for k, color, style in zip(names, colours, styles):
            values = [r[field] for r in hist[k][40:]]
            if field == "upload_bytes":
                values = [v / 1e6 for v in values]
            if field == "total_bytes":
                values = list(accumulate(v / 1e9 for v in values))
            ax.plot(
                range(41, n + 1),
                values,
                ls=style,
                color=color,
                label=k,
                lw=1.6,
                marker="o",
                ms=3,
            )
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="upper center",
        bbox_to_anchor=(0.5, 0.94),
        ncol=4,
        frameon=False,
    )
    save(fig, "comparison")

    fig, (ax, b, c, d) = canvas("Adaptive LLZ   /   Effect of tightening the budget")
    x = list(range(41, n + 1))
    ax.set_title("(a) Scheduled branch, four trials per round", fontsize=10)
    ax.scatter(
        [v["round"] + 0.07 * (v["client"] - 1.5) for v in decisions],
        [v["actual_D1"] for v in decisions],
        s=16,
        color=colours[2],
        label="Trial p=1",
    )
    ax.stairs(
        [budget(i) for i in x],
        [i - 0.5 for i in x] + [n + 0.5],
        baseline=None,
        color="#ae412c",
        label="Budget",
    )
    ax.set_ylabel("Added distortion ratio")
    ax.ticklabel_format(useOffset=False)
    fig.legend(
        *ax.get_legend_handles_labels(),
        loc="upper left",
        bbox_to_anchor=(0.06, 0.94),
        ncol=2,
        frameon=False,
    )
    b.set_title("(b) Scheduled branch, selected replies", fontsize=10)
    bottom = [0] * len(x)
    for p, color in enumerate(["#475569", "#087969", "#d97706"]):
        counts = [
            sum(v["round"] == i and v["actual_p"] == p for v in decisions) for i in x
        ]
        b.bar(x, counts, bottom=bottom, color=color, label=f"p={p}")
        bottom = [u + v for u, v in zip(bottom, counts)]
    b.set_yticks(range(5))
    b.set_ylabel("Clients")
    fig.legend(
        *b.get_legend_handles_labels(),
        loc="upper right",
        bbox_to_anchor=(0.97, 0.94),
        ncol=3,
        frameon=False,
    )
    for plot, title, field, unit in [
        (
            c,
            "(c) Accuracy vs constant budget",
            "validation_accuracy",
            "Difference (pp)",
        ),
        (
            d,
            "(d) Uploads vs constant budget",
            "upload_bytes",
            "Cumulative difference (MB)",
        ),
    ]:
        plot.set_title(title, fontsize=10)
        plot.set_ylabel(unit)
        y = [hist[s][i - 1][field] - hist[a][i - 1][field] for i in x]
        if plot == d:
            y = list(accumulate(v / 1e6 for v in y))
        plot.axhline(0, color="#475569", lw=0.9)
        plot.plot(x, y, color=colours[3], marker="o", ms=4)
    save(fig, "choices")
    print(out, len(decisions), "new replies checked")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control", type=Path, default=CONTROL)
    parser.add_argument("--branch", type=Path, default=BRANCH)
    parser.add_argument("--output", type=Path, default=Path("outputs/budget-analysis"))
    parser.add_argument(
        "--final", action="store_true", help="Require 60 rounds and a completion record"
    )
    args = parser.parse_args()
    analyse(args.control, args.branch, args.output, args.final)


if __name__ == "__main__":
    main()
