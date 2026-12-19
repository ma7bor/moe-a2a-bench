"""Summarize benchmark CSVs into a Markdown table and plots.

python -m moe_a2a_bench.analyze results/run.csv --out results/report
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

KEYS = ["backend", "kernels", "comm", "world_size", "hidden", "experts", "top_k", "dtype", "tokens", "skew"]


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df = df.assign(**{c: df.get(c, d) for c, d in (("kernels", "torch"), ("comm", "collective"))})
    df["layer_us_p50"] = df["dispatch_us_p50"] + df["combine_us_p50"]
    df["tail_ratio"] = df["dispatch_us_p99"] / df["dispatch_us_p50"]
    df["dispatch_gbps"] = df["bytes_total"] / (df["dispatch_us_p50"] * 1e3)
    cols = [
        "imbalance",
        "dispatch_us_p50",
        "dispatch_us_p99",
        "combine_us_p50",
        "layer_us_p50",
        "tail_ratio",
        "dispatch_gbps",
    ]
    return df.groupby(KEYS, as_index=False)[cols].median().sort_values(KEYS)


def _label(summary: pd.DataFrame, kernels: str, comm: str, rest: str) -> str:
    multi = summary[["kernels", "comm"]].drop_duplicates().shape[0] > 1
    return f"{kernels}/{comm} {rest}" if multi else rest


def plot(summary: pd.DataFrame, out: Path) -> list[Path]:
    paths = []
    fig, ax = plt.subplots(figsize=(6, 4))
    lines = summary
    if (
        lines[["kernels", "comm"]].drop_duplicates().shape[0] > 1
    ):  # compare implementations at uniform routing
        lines = lines[lines["skew"] == lines["skew"].min()]
    for (kern, comm, skew), g in lines.groupby(["kernels", "comm", "skew"]):
        ax.plot(
            g["tokens"], g["layer_us_p50"], marker="o", label=_label(summary, kern, comm, f"skew={skew:g}")
        )
    ax.set(
        xscale="log",
        yscale="log",
        xlabel="tokens per rank",
        ylabel="dispatch + combine p50 (µs)",
        title="MoE all-to-all latency vs batch size",
    )
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    paths.append(out / "latency_vs_tokens.png")
    fig.tight_layout()
    fig.savefig(paths[-1], dpi=150)

    fig, ax = plt.subplots(figsize=(6, 4))
    for (kern, comm, tokens), g in summary.groupby(["kernels", "comm", "tokens"]):
        ax.plot(
            g["imbalance"],
            g["layer_us_p50"],
            marker="o",
            label=_label(summary, kern, comm, f"{tokens} tok/rank"),
        )
    ax.set(
        xlabel="load imbalance (max/mean tokens per rank)",
        ylabel="dispatch + combine p50 (µs)",
        title="Effect of routing skew on latency",
    )
    ax.grid(True, alpha=0.3)
    ax.legend()
    paths.append(out / "latency_vs_imbalance.png")
    fig.tight_layout()
    fig.savefig(paths[-1], dpi=150)
    plt.close("all")
    return paths


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("csv", type=Path, nargs="+")
    p.add_argument("--out", type=Path, default=Path("results/report"))
    args = p.parse_args(argv)

    df = pd.concat([pd.read_csv(c) for c in args.csv], ignore_index=True)
    summary = summarize(df)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary.md").write_text(summary.to_markdown(index=False, floatfmt=".2f") + "\n")
    summary.to_csv(args.out / "summary.csv", index=False)
    for path in plot(summary, args.out):
        print(f"wrote {path}")
    print(f"wrote {args.out / 'summary.md'}")


if __name__ == "__main__":
    main()
