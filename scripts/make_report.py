#!/usr/bin/env python3
"""Turn benchmark results into charts and README tables.

    python scripts/make_report.py              # float results
    python scripts/make_report.py --dtype half

Reads results/reduce_<dtype>.csv and results/device.json (both written by
reduce_bench), plus results/ncu_<dtype>.csv if scripts/profile.py was run.
Writes docs/bandwidth_by_version.png and docs/bandwidth_vs_size.png, rewrites the
README section between the RESULTS markers, and prints the numbers for the resume
bullets. Needs matplotlib (pip install matplotlib).
"""
import argparse
import csv
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Chart styling: light surface, hairline grid, one hue for this repo's kernels and
# one for the CUB reference.
SURFACE, INK, INK_2, MUTED = "#fcfcfb", "#0b0b0b", "#52514e", "#898781"
GRID, BASELINE = "#e1e0d9", "#c3c2b7"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"

NAMES = {
    "v0": "interleaved, divergent",
    "v1": "interleaved, strided index",
    "v2": "sequential addressing",
    "v3": "first add during load",
    "v4": "warp shuffle tail",
    "v5": "grid-stride loop",
    "v6": "vectorized 16B loads",
    "v7": "vectorized, 4 loads in flight",
    "cub": "cub::DeviceReduce::Sum",
    "copy": "copy kernel (read + write)",
}


def human(n):
    n = int(n)
    if n >= 1 << 20 and n % (1 << 20) == 0:
        return f"{n >> 20}M"
    if n >= 1 << 10 and n % (1 << 10) == 0:
        return f"{n >> 10}K"
    return str(n)


def load_results(dtype):
    path = ROOT / "results" / f"reduce_{dtype}.csv"
    if not path.exists():
        sys.exit(f"{path} not found. Run the benchmark first: reduce_bench --dtype {dtype}")
    rows = list(csv.DictReader(open(path, newline="")))
    for r in rows:
        r["n"] = int(r["n"])
        for k in ("mean_ms", "gbps", "pct_of_peak", "pct_of_cub"):
            r[k] = float(r[k]) if r[k] else None
    return rows


def load_ncu(dtype):
    path = ROOT / "results" / f"ncu_{dtype}.csv"
    if not path.exists():
        return {}
    out = {}
    for r in csv.DictReader(open(path, newline="")):
        out[r["kernel"]] = {k: (float(v) if re.fullmatch(r"-?[\d.eE+-]+", v or "") else v) for k, v in r.items()}
    return out


def ncu_note(m):
    if not m:
        return "-"
    parts = []
    if isinstance(m.get("dram_pct"), float):
        parts.append(f"DRAM {m['dram_pct']:.0f}%")
    tpw = m.get("active_threads_per_warp")
    if isinstance(tpw, float) and tpw < 31:
        parts.append(f"{tpw:.1f} active threads/warp")
    bc = sum(v for v in (m.get("smem_bank_conflicts_ld"), m.get("smem_bank_conflicts_st")) if isinstance(v, float))
    if bc >= 1000:
        parts.append(f"{bc / 1e6:.1f}M bank conflicts" if bc >= 1e5 else f"{bc:,.0f} bank conflicts")
    if m.get("top_stall"):
        cyc = m.get("top_stall_cycles")
        parts.append(f"stall: {m['top_stall']}" + (f" ({cyc:.1f})" if isinstance(cyc, float) else ""))
    return ", ".join(parts) or "-"


def style_axes(ax):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(BASELINE)
    ax.tick_params(colors=INK_2, labelsize=9, length=0)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def bar_chart(rows, n, dev, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    at_n = {r["kernel"]: r for r in rows if r["n"] == n}
    kernels = [k for k in [f"v{i}" for i in range(8)] + ["cub"] if k in at_n]
    vals = [at_n[k]["gbps"] for k in kernels]
    colors = [ORANGE if k == "cub" else BLUE for k in kernels]
    ours = [k for k in kernels if k != "cub"]
    best = max(ours, key=lambda k: at_n[k]["gbps"]) if ours else None

    fig, ax = plt.subplots(figsize=(9, 4.6), dpi=150)
    fig.patch.set_facecolor(SURFACE)
    style_axes(ax)
    ax.bar(range(len(kernels)), vals, width=0.62, color=colors, zorder=2)
    ax.set_xticks(range(len(kernels)))
    ax.set_xticklabels(["CUB" if k == "cub" else k for k in kernels])
    ax.set_ylabel("GB/s  (bytes read / kernel time)", color=INK_2, fontsize=9)

    refs = []
    if dev.get("peak_bw_gbs"):
        refs.append((dev["peak_bw_gbs"], f"theoretical peak {dev['peak_bw_gbs']:.0f} GB/s", INK_2))
    if "copy" in at_n:
        refs.append((at_n["copy"]["gbps"], f"copy kernel {at_n['copy']['gbps']:.0f} GB/s", MUTED))
    for y, label, c in refs:
        ax.axhline(y, color=c, linewidth=1, linestyle=(0, (4, 3)), zorder=1)
        ax.text(-0.45, y, label, ha="left", va="bottom", fontsize=8.5, color=c)
    # Values go inside the bars so they never collide with the reference lines.
    for k in [best, "cub"]:
        if k in at_n:
            i = kernels.index(k)
            pct = at_n[k]["pct_of_peak"]
            ax.text(i, at_n[k]["gbps"] * 0.97, f"{at_n[k]['gbps']:.0f}\nGB/s\n{pct:.0f}%", ha="center", va="top",
                    fontsize=8, color="#ffffff", linespacing=1.15)
    top = max(vals + [y for y, _, _ in refs])
    ax.set_ylim(0, top * 1.1)
    title = f"Sum reduction, {human(n)} {rows[0]['dtype']}s, {dev.get('name', 'GPU')}"
    ax.set_title(title, loc="left", fontsize=11, color=INK, pad=26)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=BLUE, label="this repo"), Patch(color=ORANGE, label="CUB")], loc="lower left",
              bbox_to_anchor=(0, 1.0), ncol=2, frameon=False, fontsize=8.5, labelcolor=INK_2, borderaxespad=0.2)
    fig.tight_layout()
    fig.savefig(out, facecolor=SURFACE)
    plt.close(fig)


def size_chart(rows, best, dev, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sizes = sorted({r["n"] for r in rows})
    series = [(best, f"{best} (best version)", BLUE), ("cub", "CUB", ORANGE), ("copy", "copy kernel", AQUA)]
    fig, ax = plt.subplots(figsize=(9, 4.2), dpi=150)
    fig.patch.set_facecolor(SURFACE)
    style_axes(ax)
    for k, label, c in series:
        pts = [(r["n"], r["gbps"]) for r in rows if r["kernel"] == k]
        if not pts:
            continue
        pts.sort()
        xs, ys = zip(*pts)
        ax.plot(xs, ys, color=c, linewidth=2, marker="o", markersize=5, label=label, zorder=3)
    if dev.get("peak_bw_gbs"):
        ax.axhline(dev["peak_bw_gbs"], color=INK_2, linewidth=1, linestyle=(0, (4, 3)))
        ax.text(sizes[0], dev["peak_bw_gbs"], f"theoretical peak {dev['peak_bw_gbs']:.0f} GB/s", va="bottom",
                fontsize=8.5, color=INK_2)
    ax.set_xscale("log", base=2)
    ax.set_xticks(sizes)
    ax.set_xticklabels([human(s) for s in sizes])
    ax.set_xlabel("elements", color=INK_2, fontsize=9)
    ax.set_ylabel("GB/s", color=INK_2, fontsize=9)
    ax.set_ylim(0, (dev.get("peak_bw_gbs") or max(r["gbps"] for r in rows)) * 1.15)
    ax.set_title(f"Bandwidth vs input size ({rows[0]['dtype']}), L2 flushed before each run", loc="left", fontsize=11,
                 color=INK, pad=12)
    ax.legend(loc="lower right", frameon=False, fontsize=8.5, labelcolor=INK_2)
    fig.tight_layout()
    fig.savefig(out, facecolor=SURFACE)
    plt.close(fig)


def replace_section(text, marker, body):
    start, end = f"<!-- {marker}:START -->", f"<!-- {marker}:END -->"
    pattern = re.compile(re.escape(start) + r".*?" + re.escape(end), re.S)
    if not pattern.search(text):
        sys.exit(f"README is missing the {marker} markers")
    return pattern.sub(lambda _: f"{start}\n{body}\n{end}", text)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dtype", default="float", choices=["float", "int", "half"])
    ap.add_argument("--no-readme", action="store_true", help="only make the charts")
    args = ap.parse_args()

    rows = load_results(args.dtype)
    dev = json.load(open(ROOT / "results" / "device.json")) if (ROOT / "results" / "device.json").exists() else {}
    ncu = load_ncu(args.dtype)
    n = max(r["n"] for r in rows)
    at_n = {r["kernel"]: r for r in rows if r["n"] == n}
    ours = [k for k in at_n if k.startswith("v")]
    best = max(ours, key=lambda k: at_n[k]["gbps"])

    docs = ROOT / "docs"
    docs.mkdir(exist_ok=True)
    bar_chart(rows, n, dev, docs / "bandwidth_by_version.png")
    size_chart(rows, best, dev, docs / "bandwidth_vs_size.png")
    print("Wrote docs/bandwidth_by_version.png and docs/bandwidth_vs_size.png")

    rt = dev.get("cuda_runtime", 0)
    lines = [
        f"**{dev.get('name', 'GPU')}** (sm_{dev.get('compute_capability', '?').replace('.', '')}, "
        f"{dev.get('sm_count', '?')} SMs), CUDA {rt // 1000}.{(rt % 1000) // 10}. "
        f"Theoretical DRAM bandwidth {dev.get('peak_bw_gbs', 0):.0f} GB/s. "
        f"{human(n)} {args.dtype}s ({int(at_n[best]['bytes']) / 2**20:.0f} MB), mean of all timed runs, "
        f"L2 flushed before each run.",
        "",
        "![Bandwidth by version](docs/bandwidth_by_version.png)",
        "",
        "| Version | Change | Time (ms) | GB/s | % of peak | % of CUB | Nsight Compute |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    for k in [f"v{i}" for i in range(8)] + ["cub", "copy"]:
        r = at_n.get(k)
        if not r:
            continue
        cub_pct = f"{r['pct_of_cub']:.1f}%" if k != "copy" and r["pct_of_cub"] else "-"
        label = "CUB" if k == "cub" else ("copy" if k == "copy" else k)
        lines.append(f"| {label} | {NAMES[k]} | {r['mean_ms']:.3f} | {r['gbps']:.0f} | {r['pct_of_peak']:.1f}% "
                     f"| {cub_pct} | {ncu_note(ncu.get(k)) if k != 'copy' else '-'} |")
    if ncu:
        lines += ["", "Nsight Compute numbers are from one run of each kernel's main pass "
                      "(`scripts/profile.py`). Stall values are cycles per issued instruction."]

    sizes = sorted({r["n"] for r in rows})
    lines += ["", "GB/s at every size:", "",
              "| Version | " + " | ".join(human(s) for s in sizes) + " |",
              "|---|" + "---:|" * len(sizes)]
    for k in [f"v{i}" for i in range(8)] + ["cub", "copy"]:
        vals = {r["n"]: r["gbps"] for r in rows if r["kernel"] == k}
        if vals:
            label = "CUB" if k == "cub" else k
            lines.append(f"| {label} | " + " | ".join(f"{vals[s]:.0f}" if s in vals else "-" for s in sizes) + " |")
    lines += ["", "![Bandwidth vs size](docs/bandwidth_vs_size.png)"]

    other = []
    for dt in ("float", "int", "half"):
        if dt == args.dtype or not (ROOT / "results" / f"reduce_{dt}.csv").exists():
            continue
        rr = load_results(dt)
        nn = max(r["n"] for r in rr)
        a = {r["kernel"]: r for r in rr if r["n"] == nn}
        b = max((k for k in a if k.startswith("v")), key=lambda k: a[k]["gbps"])
        cub = a.get("cub")
        other.append(f"| {dt} | {human(nn)} | {b} | {a[b]['gbps']:.0f} | {a[b]['pct_of_peak']:.1f}% | "
                     f"{cub['gbps']:.0f} |" if cub else f"| {dt} | {human(nn)} | {b} | {a[b]['gbps']:.0f} | "
                     f"{a[b]['pct_of_peak']:.1f}% | - |")
    if other:
        lines += ["", "Other element types:", "",
                  "| Type | n | Best version | GB/s | % of peak | CUB GB/s |", "|---|---:|---|---:|---:|---:|"] + other

    if not args.no_readme:
        readme = ROOT / "README.md"
        readme.write_text(replace_section(readme.read_text(encoding="utf-8"), "RESULTS", "\n".join(lines)),
                          encoding="utf-8")
        print("Updated README.md")

    versions_ok = sum(1 for k in ours if at_n[k].get("passed") in ("1", 1))
    print("\nNumbers for the resume bullets:")
    print(f"  kernel versions: {len(ours)} ({versions_ok} checked correct at {human(n)})")
    print(f"  best version {best}: {at_n[best]['gbps']:.0f} GB/s = {at_n[best]['pct_of_peak']:.1f}% of peak "
          f"memory bandwidth, {at_n[best]['pct_of_cub']:.1f}% of CUB at {human(n)} {args.dtype}s")
    if "copy" in at_n:
        print(f"  copy kernel reaches {at_n['copy']['gbps']:.0f} GB/s ({at_n['copy']['pct_of_peak']:.1f}% of peak)")


if __name__ == "__main__":
    main()
