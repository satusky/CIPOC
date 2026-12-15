"""Plot every variable's F1 across sweeps in one figure.

    python plot_f1.py                            # f1_progress.png, from the dashboard's folders
    python plot_f1.py --bundle web/data.js       # from an exported bundle instead
    python plot_f1.py --runs sweep-01 sweep-14   # only these runs
    python plot_f1.py --kind dumbbell -o f1.svg  # first run against latest, one row per variable

The default figure is a grid of small line charts, one per variable, F1 against
run number, on one shared y scale that starts just below the lowest score
(``--y-from-zero`` starts it at 0). The first panel pools all variables. The
latest value is labeled, and a key above the grid names each run number. Panels
are sorted by latest F1.

``--kind dumbbell`` gives one row per variable instead: F1 in the first run (light)
and the latest (dark) joined by a line, the runs in between as gray dots, and the
latest F1 and its change in columns on the right. It suits comparing two runs.
``--kind bars`` draws one bar per run in each row.

Scoring matches the dashboard (``web/core.js``). Values compare after trimming,
upper-casing, and dropping punctuation and leading zeros. Failed patients, untested
cells, variables a run did not plan and structured-data values are not scored.
F1 = 2*correct / (2*correct + 2*wrong + missed + spurious). It is undefined where
no scored patient has a truth value, and such a point is left out. Default codes
count as their values, the dashboard's default; ``--defaults blank`` scores them as
blank, which measures extraction alone.

Paths resolve as in ``dashboard.py``: flags, then ``dashboard.json``, then the
defaults. Needs matplotlib; the dashboard itself stays stdlib only. The figure holds
only aggregate scores, no patient IDs or values.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import dashboard

# Light theme from the dataviz reference palette: one blue hue, two shades.
SURFACE = "#ffffff"
INK = "#191919"
INK_SECONDARY = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
FIRST = "#84b9f3"  # blue 250
LATEST = "#1757ac"  # blue 600
LINK = "#cce3fd"  # blue 100
BETWEEN = "#b3b3b3"
TREND = "#257de0"  # blue 450
# Oldest to newest run, for --kind bars.
RUN_RAMP = ["#84b9f3", "#519ced", "#257de0", "#1b64be", "#0f4a96", "#0e3d7e"]

UNSCORED_STATUS = {"-", "s"}  # not planned, structured data
DEFAULT_STATUS = "d"


# ------------------------------------------------------------------- scoring


def norm(value) -> str | None:
    """A value as the dashboard compares it, or None for a blank."""
    if value is None:
        return None
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    text = re.sub(r"[^A-Z0-9]", "", str(value).strip().upper())
    return re.sub(r"^0+(?=.)", "", text) or None


def run_counts(bundle: dict, run: dict, blank_defaults: bool) -> list[list[int]]:
    """``[correct, wrong, missed, spurious]`` per variable for one run."""
    truth = [[norm(value) for value in row] for row in bundle["truth"]]
    untested = {tuple(cell) for cell in bundle.get("untested") or []}
    counts = [[0, 0, 0, 0] for _ in bundle["variables"]]
    for p, (pred, status) in enumerate(zip(run["pred"], run["status"])):
        if pred is None:  # failed, or no artifact for this patient
            continue
        for v, cell in enumerate(counts):
            if status[v] in UNSCORED_STATUS or (p, v) in untested:
                continue
            t = truth[p][v]
            g = None if blank_defaults and status[v] == DEFAULT_STATUS else norm(pred[v])
            if t is None:
                cell[3] += g is not None
            elif g is None:
                cell[2] += 1
            else:
                cell[0 if g == t else 1] += 1
    return counts


def f1(correct: int, wrong: int, missed: int, spurious: int) -> float | None:
    if correct + wrong + missed == 0:
        return None
    return 2 * correct / (2 * correct + 2 * wrong + missed + spurious)


def f1_rows(bundle: dict, runs: list[dict], blank_defaults: bool, sort: str) -> list[dict]:
    """The pooled row, then one row per variable that any run could score."""
    per_run = [run_counts(bundle, run, blank_defaults) for run in runs]
    pooled = [[sum(cell[k] for cell in counts) for k in range(4)] for counts in per_run]
    rows = [
        {"name": variable["name"], "item_id": variable["item_id"], "f1": [f1(*counts[v]) for counts in per_run]}
        for v, variable in enumerate(bundle["variables"])
    ]
    unscored = [row["name"] for row in rows if all(score is None for score in row["f1"])]
    if unscored:
        print(f"Leaving out {len(unscored)} variable(s) no run could score: {', '.join(unscored)}", file=sys.stderr)
    rows = [row for row in rows if any(score is not None for score in row["f1"])]
    if sort == "latest":
        rows.sort(key=lambda row: (row["f1"][-1] is None, -(row["f1"][-1] or 0)))
    return [{"name": "All variables (pooled)", "item_id": None, "f1": [f1(*counts) for counts in pooled]}, *rows]


# ------------------------------------------------------------------- loading


def load_bundle(args: argparse.Namespace) -> dict:
    """The dashboard bundle, from an exported ``data.js`` or built from the folders."""
    if args.bundle is not None:
        text = args.bundle.read_text(encoding="utf-8")
    else:
        text = dashboard.Bundler(*dashboard.resolve_paths(args)).script().decode()
    # data.js is "window.CIPOC_EVAL = {...};"
    return json.loads(text.partition("=")[2].strip().rstrip(";"))


def pick_runs(bundle: dict, wanted: list[str] | None) -> list[dict]:
    """The runs to plot, oldest first."""
    runs = bundle["runs"]
    if wanted:
        known = {run["run_id"] for run in runs}
        missing = [run_id for run_id in wanted if run_id not in known]
        if missing:
            sys.exit(f"Unknown run(s): {', '.join(missing)}. Runs: {', '.join(sorted(known))}")
        runs = [run for run in runs if run["run_id"] in wanted]
    if not runs:
        sys.exit("No runs to plot.")
    return runs


def run_label(run: dict) -> str:
    date = (run.get("started_at") or "")[:10]
    name = run.get("label") or run["run_id"]
    return f"{name} ({date})" if date else name


# ------------------------------------------------------------------ plotting


def _style(ax, n_rows: int) -> None:
    ax.set_facecolor(SURFACE)
    ax.set_xlim(0, 1)
    ax.set_ylim(n_rows - 0.4, -0.6)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
    ax.set_xticklabels(["0", "0.25", "0.50", "0.75", "1"])
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", colors=INK_SECONDARY, labelsize=8, length=0)
    ax.tick_params(axis="y", colors=INK, labelsize=8.5, length=0, pad=8)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.set_xlabel("F1", color=INK_SECONDARY, fontsize=8.5)
    # A hairline under the pooled row.
    ax.axhline(0.5, color=AXIS, linewidth=0.6)


def _row_labels(ax, rows: list[dict]) -> None:
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([row["name"] for row in rows])
    ax.get_yticklabels()[0].set_fontweight("bold")


def _text_columns(ax, rows: list[dict]) -> None:
    """Latest F1 and its change since the first run, at the right of each row."""
    from matplotlib.transforms import blended_transform_factory

    transform = blended_transform_factory(ax.transAxes, ax.transData)
    header = {"color": INK_SECONDARY, "fontsize": 7.5, "ha": "right", "va": "bottom", "transform": transform}
    ax.text(1.10, -0.75, "Latest", **header)
    ax.text(1.21, -0.75, "Change", **header)
    for y, row in enumerate(rows):
        first, last = row["f1"][0], row["f1"][-1]
        weight = "bold" if y == 0 else "normal"
        cell = {"fontsize": 8, "ha": "right", "va": "center", "transform": transform, "fontweight": weight}
        ax.text(1.10, y, "-" if last is None else f"{last:.2f}", color=INK, **cell)
        change = "-" if first is None or last is None or len(row["f1"]) < 2 else f"{last - first:+.2f}"
        ax.text(1.21, y, change, color=INK_SECONDARY, **cell)


def plot_dumbbell(ax, rows: list[dict]) -> list:
    from matplotlib.lines import Line2D

    marker = {"marker": "o", "markersize": 7.5, "markeredgecolor": SURFACE, "markeredgewidth": 1.2, "linestyle": ""}
    for y, row in enumerate(rows):
        scores = row["f1"]
        first, last = scores[0], scores[-1]
        between = [score for score in scores[1:-1] if score is not None]
        if first is not None and last is not None:
            ax.plot([first, last], [y, y], color=LINK, linewidth=3, solid_capstyle="round", zorder=1)
        if between:
            ax.plot(between, [y] * len(between), "o", color=BETWEEN, markersize=3.5, markeredgewidth=0,
                    zorder=2, clip_on=False)
        if first is not None and len(scores) > 1:
            ax.plot([first], [y], color=FIRST, zorder=3, clip_on=False, **marker)
        if last is not None:
            ax.plot([last], [y], color=LATEST, zorder=4, clip_on=False, **marker)
    return [
        Line2D([], [], color=FIRST, **marker),
        Line2D([], [], color=BETWEEN, marker="o", markersize=3.5, markeredgewidth=0, linestyle=""),
        Line2D([], [], color=LATEST, **marker),
    ]


def plot_bars(ax, rows: list[dict], n_runs: int) -> list:
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.patches import Patch

    ramp = LinearSegmentedColormap.from_list("runs", RUN_RAMP)
    colors = [ramp(i / max(n_runs - 1, 1)) for i in range(n_runs)]
    height = 0.84 / n_runs
    for r, color in enumerate(colors):
        offset = (r - (n_runs - 1) / 2) * height
        ys = [y + offset for y, row in enumerate(rows) if row["f1"][r] is not None]
        widths = [row["f1"][r] for row in rows if row["f1"][r] is not None]
        ax.barh(ys, widths, height=height, color=color, edgecolor=SURFACE, linewidth=0.5, zorder=2)
    return [Patch(color=color) for color in colors]


def _pyplot():
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        sys.exit("plot_f1.py needs matplotlib: pip install matplotlib")
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 8.5, "text.color": INK})
    return plt


def _header(fig, title: str, subtitle: str, handles: list, names: list[str], ncol: int) -> None:
    """Title, subtitle and legend in the top 0.95 inches."""
    height = fig.get_figheight()
    fig.text(0.015, 1 - 0.18 / height, title, fontsize=12, fontweight="bold", color=INK, va="top")
    fig.text(0.015, 1 - 0.45 / height, subtitle, fontsize=8.5, color=INK_SECONDARY, va="top")
    legend = fig.legend(
        handles, names, loc="upper left", bbox_to_anchor=(0.01, 1 - 0.68 / height),
        ncol=ncol, frameon=False, fontsize=8, handlelength=1.6, columnspacing=1.6,
    )
    # Not labelcolor=: matplotlib added it in 3.5.
    for text in legend.get_texts():
        text.set_color(INK_SECONDARY)


def _run_ticks(n_runs: int) -> list[int]:
    """Every run up to 8, else four evenly spaced ones from the first to the last."""
    if n_runs <= 8:
        return list(range(n_runs))
    return sorted({round(i * (n_runs - 1) / 3) for i in range(4)})


def draw_grid(
    rows: list[dict], runs: list[dict], cols: int, subtitle: str, out: Path, *, y_from_zero: bool = False
) -> None:
    import math
    import textwrap

    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator

    plt = _pyplot()
    n_runs, n = len(runs), len(rows)
    cols = max(1, min(cols, n))
    grid_rows = -(-n // cols)
    width = cols * 1.9 + 0.7
    # The run key, wrapped between entries, never inside one.
    key = ["Runs:"]
    for r, run in enumerate(runs):
        entry = f"{r + 1} {run_label(run)}"
        if len(key[-1]) + 4 + len(entry) > width * 15:
            key.append(entry)
        else:
            key[-1] += "    " + entry
    top = 1.0 + 0.16 * len(key) + 0.15
    fig, axes = plt.subplots(
        grid_rows, cols, figsize=(width, grid_rows * 1.5 + top + 0.45),
        sharex=True, sharey=True, squeeze=False, facecolor=SURFACE,
    )
    height = fig.get_figheight()
    fig.text(0.015, 1 - 1.0 / height, "\n".join(key), fontsize=7.5, color=INK_SECONDARY, va="top", linespacing=1.5)

    scores = [[math.nan if score is None else score for score in row["f1"]] for row in rows]
    defined = [score for row in scores for score in row if not math.isnan(score)]
    low = 0.0 if y_from_zero else max(0.0, math.floor((min(defined, default=0) - 0.05) * 10) / 10)
    span = max(n_runs - 1, 1)
    xs = list(range(n_runs))
    for i, ax in enumerate(axes.flat):
        if i >= n:
            ax.set_visible(False)
            # The panel above an empty one is the bottom of its column.
            if i - cols >= 0:
                axes.flat[i - cols].tick_params(labelbottom=True)
            continue
        pooled = i == 0
        ax.set_facecolor(SURFACE)
        ax.plot(xs, scores[i], color=TREND, linewidth=1.8, marker="o", markersize=3,
                markeredgewidth=0, zorder=2, clip_on=False)
        last = max((r for r in xs if not math.isnan(scores[i][r])), default=None)
        if last is not None:
            ax.plot([last], [scores[i][last]], "o", color=LATEST, markersize=5.5,
                    markeredgecolor=SURFACE, markeredgewidth=1, zorder=3, clip_on=False)
            ax.annotate(f"{scores[i][last]:.2f}", (last, scores[i][last]), xytext=(5, 0),
                        textcoords="offset points", va="center", fontsize=7.5, color=INK,
                        fontweight="bold" if pooled else "normal", annotation_clip=False)
        name = "\n".join(textwrap.wrap(rows[i]["name"], 26)[:2])
        ax.set_title(name, loc="left", fontsize=8, color=INK, pad=4, fontweight="bold" if pooled else "normal")
        ax.set_xlim(-0.12 * span, n_runs - 1 + 0.4 * span)
        ax.set_ylim(low, 1)
        ax.set_xticks(_run_ticks(n_runs))
        ax.set_xticklabels([str(r + 1) for r in _run_ticks(n_runs)])
        ax.yaxis.set_major_locator(MaxNLocator(nbins=3, steps=[1, 2.5, 5, 10]))
        ax.yaxis.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(colors=INK_SECONDARY, labelsize=7, length=0, pad=3)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(AXIS)

    handles = [
        Line2D([], [], color=TREND, linewidth=1.8, marker="o", markersize=3, markeredgewidth=0),
        Line2D([], [], color=LATEST, marker="o", markersize=5.5, markeredgecolor=SURFACE, linestyle=""),
    ]
    names = ["F1", "Latest run, labeled"]
    _header(fig, "F1 by variable across runs", subtitle, handles, names, ncol=2)
    fig.text(0.5, 0.12 / height, "Run", fontsize=8, color=INK_SECONDARY, ha="center")
    fig.subplots_adjust(left=0.45 / width, right=1 - 0.25 / width, top=1 - (top + 0.3) / height,
                        bottom=0.45 / height, wspace=0.3, hspace=0.75)
    fig.savefig(out, dpi=200, facecolor=SURFACE)
    print(f"Wrote {out}")


def draw(rows: list[dict], runs: list[dict], kind: str, subtitle: str, out: Path) -> None:
    """The dumbbell or the bars: one row per variable."""
    plt = _pyplot()
    labels = [run_label(run) for run in runs]
    row_height = 0.27 if kind == "dumbbell" else max(0.27, 0.055 * len(runs))
    legend_rows = 1 if kind == "dumbbell" else -(-len(runs) // 4)
    top = 0.95 + 0.2 * legend_rows
    fig, ax = plt.subplots(figsize=(9, row_height * len(rows) + top + 0.6), facecolor=SURFACE)

    if kind == "dumbbell":
        handles = plot_dumbbell(ax, rows)
        names = [f"First: {labels[0]}", "Runs in between", f"Latest: {labels[-1]}"]
        if len(runs) == 1:
            handles, names = handles[2:], [f"Run: {labels[0]}"]
        elif len(runs) == 2:
            handles, names = [handles[0], handles[2]], [names[0], names[2]]
        title = "F1 by variable, first run to latest"
        _text_columns(ax, rows)
    else:
        handles, names = plot_bars(ax, rows, len(runs)), labels
        title = f"F1 by variable across {len(runs)} runs"
    _style(ax, len(rows))
    _row_labels(ax, rows)

    _header(fig, title, subtitle, handles, names, ncol=3 if kind == "dumbbell" else 4)
    height = fig.get_figheight()
    right = 0.78 if kind == "dumbbell" else 0.96
    fig.subplots_adjust(left=0.3, right=right, top=1 - top / height, bottom=0.55 / height)
    fig.savefig(out, dpi=200, facecolor=SURFACE)
    print(f"Wrote {out}")


# ------------------------------------------------------------------ command line


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sweeps", type=Path, help="folder with one subfolder of artifacts per sweep")
    parser.add_argument("--truth", type=Path, help="folder of <patient_id>.json ground-truth files")
    parser.add_argument("--names", type=Path, help="variable groups JSON, for variable names")
    parser.add_argument("--sites", type=Path, help="site dictionary JSON")
    parser.add_argument("--bundle", type=Path, help="an exported data.js, instead of the folders")
    parser.add_argument("--runs", nargs="+", metavar="RUN_ID", help="plot only these runs (kept in date order)")
    parser.add_argument("--kind", choices=("grid", "dumbbell", "bars"), default="grid")
    parser.add_argument("--cols", type=int, default=6, help="panels per row, for --kind grid")
    parser.add_argument("--y-from-zero", action="store_true",
                        help="start the grid's y scale at 0, not just below the lowest score")
    parser.add_argument("--sort", choices=("latest", "order"), default="latest",
                        help="variables by latest F1, or in variable-groups order")
    parser.add_argument("--defaults", choices=("value", "blank"), default="value",
                        help="score default codes as their values, or as blank")
    parser.add_argument("-o", "--out", type=Path, default=Path("f1_progress.png"),
                        help="output file; the extension picks the format (png, svg, pdf)")
    args = parser.parse_args()

    bundle = load_bundle(args)
    runs = pick_runs(bundle, args.runs)
    rows = f1_rows(bundle, runs, args.defaults == "blank", args.sort)
    dates = [(run.get("started_at") or "")[:10] for run in runs]
    span = dates[0] if dates[0] == dates[-1] else f"{dates[0]} to {dates[-1]}"
    subtitle = (
        f"{len(runs)} run{'s' * (len(runs) != 1)}{', ' + span if dates[0] and dates[-1] else ''}  |  {len(bundle['patients'])} patients  |  "
        f"default codes scored as {'values' if args.defaults == 'value' else 'blank'}"
    )
    if args.kind == "grid":
        draw_grid(rows, runs, args.cols, subtitle, args.out, y_from_zero=args.y_from_zero)
    else:
        draw(rows, runs, args.kind, subtitle, args.out)


if __name__ == "__main__":
    main()
