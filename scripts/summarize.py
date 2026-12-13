import argparse
import glob
import os
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dgm_edit.data import EDIT_TYPES
from dgm_edit.editor import DEFAULT_METHODS

COLUMNS = {
    "psnr_unedit": ("PSNR", 1, True),
    "lpips_unedit": ("LPIPS x1e3", 1e3, False),
    "ssim_unedit": ("SSIM x1e2", 1e2, True),
    "clip_whole": ("CLIP whole", 1, True),
    "clip_edit": ("CLIP edited", 1, True),
    "recon_psnr": ("Recon PSNR", 1, True),
    "recon_lpips": ("Recon LPIPS x1e3", 1e3, False),
    "recon_ssim": ("Recon SSIM x1e2", 1e2, True),
    "pose_pck": ("Pose PCK@0.05 x1e2", 1e2, True),
    "depth_l1": ("Depth L1 x1e2", 1e2, False),
    "seconds": ("Time (s)", 1, False),
}
COUNT_COLUMNS = {"n": "images", "n_person": "images with a person"}
EDIT_COLUMNS = ["psnr_unedit", "lpips_unedit", "ssim_unedit", "clip_whole", "clip_edit", "seconds"]
RECON_COLUMNS = ["recon_psnr", "recon_lpips", "recon_ssim"]
CATEGORY_COLUMNS = ["ssim_unedit", "lpips_unedit", "clip_whole"]


def parse_args():
    p = argparse.ArgumentParser(description="Aggregate per-image metrics into result tables.")
    p.add_argument("--output_path", default="output")
    p.add_argument("--methods", nargs="+", default=None)
    p.add_argument("--decimals", type=int, default=2)
    return p.parse_args()


def load_metrics(output_path, methods):
    frames = []
    for path in sorted(glob.glob(os.path.join(output_path, "metrics", "*.csv"))):
        method = os.path.splitext(os.path.basename(path))[0]
        if methods and method not in methods:
            continue
        df = pd.read_csv(path, dtype={"key": str, "category": str})
        df["method"] = method
        frames.append(df)
    if not frames:
        raise SystemExit("no metric files found, run scripts/evaluate.py first")
    data = pd.concat(frames, ignore_index=True)
    timing_path = os.path.join(output_path, "timing.csv")
    if os.path.exists(timing_path):
        timing = pd.read_csv(timing_path, dtype={"key": str})
        timing = timing.groupby(["key", "method"], as_index=False)["seconds"].last()
        data = data.merge(timing, on=["key", "method"], how="left")
    return data


def method_order(methods):
    known = [m for m in DEFAULT_METHODS if m in methods]
    return known + sorted(m for m in methods if m not in known)


def has_values(data, column):
    return column in data.columns and data[column].notna().any()


def mean_table(data, columns, count="n"):
    columns = [c for c in columns if has_values(data, c)]
    if not columns:
        return pd.DataFrame(), {}, {}
    table = data.groupby("method")[columns].mean()
    for c in columns:
        table[c] = table[c] * COLUMNS[c][1]
    table.insert(0, count, data.groupby("method").size())
    table = table.reindex(method_order(list(table.index)))
    names = {c: COLUMNS[c][0] for c in columns}
    higher = {c: COLUMNS[c][2] for c in columns}
    return table, names, higher


def category_table(data, column):
    if not has_values(data, column):
        return pd.DataFrame(), {}, {}
    table = data.pivot_table(index="method", columns="category", values=column, aggfunc="mean")
    table = table[sorted(table.columns, key=int)] * COLUMNS[column][1]
    table = table.reindex(method_order(list(table.index)))
    names = {c: EDIT_TYPES.get(c, c) for c in table.columns}
    higher = {c: COLUMNS[column][2] for c in table.columns}
    return table, names, higher


def condition_table(data):
    parts, names, higher = [], {}, {}
    if has_values(data, "pose_pck"):
        t, n, h = mean_table(data[data["pose_pck"].notna()], ["pose_pck"], count="n_person")
        parts.append(t)
        names.update(n)
        higher.update(h)
    if has_values(data, "depth_l1"):
        t, n, h = mean_table(data, ["depth_l1"])
        parts.append(t.drop(columns="n"))
        names.update(n)
        higher.update(h)
    if not parts:
        return pd.DataFrame(), {}, {}
    table = pd.concat(parts, axis=1)
    return table.reindex(method_order(list(table.index))), names, higher


def best_methods(table, higher):
    best = {}
    for c, up in higher.items():
        if table[c].notna().any():
            best[c] = table[c].idxmax() if up else table[c].idxmin()
    return best


def format_cell(value, column, decimals, best, method, bold, missing="-"):
    if column in COUNT_COLUMNS:
        return missing if pd.isna(value) else str(int(value))
    if pd.isna(value):
        return missing
    text = f"{value:.{decimals}f}"
    return bold(text) if best.get(column) == method else text


def to_markdown(title, table, names, higher, decimals):
    best = best_methods(table, higher)
    cols = list(table.columns)
    heads = [COUNT_COLUMNS[c] if c in COUNT_COLUMNS else f"{names[c]} ({'higher' if higher[c] else 'lower'})"
             for c in cols]
    lines = [f"### {title}", "", "| method | " + " | ".join(heads) + " |", "|---|" + "---|" * len(cols)]
    for method, row in table.iterrows():
        cells = [format_cell(row[c], c, decimals, best, method, lambda s: f"**{s}**") for c in cols]
        lines.append(f"| {method} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def tex(text):
    return text.replace("_", r"\_").replace("&", r"\&").replace("%", r"\%")


def to_latex(title, table, names, higher, decimals):
    best = best_methods(table, higher)
    cols = [c for c in table.columns if c not in COUNT_COLUMNS]
    up, down = r"$\uparrow$", r"$\downarrow$"
    heads = [
        tex(names[c]).replace(" x1e3", r" ($\times 10^3$)").replace(" x1e2", r" ($\times 10^2$)")
        + " " + (up if higher[c] else down)
        for c in cols
    ]
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        r"\begin{tabular}{@{}l" + "c" * len(cols) + r"@{}}",
        r"\toprule",
        "Method & " + " & ".join(heads) + r" \\",
        r"\midrule",
    ]
    for method, row in table.iterrows():
        cells = [format_cell(row[c], c, decimals, best, method, lambda s: r"\textbf{" + s + "}", "--") for c in cols]
        lines.append(tex(method) + " & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\caption{" + tex(title) + "}", r"\end{table*}", ""]
    return "\n".join(lines)


def main():
    args = parse_args()
    data = load_metrics(args.output_path, args.methods)
    out_dir = os.path.join(args.output_path, "results")
    os.makedirs(out_dir, exist_ok=True)

    tables = [
        ("editing", "Editing on PIE-Bench (PSNR, LPIPS and SSIM outside the edit mask)",
         mean_table(data, EDIT_COLUMNS)),
        ("reconstruction", "Reconstruction of the source branch",
         mean_table(data[data["recon_psnr"].notna()] if "recon_psnr" in data else data.iloc[:0], RECON_COLUMNS)),
        ("conditions", "Condition fidelity (pose PCK only on images with a detected person)",
         condition_table(data)),
    ]
    if "has_person" in data.columns and (data["has_person"] == 1).any():
        tables.append(("editing_person", "Editing on images with a detected person",
                       mean_table(data[data["has_person"] == 1], EDIT_COLUMNS)))
    for column in CATEGORY_COLUMNS:
        tables.append((f"category_{column}", f"{COLUMNS[column][0]} per editing type",
                       category_table(data, column)))

    markdown, latex = [], []
    for name, title, (table, names, higher) in tables:
        if table.empty:
            continue
        table.to_csv(os.path.join(out_dir, f"{name}.csv"), float_format="%.6f")
        markdown.append(to_markdown(title, table, names, higher, args.decimals))
        latex.append(to_latex(title, table, names, higher, args.decimals))

    with open(os.path.join(out_dir, "summary.md"), "w") as f:
        f.write("\n".join(markdown))
    with open(os.path.join(out_dir, "tables.tex"), "w") as f:
        f.write("\n".join(latex))
    print("\n".join(markdown))
    print(f"tables written to {out_dir}")


if __name__ == "__main__":
    main()
