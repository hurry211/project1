#!/usr/bin/env python3
"""Render and recheck a review board from an Example 1 run archive."""

import argparse
import json
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.dont_write_bytecode = True
from run import OFFICIAL_SOURCE_SHA256, SIDES, digest, field_values, freeze, independent_check


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def close(actual, expected, label):
    require(math.isclose(actual, expected, rel_tol=1e-11, abs_tol=1e-14),
            f"{label}: recorded {expected}, recomputed {actual}")


def record_for(rows, backend, n, kind, repeat=1):
    name = f"{backend}-{kind}-{n}" + (f"-{repeat}" if kind == "good" else "")
    matches = [row for row in rows if row["path"] == name]
    require(len(matches) == 1, f"Expected one record for {name}")
    return matches[0]


def audit_archive(run_dir):
    results = read_json(run_dir / "results.json")
    frozen = read_json(run_dir / "candidate-freeze.json")
    spec = read_json(run_dir / "spec.json")
    require(results["passed"], "Archive is not marked passed")
    require(freeze(run_dir / "problem.md") == spec, "problem.md and spec.json disagree")
    require(digest(run_dir / "problem.md") == frozen["problem_sha256"], "problem.md hash mismatch")
    require(digest(run_dir / "spec.json") == frozen["spec_sha256"], "spec.json hash mismatch")
    for case, expected in frozen["sources"].items():
        require(digest(run_dir / f"{case}.cpp") == expected, f"{case}.cpp hash mismatch")
    for n, expected in frozen["meshes"].items():
        require(digest(run_dir / f"mesh-{n}.mesh") == expected, f"mesh-{n}.mesh hash mismatch")
    require(digest(run_dir / "official-ex1.cpp") == OFFICIAL_SOURCE_SHA256,
            "Official Example 1 source hash mismatch")
    require(results["official"]["source_sha256"] == OFFICIAL_SOURCE_SHA256,
            "Recorded official source hash mismatch")
    require(digest(run_dir / "official" / "sol.gf") == results["official"]["field_sha256"],
            "Official field hash mismatch")

    fields = {}
    for row in results["runs"]:
        n = row["n"]
        field_path = run_dir / row["path"] / "sol.gf"
        require(digest(field_path) == row["field_sha256"], f"{row['path']} field hash mismatch")
        values = field_values(field_path, n)
        check = independent_check(values, n, spec)
        close(check["discrete_relative_residual"], row["discrete_relative_residual"],
              f"{row['path']} independent residual")
        for side in SIDES:
            close(check["boundary_max_abs_by_side"][side], row["boundary_max_abs_by_side"][side],
                  f"{row['path']} {side} boundary")
        require(check["boundary_pass"] == row["boundary_pass"], f"{row['path']} boundary verdict mismatch")
        require(check["residual_pass"] == row["residual_pass"], f"{row['path']} residual verdict mismatch")
        if "good" in row["path"]:
            require(row["converged"] and check["boundary_pass"] and check["residual_pass"],
                    f"Positive case failed: {row['path']}")
        else:
            require(row["converged"] and check["residual_pass"] and not check["boundary_pass"],
                    f"Negative case was not rejected as expected: {row['path']}")
            require(check["boundary_max_abs_by_side"]["top"] >= 0.12,
                    f"Negative case did not inject the top-boundary fault: {row['path']}")
        fields[row["path"]] = values
    return results, frozen, spec, fields


def official_comparison(run_dir, results, fields, backend):
    n = results["official"]["n"]
    official = field_values(run_dir / "official" / "sol.gf", n)
    per_run = {}
    for row in results["runs"]:
        if row["backend"] == backend and row["n"] == n and "good" in row["path"]:
            delta = max(abs(a - b) for a, b in zip(fields[row["path"]], official))
            close(delta, results["official"]["per_run_field_max_abs_difference"][
                f"{backend}-{row['path'].rsplit('-', 1)[1]}"], f"{row['path']} official difference")
            require(delta <= results["official"]["field_abs_tolerance"],
                    f"Official field comparison failed: {row['path']}")
            per_run[row["path"]] = delta
    require(per_run, f"No official comparison records for backend {backend}")
    return official, per_run


def draw_board(run_dir, out_dir, results, spec, fields, backend, level):
    good_row = record_for(results["runs"], backend, level, "good")
    bad_row = record_for(results["runs"], backend, level, "bad")
    good = np.asarray(fields[good_row["path"]]).reshape(level + 1, level + 1)
    bad = np.asarray(fields[bad_row["path"]]).reshape(level + 1, level + 1)
    difference = np.abs(good - bad)
    n_official = results["official"]["n"]
    official_row = record_for(results["runs"], backend, n_official, "good")
    official = np.asarray(fields[official_row["path"]]).reshape(n_official + 1, n_official + 1)

    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5), constrained_layout=True)
    good_image = axes[0, 0].imshow(good, origin="lower", extent=[0, 1, 0, 1], cmap="viridis")
    bad_image = axes[0, 1].imshow(bad, origin="lower", extent=[0, 1, 0, 1], cmap="viridis")
    fig.colorbar(good_image, ax=axes[0, 0])
    fig.colorbar(bad_image, ax=axes[0, 1])
    axes[0, 0].set_title("Positive: -Laplacian(u) = 1, all boundaries u = 0")
    axes[0, 1].set_title("Negative: top boundary incorrectly set to 0.125")
    for ax in axes[0, :]:
        ax.set_xlabel("x")
        ax.set_ylabel("y")

    x = np.linspace(0.0, 1.0, level + 1)
    axes[1, 0].plot(x, good[-1, :], label="positive", linewidth=2.2)
    axes[1, 0].plot(x, bad[-1, :], label="negative", linewidth=2.2)
    axes[1, 0].axhline(spec["dirichlet"]["top"], color="black", linestyle="--", label="input specification")
    axes[1, 0].set_title("Top boundary trace")
    axes[1, 0].set_xlabel("x")
    axes[1, 0].set_ylabel("u")
    axes[1, 0].grid(alpha=0.25)
    axes[1, 0].legend()

    axes[1, 1].axis("off")
    official_values = field_values(run_dir / "official" / "sol.gf", n_official)
    official_grid = np.asarray(official_values).reshape(n_official + 1, n_official + 1)
    official_difference = np.abs(official - official_grid)
    official_delta = float(np.max(official_difference))
    summary = (
        f"Backend: {backend}    Field level: {level} x {level}\n"
        f"Input: unit square, Q1, -Laplacian(u) = 1\n"
        f"Required boundary: bottom/right/top/left = 0\n\n"
        f"Positive: converged, boundary PASS, residual PASS\n"
        f"  max independent residual = {good_row['discrete_relative_residual']:.3e}\n\n"
        f"Negative: converged, residual PASS\n"
        f"  top boundary error = {bad_row['boundary_max_abs_by_side']['top']:.3e}\n"
        f"  verdict: REJECTED by input-consistency check\n\n"
        f"Official Example 1: max field difference = {official_delta:.3e}\n"
        f"  tolerance = {results['official']['field_abs_tolerance']:.1e} -> PASS\n"
    )
    axes[1, 1].text(0.02, 0.98, summary, va="top", ha="left", family="monospace", fontsize=10.5)
    fig.suptitle("MFEM Example 1: solved system versus intended problem", fontsize=15)
    board_path = out_dir / "demo-board.png"
    fig.savefig(board_path, dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), constrained_layout=True)
    image = axes[0].imshow(official, origin="lower", extent=[0, 1, 0, 1], cmap="viridis")
    axes[0].set_title(f"Candidate field, {n_official} x {n_official}")
    fig.colorbar(image, ax=axes[0])
    image = axes[1].imshow(official_difference, origin="lower", extent=[0, 1, 0, 1], cmap="magma")
    axes[1].set_title(f"|candidate - official|, max = {official_delta:.3e}")
    fig.colorbar(image, ax=axes[1])
    for ax in axes:
        ax.set_xlabel("x")
        ax.set_ylabel("y")
    official_path = out_dir / "demo-official.png"
    fig.savefig(official_path, dpi=180)
    plt.close(fig)
    return board_path, official_path


def write_summary(out_dir, run_dir, results, frozen, spec, backend, level, board_path, official_path,
                  official_per_run):
    rows = results["runs"]
    good_rows = [row for row in rows if row["backend"] == backend and "good" in row["path"]]
    bad_rows = [row for row in rows if row["backend"] == backend and "bad" in row["path"]]
    good_rows.sort(key=lambda row: row["n"])
    bad_rows.sort(key=lambda row: row["n"])
    max_residual = max(row["discrete_relative_residual"] for row in good_rows)
    max_boundary = max(max(row["boundary_max_abs_by_side"].values()) for row in good_rows)
    official_delta = results["official"]["field_max_abs_difference"]

    lines = [
        "# MFEM Example 1 完整演示",
        "",
        f"- 输入归档：`{run_dir.name}`",
        f"- 展示后端：`{backend}`",
        f"- 问题：单位正方形上 `−Δu = 1`，四边 `u = 0`，Q1 四边形，双精度。",
        f"- 验收门槛：边界 `{spec['boundary_abs_tol']:.0e}`，独立离散相对残差 "
        f"`{spec['discrete_residual_rel_tol']:.0e}`，官方场最大差 `{spec['official_field_abs_tol']:.0e}`。",
        "",
        "## 现场对照板",
        "",
        f"![正例、错边界负例与验收结论]({board_path.name})",
        "",
        "## 1. 正例：程序忠实实现了原题",
        "",
        "| 每边单元数 | DOFs | CG 迭代 | 独立相对残差 | 边界最大误差 | 结论 |",
        "|---:|---:|---:|---:|---:|---|",
    ]
    for row in good_rows:
        boundary = max(row["boundary_max_abs_by_side"].values())
        lines.append(f"| {row['n']} | {row['dofs']} | {row['iterations']} | "
                     f"{row['discrete_relative_residual']:.3e} | {boundary:.3e} | 通过 |")
    lines.extend([
        "",
        f"正例全部收敛；最大独立相对残差为 `{max_residual:.3e}`，最大边界误差为 `{max_boundary:.3e}`。",
        "",
        "## 2. 错边界负例：收敛不等于解对题",
        "",
        "| 每边单元数 | CG 收敛 | 独立相对残差 | 上边界误差 | 结论 |",
        "|---:|---|---:|---:|---|",
    ])
    for row in bad_rows:
        lines.append(f"| {row['n']} | 是 | {row['discrete_relative_residual']:.3e} | "
                     f"{row['boundary_max_abs_by_side']['top']:.3e} | 拒绝 |")
    lines.extend([
        "",
        "负例把上边界写成 `0.125`，但 CG 仍收敛，独立内点残差也通过。验收器回到原始 "
        "`problem.md`，发现上边界偏离规定的 `0`，因此拒绝该场。右、左边界最大值同样出现 "
        "`0.125` 是上边界角点共享所致；注入故障位于上边界。",
        "",
        "## 3. 官方 Example 1 同网格对照",
        "",
        f"![候选场与官方场差]({official_path.name})",
        "",
        f"固定 MFEM 提交 `{results['official']['commit']}`，在 `{results['official']['n']}×"
        f"{results['official']['n']}` 同网格、同 Q1 空间、同部分组装下对照。最大逐顶点差为 "
        f"`{official_delta:.3e}`，小于门槛 `{results['official']['field_abs_tolerance']:.1e}`。",
        "",
        "| 运行 | 官方场最大差 |",
        "|---|---:|",
    ])
    for name, delta in official_per_run.items():
        lines.append(f"| `{name}` | {delta:.3e} |")
    lines.extend([
        "",
        "## 4. 可复核性",
        "",
        "报告器重新计算了 `problem.md` 冻结哈希、规格哈希、生成源码哈希、网格哈希、官方源码哈希、"
        "场文件哈希，并用独立 Q1 模板重算全部归档场的边界误差与离散残差。",
        "",
        f"- 原题 SHA-256：`{frozen['problem_sha256']}`",
        f"- 候选源码 SHA-256：`{frozen['sources']['candidate']}`",
        f"- 官方源码 SHA-256：`{results['official']['source_sha256']}`",
        "",
        "## 5. 复跑",
        "",
        "从归档根目录执行以下命令。编译所用的 UCRT64 和 Python 版本见 `toolchain.json`。",
        "",
        "```powershell",
        r"python .\replay\report.py .",
        r"python .\replay\run.py --problem .\problem.md --official-source .\official-ex1.cpp --msys2-root C:\msys64 --output ..\mfem-ex1-reproduced",
        "```",
        "",
    ])
    summary_path = out_dir / "demo-summary.md"
    summary_path.write_text("\n".join(lines), encoding="utf-8")
    payload = {
        "passed": True,
        "backend": backend,
        "level": level,
        "input_problem_sha256": frozen["problem_sha256"],
        "positive": {
            "runs": len(good_rows),
            "max_discrete_relative_residual": max_residual,
            "max_boundary_abs_error": max_boundary,
            "passed": True,
        },
        "negative": {
            "runs": len(bad_rows),
            "all_converged": all(row["converged"] for row in bad_rows),
            "all_residual_pass": all(row["residual_pass"] for row in bad_rows),
            "all_rejected_at_boundary": all(not row["boundary_pass"] for row in bad_rows),
            "top_boundary_abs_error": max(row["boundary_max_abs_by_side"]["top"] for row in bad_rows),
        },
        "official": results["official"],
        "artifacts": {
            "board": board_path.name,
            "official_plot": official_path.name,
            "summary": summary_path.name,
        },
    }
    (out_dir / "demo-summary.json").write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return summary_path


def render_archive(run_dir):
    results, frozen, spec, fields = audit_archive(run_dir)
    backend = "cpu"
    level = results["official"]["n"]
    official, official_per_run = official_comparison(run_dir, results, fields, backend)
    out_dir = run_dir / "demo"
    out_dir.mkdir()
    board, official_plot = draw_board(run_dir, out_dir, results, spec, fields, backend, level)
    return write_summary(out_dir, run_dir, results, frozen, spec, backend, level,
                         board, official_plot, official_per_run)


def check_manifest(run_dir):
    manifest = {}
    for line in (run_dir / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        value, name = line.split("  ", 1)
        require(name not in manifest, f"Duplicate archive path: {name}")
        manifest[name] = value
    files = {path.relative_to(run_dir).as_posix(): path for path in run_dir.rglob("*")
             if path.is_file() and path != run_dir / "SHA256SUMS"}
    require(manifest.keys() == files.keys(), "Archive file list differs from SHA256SUMS")
    for name, path in files.items():
        require(digest(path) == manifest[name], f"Archive hash mismatch: {name}")
    return len(files)


def main():
    parser = argparse.ArgumentParser(description="Verify the archived Example 1 calculations and hashes.")
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    archive = args.run_dir.resolve()
    count = check_manifest(archive)
    results, _, _, fields = audit_archive(archive)
    official_comparison(archive, results, fields, "cpu")
    print(f"PASS: {count} file hashes, independent field checks, and official comparison")


if __name__ == "__main__":
    main()
