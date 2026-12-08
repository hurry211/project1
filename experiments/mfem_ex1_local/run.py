#!/usr/bin/env python3
"""Generate, run and independently verify a rectangular Q1 Poisson study."""

import argparse
import hashlib
from importlib.metadata import version
import json
import math
import os
import platform
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time


ROOT = Path(__file__).resolve().parent
SIDES = ("bottom", "right", "top", "left")
OFFICIAL_COMMIT = "d964264cdb9a13e94a201b6c236c7721e0c8765f"
OFFICIAL_SOURCE_SHA256 = "8a5841730522a7e5fb38bd1280c5129935450601f358f01b5b26076b6a2a9f29"


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(block)
    return sha.hexdigest()


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def freeze(problem):
    blocks = re.findall(r"^```json\s*\n(.*?)^```\s*$", problem.read_text(encoding="utf-8"), re.M | re.S)
    if len(blocks) != 1:
        raise ValueError("problem.md must contain exactly one JSON specification")
    spec = json.loads(blocks[0])
    if set(spec) != {"domain", "diffusion", "source", "dirichlet", "order", "levels",
                     "boundary_abs_tol", "discrete_residual_rel_tol", "official_field_abs_tol"}:
        raise ValueError("Missing or unsupported specification fields")
    left, right, bottom, top = spec["domain"]
    if (left, right, bottom, top) != (0, 1, 0, 1):
        raise ValueError("This baseline requires the unit square [0,1] × [0,1]")
    if spec["order"] != 1 or spec["source"] != 1 or spec["diffusion"] != 1 or spec["dirichlet"] != dict.fromkeys(SIDES, 0):
        raise ValueError("This Example 1 experiment requires Q1, unit source and diffusion, and zero Dirichlet values")
    levels = spec["levels"]
    if not levels or any(type(n) is not int or not 4 <= n <= 64 or n & (n-1) for n in levels) or levels != sorted(set(levels)):
        raise ValueError("Use increasing, distinct power-of-two qualification levels from 4 to 64")
    limits = {"boundary_abs_tol": 1e-12, "discrete_residual_rel_tol": 2e-8,
              "official_field_abs_tol": 5e-8}
    for key, limit in limits.items():
        if not math.isfinite(spec[key]) or not 0 < spec[key] <= limit:
            raise ValueError(f"Expected a tolerance in (0, {limit:g}] for {key}")
    return spec


def render_solver(path, template, spec, *, average_corners=False, source=None, edges=None,
                  exact_cpp=None, source_cpp=None, diffusion_cpp=None, wrong_top=False):
    coefficients = spec.get("dirichlet", dict.fromkeys(SIDES, 0)) if edges is None else edges
    substitutions = {
        "ORDER": 1,
        "SOURCE": 0.0 if source_cpp is not None else (spec.get("source", 0.0) if source is None else source),
        "MANUFACTURED": int(exact_cpp is not None), "WRONG_TOP": int(wrong_top),
        "EXACT_CPP": exact_cpp or "0.0", "SOURCE_CPP": source_cpp or "0.0",
        "DIFFUSION_CPP": diffusion_cpp or "0.0", "VARIABLE_DIFFUSION": int(diffusion_cpp is not None),
        "FUNCTION_SOURCE": int(source_cpp is not None),
        "DIFFUSION": 1.0 if diffusion_cpp is not None else spec["diffusion"],
        "AVERAGE_CORNERS": int(average_corners),
        **{f"{side.upper()}_VALUE": coefficients[side] for side in SIDES},
    }
    for name, value in substitutions.items():
        template = template.replace(f"@{name}@", str(value))
    path.write_text(template, encoding="utf-8")


def create_mesh(path, domain, n):
    left, right, bottom, top = domain
    width = n + 1
    vertex = lambda x, y: y * width + x
    with path.open("w", encoding="ascii", newline="\n") as f:
        f.write(f"MFEM mesh v1.0\n\ndimension\n2\n\nelements\n{n*n}\n")
        for y in range(n):
            for x in range(n):
                ids = (vertex(x, y), vertex(x+1, y), vertex(x+1, y+1), vertex(x, y+1))
                f.write("1 3 " + " ".join(map(str, ids)) + "\n")
        f.write(f"\nboundary\n{4*n}\n")
        for i in range(n):
            for attr, start, end in ((1, (i, 0), (i+1, 0)), (2, (n, i), (n, i+1)),
                                     (3, (i+1, n), (i, n)), (4, (0, i+1), (0, i))):
                f.write(f"{attr} 1 {vertex(*start)} {vertex(*end)}\n")
        f.write(f"\nvertices\n{width*width}\n2\n")
        for y in range(width):
            for x in range(width):
                f.write(f"{left + (right-left)*x/n:.17g} {bottom + (top-bottom)*y/n:.17g}\n")


def field_values(path, n):
    return scalar_p1_values(path, (n+1)**2)


def scalar_p1_values(path, ndofs):
    header, ordering, data = path.read_text(encoding="ascii").partition("Ordering: 0")
    if not ordering or "H1_2D_P1" not in header or "VDim: 1" not in header:
        raise ValueError(f"Unexpected MFEM field space: {path}")
    values = [float(value) for value in data.split()]
    if len(values) != ndofs or not all(map(math.isfinite, values)):
        raise ValueError(f"Invalid or incomplete scalar field: {path}")
    return values


def independent_check(values, n, spec, *, average_corners=False):
    """Apply the independent assembled Q1 stencil on the structured grid."""
    width = n + 1
    boundary = (values[:width], values[n::width], values[-width:], values[::width])
    prescribed = spec["dirichlet"]
    corners = ((0, 0), (n, 0), (n, n), (0, n))
    corner_values = {
        xy: 0.5*prescribed[SIDES[i-1]] + 0.5*prescribed[SIDES[i]]
        for i, xy in enumerate(corners)
    } if average_corners else {}
    errors = {side: max(abs(v-prescribed[side]) for v in (edge[1:-1] if average_corners else edge))
              for side, edge in zip(SIDES, boundary)}
    corner_error = max((abs(values[y*width+x]-v) for (x, y), v in corner_values.items()), default=0.0)
    left, right, bottom, top = spec["domain"]
    dx, dy = (right-left)/n, (top-bottom)/n
    rx, ry = spec["diffusion"] * dy/dx, spec["diffusion"] * dx/dy
    load = spec["source"] * dx * dy
    center, horizontal = 4*(rx+ry)/3, (ry-2*rx)/3
    vertical, diagonal = (rx-2*ry)/3, -(rx+ry)/6

    def residual(x, y):
        j = y*width + x
        return math.fsum((center*values[j], horizontal*(values[j-1]+values[j+1]),
                          vertical*(values[j-width]+values[j+width]),
                          diagonal*sum(values[j+off] for off in (-width-1, -width+1, width-1, width+1)), -load))

    residual_norm = math.sqrt(math.fsum(residual(x, y)**2 for y in range(1, n) for x in range(1, n)))
    scale = (n-1)*abs(load)
    if average_corners:
        prescribed_nodes = {
            **{(x, edge): prescribed[side] for x in range(1, n)
               for edge, side in ((0, "bottom"), (n, "top"))},
            **{(edge, y): prescribed[side] for y in range(1, n)
               for edge, side in ((0, "left"), (n, "right"))},
            **corner_values,
        }
        offsets = ((-1, 0, horizontal), (1, 0, horizontal), (0, -1, vertical), (0, 1, vertical),
                   (-1, -1, diagonal), (-1, 1, diagonal), (1, -1, diagonal), (1, 1, diagonal))
        scale = math.sqrt(math.fsum(
            (load - sum(c*prescribed_nodes.get((x+dx, y+dy), 0.0) for dx, dy, c in offsets))**2
            for y in range(1, n) for x in range(1, n)))
    rel = residual_norm/scale if scale else residual_norm
    result = {"boundary_max_abs_by_side": errors, "discrete_relative_residual": rel,
              "boundary_pass": max(corner_error, *errors.values()) <= spec["boundary_abs_tol"],
              "residual_pass": rel <= spec["discrete_residual_rel_tol"]}
    if average_corners:
        result.update(corner_max_abs_error=corner_error, residual_norm=residual_norm,
                      constrained_rhs_norm=scale)
    return result


def execute(command, cwd, log, timeout=240, env=None):
    write_json(log.with_suffix(".argv.json"), list(map(str, command)))
    start = time.perf_counter()
    with log.open("w", encoding="utf-8") as handle:
        subprocess.run(command, cwd=cwd, stdout=handle, stderr=subprocess.STDOUT,
                       timeout=timeout, check=True, env=env)
    return time.perf_counter() - start


def toolchain(msys2_root):
    ucrt = msys2_root / "ucrt64"
    programs = {name: ucrt / "bin" / f"{name}.exe"
                for name in ("g++", "cmake", "ninja")}
    pacman = msys2_root / "usr/bin/pacman.exe"
    mfem_dir = ucrt / "lib/cmake/mfem"
    for path in (*programs.values(), pacman, mfem_dir):
        if not path.exists():
            raise FileNotFoundError(f"Required UCRT64 tool or MFEM configuration is missing: {path}")
    env = dict(os.environ)
    env["PATH"] = os.pathsep.join((str(ucrt / "bin"), env.get("PATH", "")))
    packages = ["mingw-w64-ucrt-x86_64-" + name for name in ("mfem", "gcc", "cmake", "ninja")]
    versions = {name: subprocess.check_output([path, "--version"], env=env, text=True).splitlines()[0]
                for name, path in programs.items()}
    versions.update(python=sys.version, platform=platform.platform(),
                    report_dependencies={name: version(name) for name in ("numpy", "matplotlib")},
                    packages=dict(line.split(maxsplit=1) for line in
                                  subprocess.check_output([pacman, "-Q", *packages],
                                                          env=env, text=True).splitlines()))
    return programs, mfem_dir, env, versions


def build(out, build_root, tools, mfem_dir, env, name, options):
    target = build_root / name
    execute([tools["cmake"], "-S", out / "replay", "-B", target, "-G", "Ninja",
             "-DCMAKE_BUILD_TYPE=Release", f"-DMFEM_DIR={mfem_dir.as_posix()}",
             f"-DUCRT64_ROOT={mfem_dir.parents[2].as_posix()}",
             f"-DCMAKE_PREFIX_PATH={mfem_dir.parents[2].as_posix()}",
             f"-DCMAKE_CXX_COMPILER={tools['g++'].as_posix()}",
             f"-DCMAKE_MAKE_PROGRAM={tools['ninja'].as_posix()}", *options],
            out, out / f"{name}-configure.log", env=env)
    execute([tools["cmake"], "--build", target, "--parallel", "2"], out,
            out / f"{name}-compile.log", env=env)
    return target


def solve(out, binary, mesh, n, spec, env):
    out.mkdir()
    wall = execute([binary, mesh], out, out / "run.log", env=env)
    metrics = json.loads((out / "solver.json").read_text(encoding="utf-8"))
    start = time.perf_counter()
    values = field_values(out / "sol.gf", n)
    check = independent_check(values, n, spec)
    verify = time.perf_counter() - start
    if metrics["dofs"] != (n+1)**2 or not metrics["converged"] or not check["residual_pass"]:
        raise ValueError(f"Solve or independent residual failed: {out}")
    return values, {"path": str(out.name), "n": n, "backend": "cpu", **metrics, **check,
                    "native_wall_s": wall, "independent_check_s": verify, "solve_and_check_s": wall+verify,
                    "field_sha256": digest(out / "sol.gf"), "mesh_sha256": digest(mesh)}


def run(args, out, build_root):
    sys.dont_write_bytecode = True
    from report import render_archive

    programs, mfem_dir, env, versions = toolchain(args.msys2_root)
    problem = args.problem.read_bytes()
    out.mkdir()
    replay = out / "replay"
    replay.mkdir()
    for name in ("run.py", "CMakeLists.txt", "solve.cpp.in", "report.py"):
        shutil.copyfile(ROOT / name, replay / name)
    (out / "problem.md").write_bytes(problem)
    spec = freeze(out / "problem.md")
    write_json(out / "spec.json", spec)
    write_json(out / "toolchain.json", {**versions, "official_source_sha256": OFFICIAL_SOURCE_SHA256})

    template = (replay / "solve.cpp.in").read_text(encoding="utf-8")
    sources = {}
    for case, top in (("candidate", 0.0), ("bad_boundary", 0.125)):
        path = out / f"{case}.cpp"
        render_solver(path, template, spec, edges={**spec["dirichlet"], "top": top})
        sources[case] = digest(path)

    n_official = 128
    levels = [*spec["levels"], n_official]
    meshes = {n: out / f"mesh-{n}.mesh" for n in levels}
    for n, mesh in meshes.items():
        create_mesh(mesh, spec["domain"], n)
    frozen = {"problem_sha256": digest(out / "problem.md"), "spec_sha256": digest(out / "spec.json"),
              "sources": sources, "meshes": {n: digest(p) for n, p in meshes.items()},
              "attributes": dict(zip(SIDES, range(1, 5))), "space": "Q1 quadrilateral",
              "assembly": "partial", "solver": "CG + operator Jacobi", "relative_cg_tolerance": 1e-12}
    write_json(out / "candidate-freeze.json", frozen)

    bins = build(out, build_root, programs, mfem_dir, env, "candidate-build",
                 [f"-DSOURCE_DIR={out.as_posix()}"])
    rows = []
    for n in levels:
        good, record = solve(out / f"cpu-good-{n}-1", bins / "candidate.exe",
                             meshes[n], n, spec, env)
        if not record["boundary_pass"]:
            raise ValueError(f"Positive case failed the independent boundary check at {n} x {n}")
        rows.append(record)
        if n == n_official:
            candidate_field = good
        _, record = solve(out / f"cpu-bad-{n}", bins / "bad_boundary.exe",
                          meshes[n], n, spec, env)
        if record["boundary_pass"] or record["boundary_max_abs_by_side"]["top"] < 0.12:
            raise ValueError(f"Failed to detect the injected boundary fault at {n} x {n}")
        rows.append(record)
        print(f"{n} x {n}: positive accepted; converged negative rejected", flush=True)
    write_json(out / "candidate-results.json", rows)

    # Freeze the candidate outputs before accessing the official example for comparison.
    tracked = args.official_source.read_bytes()
    official_copy = out / "official-ex1.cpp"
    if hashlib.sha256(tracked).hexdigest() != OFFICIAL_SOURCE_SHA256:
        raise ValueError("Official Example 1 source does not match the pinned source hash")
    official_copy.write_bytes(tracked)
    official_bins = build(out, build_root, programs, mfem_dir, env, "official-build",
                          [f"-DOFFICIAL_EX1={official_copy.as_posix()}"])
    ref = out / "official"
    ref.mkdir()
    execute([official_bins / "official.exe", "-m", meshes[n_official], "-o", "1", "-d", "cpu", "-pa", "-no-vis"],
            ref, ref / "run.log", env=env)
    reference = field_values(ref / "sol.gf", n_official)
    delta = max(abs(a-b) for a, b in zip(candidate_field, reference, strict=True))
    passed = delta <= spec["official_field_abs_tol"]
    write_json(out / "results.json", {"passed": passed, "runs": rows, "platform": platform.platform(),
               "official": {"commit": OFFICIAL_COMMIT, "source_sha256": digest(official_copy), "n": n_official,
                            "field_max_abs_difference": delta, "per_run_field_max_abs_difference": {"cpu-1": delta},
                            "field_abs_tolerance": spec["official_field_abs_tol"],
                            "field_sha256": digest(ref / "sol.gf")}})
    if not passed:
        raise ValueError(f"Official field difference {delta:.3e} exceeds tolerance")
    print(f"Official field maximum difference {delta:.3e}", flush=True)
    render_archive(out)
    artifacts = sorted(p for p in out.rglob("*") if p.is_file())
    (out / "SHA256SUMS").write_text(
        "".join(f"{digest(p)}  {p.relative_to(out).as_posix()}\n" for p in artifacts),
        encoding="utf-8", newline="\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--problem", type=Path, default=ROOT / "problem.md")
    parser.add_argument("--output", type=Path, required=True, help="Fresh directory for the complete archive")
    parser.add_argument("--official-source", type=Path, required=True, help="Path to the pinned ex1.cpp")
    parser.add_argument("--msys2-root", type=Path, default=Path(os.environ.get("MSYS2_ROOT", "C:/msys64")))
    parser.add_argument("--work-root", type=Path, help="ASCII staging directory for native compilation")
    args = parser.parse_args()
    if os.name != "nt":
        parser.error("This entry point uses the native Windows MSYS2 UCRT64 package")
    for name in ("problem", "output", "official_source", "msys2_root"):
        setattr(args, name, getattr(args, name).resolve())
    work = (args.work_root or args.msys2_root.parent / "mfem-ex1-work").resolve()
    if not str(work).isascii():
        parser.error("Choose an ASCII --work-root for the native compiler and solver")
    work.mkdir(parents=True, exist_ok=True)
    args.output.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory(prefix="ex1-", dir=work) as directory:
        stage = Path(directory)
        try:
            run(args, stage / "archive", stage / "build")
        finally:
            archive = stage / "archive"
            if archive.is_dir():
                shutil.copytree(archive, args.output, dirs_exist_ok=True)
    print(args.output / "results.json")


if __name__ == "__main__":
    main()
