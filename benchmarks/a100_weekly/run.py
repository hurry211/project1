import argparse
from collections import defaultdict
import csv
import ctypes as ct
import itertools
import json
import math
import os
from pathlib import Path
import subprocess
from threading import Event, Thread
from time import perf_counter

import numpy as np

FIXED_COLUMNS = ("method n p dofs repeat mesh_s assembly_s setup_s first_s iterations "
                 "residual reuse_s reuse_iterations reuse_residual l2").split()
AMR_COLUMNS = ("strategy step cells dofs initial_s assembly_s setup_s solve_s iterations "
               "residual l2 recover_error_s estimate_s mesh_s transfer_s").split()
TARGET = 3.2e-5


class ProcessInfo(ct.Structure):
    _fields_ = [("pid", ct.c_uint), ("bytes", ct.c_ulonglong),
                ("gpu_instance", ct.c_uint), ("compute_instance", ct.c_uint)]


class GpuMonitor:
    def __init__(self, uuid):
        self.nvml = ct.CDLL("libnvidia-ml.so.1")
        self.check(self.nvml.nvmlInit_v2())
        self.handle = ct.c_void_p()
        self.check(self.nvml.nvmlDeviceGetHandleByUUID(uuid.encode(), ct.byref(self.handle)))
        self.reader = self.nvml.nvmlDeviceGetComputeRunningProcesses_v3

    @staticmethod
    def check(status):
        if status:
            raise RuntimeError(f"NVML error {status}")

    def sample(self, pid, stop, output):
        try:
            processes = (ProcessInfo * 64)()
            while not stop.is_set():
                count = ct.c_uint(len(processes))
                self.check(self.reader(self.handle, ct.byref(count), processes))
                for process in processes[:count.value]:
                    if process.pid == pid and process.bytes != 2**64 - 1:
                        output.append(process.bytes / 2**20)
                stop.wait(0.01)
        except Exception as exc:
            print(f"NVML sampling failed: {exc}", flush=True)


def trial(command, directory, log, gpu=None):
    start = perf_counter()
    values = []
    with (directory / log).open("w") as stream:
        proc = subprocess.Popen(command, cwd=directory, stdout=stream, stderr=subprocess.STDOUT)
        stop = Event()
        sampler = Thread(target=gpu.sample, args=(proc.pid, stop, values)) if gpu else None
        if sampler:
            sampler.start()
        try:
            code = proc.wait(timeout=600)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
            raise
        finally:
            stop.set()
            if sampler:
                sampler.join()
    elapsed = perf_counter() - start
    if code:
        tail = (directory / log).read_text(errors="replace").splitlines()[-16:]
        raise RuntimeError(f"{log} exited {code}\n" + "\n".join(tail))
    return elapsed, max(values, default=None), proc.pid


def read_rows(path, kind, keys):
    lines = path.read_text().splitlines()
    rows = [dict(zip(keys, row[1:])) for row in csv.reader(lines) if row and row[0] == kind]
    if not rows:
        raise ValueError(f"{path} has no {kind} records")
    return rows


def append_csv(path, rows):
    exists = path.exists()
    with path.open("a", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        if not exists:
            writer.writeheader()
        writer.writerows(rows)


def q2(s):
    return np.stack((2*(s-.5)*(s-1), 4*s*(1-s), 2*s*(s-.5)), axis=-1)


def dq2(s):
    return np.stack((4*s-3, 4-8*s, 4*s-1), axis=-1)


def gaussian(x, y):
    return np.exp(-100*((x-.375)**2 + (y-.375)**2))


def boundary_node(node):
    return node[0] in (0.0, 1.0) or node[1] in (0.0, 1.0)


def verify_amr(path):
    field = np.loadtxt(path, delimiter=",", ndmin=2)
    xmin, ymin, xmax, ymax = field[:, :4].T
    if np.any(field[:, :4] < 0) or np.any(field[:, :4] > 1):
        raise ValueError("invalid AMR cell bounds")
    dx, dy = xmax-xmin, ymax-ymin
    if np.any(dx <= 0) or np.any(dy <= 0) or abs(np.dot(dx, dy)-1) > 1e-13:
        raise ValueError("invalid AMR cell area")
    sample, weights = np.polynomial.legendre.leggauss(12)
    s = (sample + 1)/2
    w = np.outer(weights, weights).ravel()/4
    u = field[:, 4:]
    shape = np.einsum("ja,ib->jiab", q2(s), q2(s)).reshape(len(w), 9)
    gx = np.einsum("ja,ib->jiab", q2(s), dq2(s)).reshape(len(w), 9)
    gy = np.einsum("ja,ib->jiab", dq2(s), q2(s)).reshape(len(w), 9)
    xx, yy = np.meshgrid(s, s)
    x = xmin[:, None] + dx[:, None] * xx.ravel()
    y = ymin[:, None] + dy[:, None] * yy.ravel()
    exact = gaussian(x, y)
    err_sq = (u @ shape.T - exact)**2
    l2 = math.sqrt(np.dot(err_sq @ w, dx*dy))
    rhs = 400*(1-100*((x-.375)**2+(y-.375)**2))*exact
    loads = ((rhs * w) @ shape) * (dx*dy)[:, None]
    kx = gx.T @ (w[:, None] * gx)
    ky = gy.T @ (w[:, None] * gy)
    residuals = (u @ kx.T) * (dy/dx)[:, None] + (u @ ky.T) * (dx/dy)[:, None] - loads

    edges = defaultdict(lambda: [[], []])
    residual, load = defaultdict(float), defaultdict(float)
    boundary_error = 0.0
    for k, coeff in enumerate(u):
        xs = (xmin[k], (xmin[k]+xmax[k])/2, xmax[k])
        ys = (ymin[k], (ymin[k]+ymax[k])/2, ymax[k])
        for j, i in itertools.product(range(3), repeat=2):
            node = (xs[i], ys[j])
            idx = 3*j+i
            if boundary_node(node):
                boundary_error = max(boundary_error, abs(coeff[idx]-gaussian(*node)))
            residual[node] += residuals[k, idx]
            load[node] += loads[k, idx]
        edges[(0, xmin[k])][0].append((ys[0], ys[2], coeff[[0, 3, 6]]))
        edges[(0, xmax[k])][1].append((ys[0], ys[2], coeff[[2, 5, 8]]))
        edges[(1, ymin[k])][0].append((xs[0], xs[2], coeff[[0, 1, 2]]))
        edges[(1, ymax[k])][1].append((xs[0], xs[2], coeff[[6, 7, 8]]))

    trace_error = 0.0
    constrained = {}
    for (axis, fixed), groups in edges.items():
        for group in groups:
            group.sort(key=lambda edge: edge[:2])
            if any(a[1] > b[0] for a, b in zip(group, group[1:])):
                raise ValueError("overlapping same-orientation AMR edges")
        endpoints = sorted({val for group in groups for edge in group for val in edge[:2]})
        if fixed in (0.0, 1.0):
            if sum(b-a for group in groups for a, b, _ in group) != 1.0:
                raise ValueError("AMR boundary coverage differs from unit square")
            continue
        i = j = 0
        for lo, hi in zip(endpoints, endpoints[1:]):
            while i < len(groups[0]) and groups[0][i][1] <= lo:
                i += 1
            while j < len(groups[1]) and groups[1][j][1] <= lo:
                j += 1
            left = groups[0][i] if i < len(groups[0]) and groups[0][i][0] <= lo else None
            right = groups[1][j] if j < len(groups[1]) and groups[1][j][0] <= lo else None
            if left is None and right is None:
                continue
            if left is None or right is None:
                raise ValueError("unmatched AMR interior edge")
            points = np.array([lo, (lo+hi)/2, hi])
            trace_left = q2((points-left[0])/(left[1]-left[0])) @ left[2]
            trace_right = q2((points-right[0])/(right[1]-right[0])) @ right[2]
            trace_error = max(trace_error, max(abs(trace_left-trace_right)))
            short, long = sorted((left, right), key=lambda e: e[1]-e[0])
            if short[:2] != long[:2]:
                masters = (long[0], sum(long[:2])/2, long[1])
                master_nodes = [(fixed, coord) if axis == 0 else (coord, fixed)
                                for coord in masters]
                for pos in (short[0], sum(short[:2])/2, short[1]):
                    if pos not in masters:
                        node = (fixed, pos) if axis == 0 else (pos, fixed)
                        factors = q2(np.array((pos-long[0])/(long[1]-long[0])))
                        constrained[node] = list(zip(master_nodes, factors))

    def scatter(node, value, totals):
        if node in constrained:
            for master, fraction in constrained[node]:
                if fraction:
                    scatter(master, value*fraction, totals)
        elif not boundary_node(node):
            totals[node] += value

    r_true, b_true = defaultdict(float), defaultdict(float)
    for node in residual:
        scatter(node, residual[node], r_true)
        scatter(node, load[node], b_true)
    rel = np.linalg.norm(list(r_true.values())) / np.linalg.norm(list(b_true.values()))
    if not (l2 <= TARGET and boundary_error <= 1e-10 and trace_error <= 1e-10 and rel <= 1e-8):
        raise ValueError(f"independent check failed: {l2=}, {boundary_error=}, {trace_error=}, {rel=}")
    return dict(verified_l2=l2, dirichlet_max=boundary_error, trace_max=trace_error,
                independent_residual=rel, hanging_nodes=len(constrained),
                verified_dofs=len(residual)-len(constrained))


def smoke(exe, output, gpu):
    rows = []
    for order in (2, 4):
        fields = {}
        for backend in ("cpu", "cuda"):
            for method in ("full", "jacobi"):
                label = f"smoke-{backend}-q{order}-{method}"
                field_path = f"{label}.dat"
                trial([exe, "fixed", backend, "4", str(order), method, "0", field_path],
                      output, f"{label}.log", gpu if backend == "cuda" else None)
                fields[(backend, method)] = np.loadtxt(output / field_path)
        ref = fields[("cpu", "full")]
        for (backend, method), state in fields.items():
            relative_difference = np.linalg.norm(state-ref) / np.linalg.norm(ref)
            if relative_difference > 5e-10:
                raise ValueError(f"PA/FA smoke mismatch for Q{order}, {backend} {method}")
            rows.append(dict(p=order, backend=backend, method=method, dofs=len(ref),
                             relative_to_cpu_full=relative_difference))
    append_csv(output / "smoke.csv", rows)


def fixed_campaign(exe, output, monitor, repeats, orders, methods):
    cases = [(p, n) for p, sizes in ((2, (8,16,24)), (4, (8,16,24)), (8, (4,8,12)))
             if p in orders for n in sizes]
    failures = []
    for i, (p, n) in enumerate(cases):
        errors = []
        for method in methods[i % 3:] + methods[:i % 3]:
            name = f"q{p}-n{n}-{method}"
            try:
                elapsed, peak, pid = trial([exe, "fixed", "cuda", str(n), str(p), method,
                                            str(repeats), "-"], output, f"{name}.log", monitor)
                rows = read_rows(output / f"{name}.log", "fixed", FIXED_COLUMNS)
                if len(rows) != repeats+1 or peak is None:
                    raise ValueError(f"{name}: incomplete repetition or memory samples")
                errors.append(float(rows[-1]["l2"]))
                append_csv(output / "fixed.csv", [
                    dict(**row, one_shot_s=float(row["assembly_s"])+float(row["setup_s"]) +
                         float(row["first_s"]), peak_gpu_mib_process=peak,
                         campaign_wall_s=elapsed, pid=pid) for row in rows
                ])
                print(f"fixed {name} passed, peak {peak:.1f} MiB", flush=True)
            except (RuntimeError, ValueError) as exc:
                print(exc, flush=True)
                failures.append(str(exc))
        if len(errors) == 3 and max(errors)-min(errors) > max(1e-10, 1e-5*max(errors)):
            failures.append(f"manufactured errors disagree for Q{p}, n={n}: {errors}")
    if failures:
        (output / "fixed_failures.txt").write_text("\n\n".join(failures))
        raise RuntimeError("some fixed cases failed, see fixed_failures.txt")


def amr_campaign(exe, output, monitor, repeats):
    sequence = "amr-plan.txt"
    trial([exe, "amr", "cpu", "pilot", sequence, "pilot.dat"], output, "amr-pilot.log")
    for repetition in range(repeats+1):
        backends = ["cpu", "cuda"] if repetition % 2 == 0 else ["cuda", "cpu"]
        for strategy in ("local", "uniform"):
            for backend in backends:
                label = f"amr-{strategy}-{backend}-{repetition}"
                field_path = f"{label}.dat"
                elapsed, peak, pid = trial([exe, "amr", backend, strategy, sequence, field_path],
                                           output, f"{label}.log",
                                           monitor if backend == "cuda" else None)
                start = perf_counter()
                checked = verify_amr(output / field_path)
                verification_s = perf_counter()-start
                rows = read_rows(output / f"{label}.log", "amr", AMR_COLUMNS)
                if checked["verified_dofs"] != int(rows[-1]["dofs"]):
                    raise ValueError(f"{label}: independent true DOF count differs from solver")
                if abs(float(rows[-1]["l2"])-checked["verified_l2"]) > 1e-9:
                    raise ValueError(f"{label}: independent error disagrees")
                append_csv(output / "amr_steps.csv", [
                    dict(**row, backend=backend, repeat=repetition) for row in rows
                ])
                append_csv(output / "amr_verified.csv", [
                    dict(strategy=strategy, backend=backend, repeat=repetition, steps=len(rows),
                         final_dofs=rows[-1]["dofs"], process_wall_s=elapsed,
                         verification_s=verification_s, delivery_s=elapsed+verification_s,
                         peak_gpu_mib_process=peak, pid=pid, **checked)
                ])
                print(f"{label} accepted, {rows[-1]['dofs']} DOFs, L2 {checked['verified_l2']:.4e}",
                      flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["smoke", "fixed", "amr"])
    parser.add_argument("--bin", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--orders", type=int, nargs="+", choices=[2, 4, 8], default=[2, 4, 8])
    parser.add_argument("--methods", nargs="+", choices=["jacobi", "lor-amg", "p-mg"],
                        default=["jacobi", "lor-amg", "p-mg"])
    args = parser.parse_args()
    exe = str(args.bin.resolve(strict=True))
    output = args.out.resolve()
    output.mkdir(exist_ok=False)
    uuid = os.environ["CUDA_VISIBLE_DEVICES"]
    gpus = subprocess.check_output(
        ["nvidia-smi", f"--id={uuid}", "--query-gpu=index,uuid,name,compute_cap,memory.total",
         "--format=csv,noheader"], text=True).strip().split(", ")
    if gpus[1] != uuid or "A100" not in gpus[2] or gpus[3] != "8.0":
        raise ValueError(f"expected one A100 UUID, got {gpus}")
    monitor = GpuMonitor(uuid)
    with (output / "gpu_process_utilization.log").open("w") as log:
        utilization = subprocess.Popen(["nvidia-smi", "pmon", "-i", gpus[0], "-s", "um", "-d", "1"],
                                       stdout=log, stderr=subprocess.STDOUT)
        try:
            if args.stage == "smoke":
                smoke(exe, output, monitor)
            elif args.stage == "fixed":
                fixed_campaign(exe, output, monitor, args.repeats, args.orders, args.methods)
            else:
                amr_campaign(exe, output, monitor, args.repeats)
        finally:
            utilization.terminate()
            utilization.wait()
    (output / "gpu.json").write_text(json.dumps(gpus) + "\n")


if __name__ == "__main__":
    main()
