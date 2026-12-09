"""Measure a candidate against the frozen CCCL Philox engine on an RTX A6000."""
import csv
import io
import json
import math
import os
from pathlib import Path
from statistics import mean, median, stdev
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / "profiling"))
import nvopt_prof as prof

WORK = {"1": "local_4", "128": "local_512", "persist-1": "saved_4"}


def run_trial(binary):
    result = subprocess.run([binary], check=True, stdout=subprocess.PIPE, text=True)
    rows = list(csv.DictReader(io.StringIO(result.stdout)))
    ratios = {}
    for code, metric in WORK.items():
        pairs = []
        for mode in ("candidate", "baseline"):
            samples = [float(row["us"]) for row in rows
                       if row["mode"] == mode and row["blocks_per_thread"] == code]
            if len(samples) != 15 or any(not math.isfinite(t) or t <= 0 for t in samples):
                raise ValueError(f"Incomplete timing data for {metric} {mode}")
            pairs.append(median(samples))
        ratios[metric] = pairs[0] / pairs[1]
        prof.note(f"{metric} candidate {pairs[0]:.3f} us, baseline {pairs[1]:.3f} us")
    return ratios


def main():
    cuda = Path(os.environ.get("PHILOX_CUDA_ROOT", "/usr/local/cuda-13.4"))
    cxx = os.environ.get("CXX", "/usr/bin/g++")
    include = "-I" + str(ROOT / "libcudacxx/include")
    build = ROOT / "build/nvopt"
    build.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=build) as folder:
        tmp = Path(folder)
        with prof.scope("Host correctness"):
            for dialect in ("c++17", "c++20"):
                for source in ("state_test.cpp", "boundaries.cpp"):
                    subprocess.run([cxx, "-std=" + dialect, "-O2", "-UNDEBUG", include,
                                    "-I" + str(cuda / "include"), HERE / source, "-o", tmp / "check"], check=True)
                    subprocess.run([tmp / "check"], check=True, stdout=sys.stderr)
        with prof.scope("CUDA compilation"):
            subprocess.run([cuda / "bin/nvcc", "-std=c++20", "-O3", "-DNDEBUG", "-arch=sm_86",
                            "-ccbin", cxx, include, HERE / "probe.cu", "-o", tmp / "probe"], check=True)
        with prof.scope("GPU validation and timing"):
            trials = [run_trial(tmp / "probe") for _ in range(5)]
    metrics = {k + "_ratio": mean(t[k] for t in trials) for k in WORK.values()}
    metrics["local_512_sem"] = stdev(t["local_512"] for t in trials) / math.sqrt(len(trials))
    metrics["correct"] = 1
    for key, value in metrics.items():
        print(f"{key}: {value:.8f}")
    prof.summary(json.dumps(metrics))
    prof.dump()


if __name__ == "__main__":
    main()
