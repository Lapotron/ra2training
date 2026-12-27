"""Compare C++ policy latency on one recorded game from a capacity pilot.

python -B bench_wide_policy.py runs/capacity/e7b548f155 runs/economy/0a0364958a/450100001-base/steps.dat

One serial worker rotates the four widths. Wall times include scheduling delays.
Only forward() is timed. Observations, scripted orders and VERA run separately.
"""
import argparse
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from duel import digest, read_steps
import test_ml


WIDTHS = (256, 512, 768, 1536)
PROBE = r"""
#include "model.hpp"
#include <chrono>
#include <iostream>
#include <iomanip>
using Row = std::array<float, Model::feature_count>;
using Clock = std::chrono::steady_clock;

template<int Width>
void measure(const char* weights, const std::vector<Row>& rows, int pass) {
    RecurrentModel<0,13,Width> model;
    model.load(weights); // Every sweep starts with the same zero recurrent state.
    std::vector<long long> latency(rows.size());
    double sum = 0;
    for (size_t i=0; i<rows.size(); ++i) {
        auto start = Clock::now();
        auto y = model.forward(rows[i].data());
        auto end = Clock::now();
        latency[i] = std::chrono::duration_cast<std::chrono::nanoseconds>(end-start).count();
        for (float value : y) sum += value;
    }
    if (!std::isfinite(sum)) throw std::runtime_error("Nonfinite policy result");
    std::cout << pass << ' ' << Width << ' ' << std::setprecision(17) << sum;
    for (auto ns : latency) std::cout << ' ' << ns;
    std::cout << '\n';
}

int main(int argc, char** argv) {
    if (argc != 7) return 1;
    std::ifstream stream(argv[1], std::ios::binary);
    std::vector<Row> rows;
    Row row;
    while (stream.read(reinterpret_cast<char*>(row.data()),sizeof(row))) rows.push_back(row);
    if (rows.empty() || !stream.eof() || stream.gcount()) return 2;
    const int rounds = std::stoi(argv[2]);
    for (int pass=-1; pass<rounds; ++pass)
        for (int offset=0; offset<4; ++offset)
            switch ((pass+offset+4)%4) {
                case 0: measure<256>(argv[3],rows,pass); break;
                case 1: measure<512>(argv[4],rows,pass); break;
                case 2: measure<768>(argv[5],rows,pass); break;
                case 3: measure<1536>(argv[6],rows,pass); break;
            }
}
"""


def benchmark(root, steps, rounds=4):
    if rounds < 4 or rounds % 4:
        raise ValueError("Use a positive multiple of four rounds for balanced ordering")
    metrics = json.loads((root/"metrics.json").read_text(encoding="utf-8"))
    # Accept only the original matched models and one complete training game.
    models = {r["width"]: r for r in metrics["trials"] if r["seed"] == metrics["match_seed"]}
    paths = [root/f"w{width}.bin" for width in WIDTHS]
    for width, path in zip(WIDTHS, paths, strict=True):
        if digest(path) != models[width]["binary"]:
            raise ValueError(f"Binary changed at width {width}")
    sha = digest(steps)
    game, = [g for g in metrics["train"] if g["sha256"] == sha]
    x = read_steps(steps, game["score"])["x"]
    if len(x) != game["steps"]:
        raise ValueError("Trajectory length differs from matched game")
    with TemporaryDirectory() as tmp:
        directory = Path(tmp)
        inputs = directory/"x.bin"
        x.tofile(inputs)
        with patch.object(test_ml, "PROBE", PROBE):
            exe = test_ml.build_probe(directory)
        output = subprocess.check_output([exe, inputs, str(rounds), *paths], text=True)
    samples = {width: {} for width in WIDTHS}
    checks = {}
    for line in output.splitlines():
        rep, width, check, *times = line.split()
        rep, width = int(rep), int(width)
        if len(times) != len(x) or checks.setdefault(width, check) != check or rep in samples[width]:
            raise ValueError("Different predictions or incomplete benchmark")
        samples[width][rep] = np.asarray(times, dtype=float) / 1000
    rows = []
    for width, sweeps in samples.items():
        if set(sweeps) != set(range(-1, rounds)):
            raise ValueError("Missing benchmark pass")
        us = np.stack([sweeps[i] for i in range(rounds)])  # Exclude the warm-up sweep.
        median, p95, p99 = np.percentile(us, [50, 95, 99])
        rows.append(dict(width=width, binary=models[width]["binary"], median_us=median,
                         p95_us=p95, p99_us=p99, max_us=us.max(),
                         sweep_ms=(us.sum(1)/1000).tolist()))
    return dict(source=game, rounds=rounds, warmups=1, serial_workers=1,
                model_header_sha256=digest(test_ml.ROOT/"agent/model.hpp"), rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("steps", type=Path)
    parser.add_argument("--rounds", type=int, default=4)
    args = parser.parse_args()
    print(json.dumps(benchmark(args.root, args.steps, args.rounds), indent=2, allow_nan=False))
