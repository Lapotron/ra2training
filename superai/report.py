"""Build a self-contained, offline run report, including verified matches only for evaluation."""

import argparse
import base64
from collections import Counter
from hashlib import sha256
from html import escape
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def table(headers, rows):
    line = lambda tag, cols: "<tr>" + "".join(f"<{tag}>{escape(str(v))}</{tag}>" for v in cols) + "</tr>"
    return (
        '<div class="table"><table><thead>'
        + line("th", headers)
        + "</thead><tbody>"
        + "".join(line("td", row) for row in rows)
        + "</tbody></table></div>"
    )


def plot(title, values, *, fixed=None):
    if not values:
        return ""
    low, high = fixed or (min(values), max(values))
    x = lambda i: 42 + i * 439 / max(1, len(values) - 1)
    y = lambda v: 24 + 108 * (high - v) / (high - low or 1)
    points = " ".join(f"{x(i):.1f},{y(v):.1f}" for i, v in enumerate(values))
    dots = "".join(
        f'<circle cx="{x(i)}" cy="{y(v)}" r="3"><title>Update {i + 1} · {v:.4f}</title></circle>'
        for i, v in enumerate(values)
    )
    return f"""<section><h3>{title}</h3><svg viewBox="0 0 500 166" role="img" aria-label="{title}">
    <path d="M42 24H481 M42 78H481 M42 132H481" stroke="#30414b" />
    <text x="0" y="28">{high:.2f}</text><text x="0" y="134">{low:.2f}</text>
    <text x="42" y="158">1</text><text x="224" y="158">Update</text>
    <text x="472" y="158">{len(values)}</text>
    <polyline points="{points}" stroke="#5bdac4" stroke-width="2" fill="none"/>{dots}</svg></section>"""


def evaluation(out):
    s = read(out / "summary.json")
    groups = s["by_opponent"]
    n = s["primary"]["verified"]
    result = {None: "Incomplete or quick check", True: "Passed", False: "Below target"}[s["target_met"]]
    plan = read(out / "plan.json")
    args = plan["candidate"]["args"]
    label = "/".join(Path(args[1]).parts[-2:]) if args[0] == "--model" else "script " + args[1]
    body = f"""<h2>Qualification · {result}</h2>
    <p>Frozen player <strong>{escape(label)}</strong> &nbsp; · &nbsp; {n} verified primary games</p>
    <p>The target requires over 50% outright wins against each Brutal country and over 50% score against the
    frozen script. A draw earns half a point. The 95% intervals resample paired starts.
    Brutal receives a 25% mining bonus. Only the two development maps were used for training.</p>"""
    rows = []
    for name, g in groups.items():
        ci = g["paired_score_ci95"]
        rows.append(
            [
                name,
                g["verified"],
                g["wins"],
                g["draws"],
                g["losses"],
                f"{g['score']:.1%}" if g["score"] is not None else "—",
                f"{ci[0]:.1%} – {ci[1]:.1%}" if ci else "—",
                g["faults"],
            ]
        )
    body += table(["Opponent", "Verified", "W", "D", "L", "Score", "Paired 95% CI", "Faults"], rows)
    records = [read(f) for f in sorted((out / "records").glob("*.json"))]
    games = [r for r in records if r["verified"] and not r["fault"]]
    rows = []
    for m in ("dune", "ice", "hail-mary"):
        row = [m]
        for enemy in groups:
            vals = Counter(r["score"] for r in games if r["map"] == m and r["enemy"] == enemy)
            row.append(f"{vals[1]} / {vals[0.5]} / {vals[0]}")
        rows.append(row)
    body += "<h3>Wins / draws / losses by map</h3>" + table(["Map", *groups], rows)
    native = [r for r in games if r["enemy"].startswith("brutal-")]
    if native:
        body += "<h3>Wins against native Brutal</h3>"
        for m in ("dune", "ice", "hail-mary"):
            scores = [r["score"] for r in native if r["map"] == m]
            if not scores:
                continue
            w = scores.count(1)
            body += f"""<div class="bar"><span>{m.title()}</span>
                <div><b style="width:{w / len(scores):.2%}"></b></div>
                <span>{w} / {len(scores)}</span></div>"""
    for r in games:
        folder = (out / r["folder"]).resolve()
        if not folder.is_relative_to(out.resolve()):
            raise ValueError("Unexpected replay path")
        receipt = folder / "snapshot.json"
        if not receipt.is_file():
            continue
        proof = read(receipt)
        frame = (folder / "snapshot.png").read_bytes()
        if (
            sha256(frame).hexdigest() != proof["png_sha256"]
            or proof["verification"]["final_state_hash"] != int(r["stateHash"], 16)
            or proof["verification"]["final_tick"] != r["frames_played"]
        ):
            raise ValueError("Replay snapshot mismatch")
        body += f"""<details><summary>Verified replay frame · {escape(r["map"].title())} ·
             {escape(r["enemy"])} · {r["frames_played"]:,} frames</summary>
             <p>Replay {escape(r["id"])} in Replays.cmd</p>
             <img alt="Last frame of the verified match" width="100%"
             src="data:image/png;base64,{base64.b64encode(frame).decode()}"></details>"""
        break
    return body


def render(run, test=None, comparison=None, extra=None, additional=()):
    state = read(run / "state.json")
    history = state["history"]
    updates = [s for s in history if s["stage"] == "ppo"]
    sessions = [read(p) for p in run.glob("session-*.json")]
    total = sum(h["episodes"] for h in history)
    steps = sum(h["steps"] for h in history)
    body = f"""<!doctype html><html lang="en"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1">
    <title>SuperAI · Yuri’s Revenge</title>
    <style>
    *{{box-sizing:border-box}}body{{margin:0;background:#101921;color:#e9f1f5;font:16px/1.55 system-ui}}
    main{{max-width:1160px;margin:auto;padding:48px 5%}}h1{{font-size:clamp(30px,5vw,56px);line-height:1.1;margin:14px 0}}
    strong,circle{{color:#5bdac4;fill:#5bdac4}}p,text{{color:#acc1d0;fill:#acc1d0}}text{{font:12px monospace}}
    h2{{margin-top:42px;border-top:1px solid #3a515c;padding-top:20px}}h3{{font-size:16px}}
    .bar{{display:grid;grid-template-columns:95px 1fr 64px;align-items:center;gap:12px;margin:7px 0;font-size:14px}}
    .bar div{{background:#2c4351}}.bar b{{display:block;height:10px;background:#5bdac4}}
    details{{background:#16252f;padding:16px 20px;margin:22px 0}}summary{{cursor:pointer;color:#7ed2c7}}
    .plots{{display:grid;gap:22px;grid-template-columns:repeat(auto-fit,minmax(min(100%,360px),1fr))}}
    section{{background:#16252f;padding:0 20px 14px}}.table{{overflow:auto}}table{{border-collapse:collapse;text-align:right;width:100%;white-space:nowrap;font-variant-numeric:tabular-nums}}
    th,td{{padding:10px 13px;border-bottom:1px solid #293943}}th{{color:#7ed2c7;font-size:14px}}
    th:first-child,td:first-child{{text-align:left}}svg{{display:block;width:100%}}</style><main>
    <strong>RA ARENA &nbsp; / &nbsp; YURI’S REVENGE</strong>
    <h1>SuperAI · {escape(run.name)}</h1>
    <p>{total} training games &nbsp; · &nbsp; {steps:,} strategy decisions &nbsp; · &nbsp; {len(updates)} PPO rounds</p>"""
    if test:
        body += evaluation(test)
    if extra:
        groups = read(extra / "summary.json")["by_opponent"]
        body += "<h3>Additional sparring</h3><p>Separate Dune matches with equal income rules. Each opponent played one pair of starting positions.</p>"
        body += table(
            ["Opponent", "Verified", "Wins", "Draws", "Losses"],
            [
                [name, g["verified"], g["wins"], g["draws"], g["losses"]]
                for name, g in groups.items()
                if name in ("ares", "vanguard")
            ],
        )
    if comparison:
        results = read(comparison / "summary.json")["results"]
        controls = read(comparison / "inputs.json")
        for path in additional:
            trial = read(path / "inputs.json")
            if (
                trial["side"] != controls["side"]
                or trial["cases"] != controls["cases"]
                or trial["policies"]["actor"] != controls["policies"]["actor"]
            ):
                raise ValueError("Development cases or actor differ across comparisons")
            results.update(read(path / "summary.json")["results"])
        body += "<h2>Opening experiment</h2><p>Each player faced the same mirrored Brutal games on Dune and Ice. The refined branch rehearsed the first 18 decisions with fourfold weight on demonstrations that won. These development results are separate from qualification.</p>"
        body += table(
            ["Policy", "Wins", "Draws", "Losses", "Score"],
            [
                [name, r["wins"], r["draws"], r["losses"], f"{r['score']:.1%}"]
                for name, r in results.items()
            ],
        )
    body += """<h2>Training</h2><p>Opponents change during training. Training scores measure the sampled games. 
    Use the fixed benchmark to judge playing strength. The charts exclude imitation learning.</p><div class="plots">"""
    body += plot("Training score", [s["train_score"] for s in updates], fixed=(0, 1))
    body += plot("Value loss", [s["value_loss"] for s in updates])
    body += "</div>"
    body += table(
        ["Version", "Phase", "Games", "Steps", "Score", "Policy loss", "Entropy", "KL", "Update (s)"],
        [
            [
                s["version"],
                s["stage"].upper(),
                s["episodes"],
                s["steps"],
                f"{s['train_score']:.1%}",
                f"{s['policy_loss']:.4f}",
                f"{s['entropy']:.3f}",
                f"{s['approx_kl']:.4f}",
                f"{s['learn_s']:.2f}",
            ]
            for s in history
        ],
    )
    for s in sessions:
        body += f"""<h2>Compute · {escape(s.get("gpu_name", s["device"]))}</h2>
        <p>{s["seconds"] / 60:.1f} minutes &nbsp; · &nbsp; {s["games_h"]:.1f} training games/hour &nbsp; · &nbsp;
        {s["fps"]:.0f} simulated frames/second &nbsp; · &nbsp; {s["learner_fraction"]:.1%} of wall time spent on updates.</p>"""
        if "torch_peak_mib" in s:
            body += f"<p>Peak CUDA tensors used {s['torch_peak_mib']:.1f} MiB. This excludes the driver, allocator reserve and other applications.</p>"
        body += table(
            ["System sample", "Mean", "Peak"],
            [
                [label, f"{s[k]['mean']:.1f}", f"{s[k]['max']:.1f}"]
                for k, label in (("cpu", "CPU %"), ("gpu", "GPU %"), ("vram_mib", "GPU memory (MiB)"))
                if k in s
            ],
        )
        body += "<p>Utilization samples cover the whole machine, including concurrent evaluation. The training budget is dominated by match collection.</p>"
    if (run / "gpu-bench.json").is_file():
        b = read(run / "gpu-bench.json")
        body += f"""<h2>CUDA optimization · {b["speedup"]:.2f}× faster learner updates</h2>
        <p>Both implementations started from the same checkpoint, checked the behavior policy and ran
        {b["epochs"]} epochs on the same {b["games"]} games ({b["decisions"]:,} decisions).
        Each median uses {b["repeats"]} timed runs after warm-up. The largest absolute change between the resulting
        weights was {b["max_weight_delta"]:.2g}. Timings exclude game collection.</p>"""
        body += table(
            ["Implementation", "Median update", "Peak CUDA tensors"],
            [[k.title(), f"{v:.3f} s", f"{b['peak_mib'][k]:.1f} MiB"] for k, v in b["median_s"].items()],
        )
    path = run / "report.html"
    path.write_text(body + "</main></html>", encoding="utf8")
    return path


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    p.add_argument("--test", type=Path)
    p.add_argument("--comparison", type=Path)
    p.add_argument("--extra", type=Path)
    p.add_argument(
        "--additional",
        type=Path,
        action="append",
        default=[],
        help="Further development results on the same cases",
    )
    args = p.parse_args()
    print(render(args.run, args.test, args.comparison, args.extra, args.additional))
