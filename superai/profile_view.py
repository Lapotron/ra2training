"""Read committed campaign timings without launching players or the simulator."""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

from duel import RUNS


def profile(first=26, last=29):
    total = Counter()
    campaign = RUNS / "campaign"
    for i in range(first, last + 1):
        record = campaign / f"v{i:04}.json"
        if not record.exists():
            break
        data = json.loads(record.read_bytes())
        count = data["metrics"].get("episodes", 14)
        if (data["metrics"]["version"] != i or count not in (14, 28, 42)
                or len(data["games"]) != count):
            raise ValueError("Incomplete campaign round")
        for row in data["games"]:
            folder = Path(row["out"]).resolve(strict=True)
            if folder.parent != campaign / "games" or not folder.name.startswith(f"{i:04}-"):
                raise ValueError("Unexpected episode folder")
            profile = json.loads((folder / "match/pipeline-1.json").read_bytes())
            log = (folder / "match/engine/round-1.stderr.log").read_text()
            line, = (s for s in log.splitlines() if s.startswith("veraPipeline "))
            t = dict(re.findall(r"(\w+)=([0-9.]+)", line))
            if (int(t["frames"]) != row["frames_played"] or int(t["views"]) != profile["decisions"]
                    or profile["decisions"] != profile["learnerViews"] or not row.get("transport")):
                raise ValueError("Mixed versions or incomplete timings")
            total["games"] += 1
            total["frames"] += int(t["frames"])
            for name in ("wall", "setup", "advance", "view", "viewWrite", "replyWait", "replayWrite"):
                total[name] += float(t[name + "Ms"]) / 1000
    if not total:
        raise ValueError("No completed rounds")
    return {**total, "shares": {k: v / total["wall"] for k, v in total.items()
                                if k not in ("wall", "games", "frames")}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first", type=int, default=26)
    parser.add_argument("--last", type=int, default=29)
    args = parser.parse_args()
    print(json.dumps(profile(args.first, args.last), indent=2))
