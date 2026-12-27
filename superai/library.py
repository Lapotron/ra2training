"""Filter local qualification replays and open a selected match in the Arena viewer."""

import argparse
import catalog
import tkinter as tk
from tkinter import ttk, messagebox

import replay_viewer
from monitor import ice_games, ice_replay
from showcase import recorded, RUNS

MAPS = {
    "egypt": "Tour of Egypt",
    "patrol": "Dune Patrol",
    "urban": "Urban Rush",
    "ice-cross": "Ice (alternate)",
    "ice-north": "Ice (north)",
    "blood-feud": "Blood Feud",
    "alamo": "The Alamo",
    "ridge": "Deadman's Ridge",
    "dune": "Dune",
    "ice": "Ice",
    "hail-mary": "Hail Mary",
}
ENEMIES = {
    "brutal-france": "Brutal France",
    "brutal-libya": "Brutal Libya",
    "brutal-america": "Brutal America",
    "brutal-iraq": "Brutal Iraq",
    "brutal-yuri": "Brutal Yuri",
    "baseline": "Scripted Iraq",
}
RESULTS = {1: "Win", 0.5: "Draw", 0: "Loss"}


def rows(out):
    data = []
    for r in catalog.records(out):
        data.append(
            (
                r["id"],
                MAPS[r["map"]],
                ENEMIES[r["enemy"]],
                RESULTS[r["score"]],
                "2" if r["swap"] else "1",
                f"{r['frames_played']:,}",
                str(r["seed"]),
                out.name,
            )
        )
    return data


def replay_path(runs, key):
    if key.startswith("v2/"):
        return ice_replay(runs, key[3:])
    return recorded(catalog.folder(runs, key), key)


def ice_rows(out):
    return [
        (
            "v2/" + r["id"],
            MAPS.get(r["map"], r["map"]),
            ENEMIES.get(r["enemy"], r["enemy"]),
            RESULTS[r["score"]],
            f"WP {r['waypoint']}" if r.get("waypoint") is not None else "2" if r["swap"] else "1",
            f"{r['frames_played']:,}",
            str(r["seed"]),
            "V2 " + r["role"],
        )
        for r in ice_games(out)
    ]


class Library:
    def __init__(self, root, out):
        self.out = out
        self.root = root
        self.child = None
        self.data = rows(out / "transfer") + rows(out / "qualification")
        for category in ("tests", "development"):
            folders = sorted((out / "campaign" / category).glob("*"), key=lambda x: x.stat().st_mtime)
            if folders:
                self.data = rows(folders[-1]) + self.data
        self.data = ice_rows(out) + self.data
        root.title("SuperAI   /   Replay library")
        root.geometry("1070x644")
        root.minsize(755, 480)
        bg, panel, ink, muted, accent = "#0c1317", "#172124", "#eceacf", "#b7bbae", "#f4c54a"
        root.configure(bg=bg)
        root.option_add("*Font", "{Segoe UI} 11")
        style = ttk.Style(root)
        style.theme_use("clam")
        style.configure(
            "Treeview",
            font=("Segoe UI", 11),
            rowheight=35,
            background=panel,
            fieldbackground=panel,
            foreground=ink,
            borderwidth=0,
        )
        style.map("Treeview", background=[("selected", "#713226")], foreground=[("selected", "#ffffff")])
        style.configure(
            "Treeview.Heading",
            font=("Segoe UI Semibold", 10),
            padding=(5, 9),
            background="#2f3d42",
            foreground=muted,
            relief="flat",
            borderwidth=0,
        )
        style.map("Treeview.Heading", background=[("active", "#2f3d42")])
        style.configure("TCombobox", padding=5, arrowsize=14)
        style.map(
            "TCombobox",
            fieldbackground=[("readonly", panel)],
            foreground=[("readonly", ink)],
            selectbackground=[("readonly", panel)],
            selectforeground=[("readonly", ink)],
            background=[("readonly", panel)],
            arrowcolor=[("readonly", accent)],
        )
        base = tk.Frame(root, bg=bg)
        base.pack(padx=26, pady=22, fill="both", expand=True)
        tk.Label(
            base,
            text="RA ARENA    /    YURI’S REVENGE    /    IRAQ",
            bg=bg,
            fg=accent,
            font=("Segoe UI Semibold", 10),
        ).pack(anchor="w")
        tk.Label(base, text="REPLAY LIBRARY", bg=bg, fg=ink, font=("Arial", 22, "bold italic")).pack(
            anchor="w"
        )
        filters = tk.Frame(base, bg=bg)
        filters.pack(fill="x", pady=(16, 12))
        self.dropdowns = []
        for title, choices, width in [
            ("All maps", MAPS, 14),
            ("All opponents", ENEMIES, 19),
            ("All results", RESULTS, 12),
        ]:
            values = dict.fromkeys(choices.values())
            values.update(dict.fromkeys(row[1 + len(self.dropdowns)] for row in self.data))
            box = ttk.Combobox(filters, values=[title, *values], state="readonly", width=width)
            box.current(0)
            box.bind("<<ComboboxSelected>>", self.refresh)
            box.pack(side="left", padx=(0, 12))
            self.dropdowns.append(box)
        self.count = tk.Label(filters, bg=bg, fg=muted)
        self.count.pack(side="right")
        bottom = tk.Frame(base, bg=bg)
        bottom.pack(side="bottom", pady=(18, 0), fill="x")
        self.button = tk.Button(
            bottom,
            text="Watch replay",
            command=self.play,
            bg=accent,
            fg=bg,
            activebackground="#ffe899",
            font=("Segoe UI Semibold", 11),
            relief="raised",
            padx=21,
            pady=7,
        )
        self.button.pack(side="right")
        self.message = tk.Label(
            bottom,
            bg=bg,
            fg=muted,
            text="Drag the timeline to seek. Space pauses. Tab switches views. Esc exits.",
        )
        self.message.pack(side="left")
        labels = ["Map", "Opponent", "Result", "Iraq start", "Frames", "Seed", "Run"]
        tree = self.tree = ttk.Treeview(base, columns=labels, show="headings", selectmode="browse")
        for label, width in zip(labels, [128, 175, 85, 95, 95, 116, 140], strict=True):
            tree.heading(label, text=label)
            tree.column(label, width=width, minwidth=70, anchor="center")
        tree.tag_configure("alt", background="#121b1f")
        scroll = ttk.Scrollbar(base, command=tree.yview)
        tree.config(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        tree.pack(expand=True, fill="both")
        tree.bind("<Double-1>", lambda e: self.play() if tree.identify_row(e.y) else None)
        tree.bind("<Return>", self.play)
        self.refresh()

    def refresh(self, event=None):
        t = self.tree
        t.delete(*t.get_children())
        for row in self.data:
            if all(
                box.current() == 0 or box.get() == value
                for box, value in zip(self.dropdowns, row[1:4], strict=True)
            ):
                t.insert(
                    "",
                    "end",
                    iid=row[0],
                    values=row[1:],
                    tags=("alt",) if len(t.get_children()) % 2 else (),
                )
        shown = t.get_children()
        self.count.config(text=f"{len(shown)} of {len(self.data)} verified")
        if shown:
            t.selection_set(shown[0])
            t.focus(shown[0])
        self.button.config(state="normal" if shown and self.child is None else "disabled")

    def play(self, event=None):
        if self.child is not None or not self.tree.selection():
            return
        key = self.tree.selection()[0]
        try:
            self.active = replay_path(self.out, key)
            self.child = replay_viewer.watch(self.active)
        except (OSError, ValueError) as exc:
            messagebox.showerror("Cannot start replay", str(exc), parent=self.root)
            return
        self.button.config(state="disabled")
        self.message.config(text=f"Viewer running    /    {key}")
        self.root.after(500, self.check)

    def check(self):
        code = self.child.poll()
        if code is None:
            self.root.after(500, self.check)
            return
        self.child = None
        self.message.config(text="Select a game and press Enter to watch.")
        if self.tree.selection():
            self.button.config(state="normal")
        if code:
            messagebox.showerror("Viewer exited", "See runtime/replay-viewer.log", parent=self.root)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    root = tk.Tk()
    if args.check:
        root.withdraw()
    app = Library(root, RUNS)
    if args.check:
        root.update_idletasks()
        assert app.data and len(app.tree.get_children()) == len(app.data)
        for index, box in enumerate(app.dropdowns):
            box.current(1)
            app.refresh()
            matching = [r for r in app.data if r[index + 1] == box.get()]
            assert list(app.tree.get_children()) == [r[0] for r in matching]
            box.current(0)
        for r in app.data:
            replay_path(app.out, r[0])
        print("Verified replay paths, filters and digests for", len(app.data), "games.")
        root.destroy()
    else:
        root.mainloop()


if __name__ == "__main__":
    main()
