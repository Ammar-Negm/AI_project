"""
Knapsack Solver - GA vs MA  (0-1 and Unbounded)
Uses the same algorithms, parameters and metrics as the two notebooks
(MA & GA bounded solution / MA & GA unbounded solution).

Files needed in the same folder as this file:
    algos_01.py, algos_unbounded.py
and the dataset csv files either next to it or inside a "data" folder.
"""
import os
import queue
import threading
import tkinter as tk
from tkinter import ttk, messagebox

import numpy as np
import pandas as pd

import algos_01
import algos_unbounded

try:
    import matplotlib
    matplotlib.use("TkAgg")
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
    HAS_PLOT = True
except ImportError:
    HAS_PLOT = False

FOLDER = os.path.dirname(os.path.abspath(__file__))
SEARCH_FOLDERS = [os.path.join(FOLDER, "data"), FOLDER,
                  os.path.join(FOLDER, "..", "data"), os.path.join(FOLDER, "..", "..", "data")]

MODES = {"0-1 knapsack": algos_01, "Unbounded knapsack": algos_unbounded}
MODE_TAG = {"0-1 knapsack": "(bounded)", "Unbounded knapsack": "(unbounded)"}

C_GA, C_MA = "#4C72B0", "#DD8452"          # same colours as the notebooks
BG = "#f4f6fa"
ACCENT = "#2f5597"


# ---------------------------------------------------------------- data helpers
def parse_numbers(text):
    """'[46 40 42]', '46 40 42' or '46, 40, 42'  ->  [46, 40, 42]"""
    text = str(text).replace(",", " ").replace("[", " ").replace("]", " ")
    return [int(x) for x in text.split()]


def find_datasets(mode):
    """csv files (in the search folders) that have Weights / Prices / Capacity columns."""
    found = {}
    tag = MODE_TAG[mode]
    other = MODE_TAG["Unbounded knapsack" if mode == "0-1 knapsack" else "0-1 knapsack"]
    for folder in SEARCH_FOLDERS:
        if not os.path.isdir(folder):
            continue
        for name in sorted(os.listdir(folder)):
            if not name.lower().endswith(".csv") or name in found or other in name:
                continue
            path = os.path.join(folder, name)
            try:
                cols = set(pd.read_csv(path, nrows=0).columns)
            except Exception:
                continue
            if {"Weights", "Prices", "Capacity"} <= cols:
                found[name] = path
    return found


class App:
    def __init__(self, root):
        self.root = root
        root.title("Knapsack Solver - GA vs MA")
        root.geometry("1100x760")
        root.minsize(980, 680)
        root.configure(bg=BG)
        self.setup_style()

        self.df = None
        self.datasets = {}
        self.queue = queue.Queue()
        self.running = False
        self.last = None            # last results (for the plots)

        self.build_left()
        self.build_right()
        self.mode_changed()

    # ------------------------------------------------------------- style
    def setup_style(self):
        s = ttk.Style()
        s.theme_use("clam")
        s.configure(".", background=BG, font=("Segoe UI", 10))
        s.configure("TLabel", background=BG)
        s.configure("TFrame", background=BG)
        s.configure("Card.TLabelframe", background=BG, bordercolor="#c9d1e0")
        s.configure("Card.TLabelframe.Label", background=BG, foreground=ACCENT,
                    font=("Segoe UI", 10, "bold"))
        s.configure("Title.TLabel", font=("Segoe UI", 16, "bold"), foreground=ACCENT)
        s.configure("Sub.TLabel", foreground="#555555")
        s.configure("Run.TButton", font=("Segoe UI", 11, "bold"), foreground="white",
                    background=ACCENT, padding=8)
        s.map("Run.TButton", background=[("active", "#1f3f73"), ("disabled", "#9aa8c4")])
        s.configure("Treeview", rowheight=26, font=("Segoe UI", 10))
        s.configure("Treeview.Heading", font=("Segoe UI", 10, "bold"))
        s.configure("TNotebook.Tab", padding=(14, 6), font=("Segoe UI", 10))

    # ------------------------------------------------------------- left panel
    def build_left(self):
        left = ttk.Frame(self.root, padding=(14, 12, 6, 12))
        left.pack(side="left", fill="y")

        ttk.Label(left, text="Knapsack Solver", style="Title.TLabel").pack(anchor="w")
        ttk.Label(left, text="Genetic vs Memetic Algorithm", style="Sub.TLabel").pack(anchor="w", pady=(0, 10))

        # --- problem
        box = ttk.LabelFrame(left, text="1. Problem", style="Card.TLabelframe", padding=10)
        box.pack(fill="x", pady=4)
        ttk.Label(box, text="Variant").grid(row=0, column=0, sticky="w")
        self.mode = ttk.Combobox(box, values=list(MODES), state="readonly", width=24)
        self.mode.current(0)
        self.mode.grid(row=0, column=1, sticky="w", pady=3)
        self.mode.bind("<<ComboboxSelected>>", lambda e: self.mode_changed())

        ttk.Label(box, text="Dataset").grid(row=1, column=0, sticky="w")
        self.dataset = ttk.Combobox(box, state="readonly", width=24)
        self.dataset.grid(row=1, column=1, sticky="w", pady=3)
        self.dataset.bind("<<ComboboxSelected>>", lambda e: self.dataset_changed())

        ttk.Label(box, text="Instance (row)").grid(row=2, column=0, sticky="w")
        row_frame = ttk.Frame(box)
        row_frame.grid(row=2, column=1, sticky="w", pady=3)
        self.row_spin = ttk.Spinbox(row_frame, from_=0, to=0, width=7)
        self.row_spin.set(0)
        self.row_spin.pack(side="left")
        ttk.Button(row_frame, text="Load", command=self.load_instance).pack(side="left", padx=6)
        self.count_label = ttk.Label(row_frame, text="", style="Sub.TLabel")
        self.count_label.pack(side="left")

        # --- instance
        box = ttk.LabelFrame(left, text="2. Instance (you can also type your own)",
                             style="Card.TLabelframe", padding=10)
        box.pack(fill="x", pady=4)
        ttk.Label(box, text="Weights").grid(row=0, column=0, sticky="w")
        self.weights_e = ttk.Entry(box, width=30)
        self.weights_e.grid(row=0, column=1, pady=3)
        ttk.Label(box, text="Values").grid(row=1, column=0, sticky="w")
        self.values_e = ttk.Entry(box, width=30)
        self.values_e.grid(row=1, column=1, pady=3)
        ttk.Label(box, text="Capacity").grid(row=2, column=0, sticky="w")
        self.cap_e = ttk.Entry(box, width=12)
        self.cap_e.grid(row=2, column=1, sticky="w", pady=3)
        self.info_label = ttk.Label(box, text="", style="Sub.TLabel")
        self.info_label.grid(row=3, column=0, columnspan=2, sticky="w")

        # --- run settings
        box = ttk.LabelFrame(left, text="3. Run", style="Card.TLabelframe", padding=10)
        box.pack(fill="x", pady=4)
        ttk.Label(box, text="Algorithm").grid(row=0, column=0, sticky="w")
        self.algo = ttk.Combobox(box, values=["Compare GA vs MA", "GA only", "MA only"],
                                 state="readonly", width=24)
        self.algo.current(0)
        self.algo.grid(row=0, column=1, sticky="w", pady=3)
        ttk.Label(box, text="Runs").grid(row=1, column=0, sticky="w")
        self.runs = ttk.Spinbox(box, from_=1, to=50, width=7)
        self.runs.set(5)
        self.runs.grid(row=1, column=1, sticky="w", pady=3)
        ttk.Label(box, text="Seed").grid(row=2, column=0, sticky="w")
        self.seed = ttk.Entry(box, width=9)
        self.seed.insert(0, "42")
        self.seed.grid(row=2, column=1, sticky="w", pady=3)
        self.use_dp = tk.BooleanVar(value=True)
        ttk.Checkbutton(box, text="Compute exact optimum (DP) for the gap",
                        variable=self.use_dp).grid(row=3, column=0, columnspan=2, sticky="w")

        self.run_btn = ttk.Button(left, text="Run", style="Run.TButton", command=self.run)
        self.run_btn.pack(fill="x", pady=(10, 4))
        self.progress = ttk.Progressbar(left, mode="determinate")
        self.progress.pack(fill="x")
        self.status = ttk.Label(left, text="Ready", style="Sub.TLabel", wraplength=330)
        self.status.pack(anchor="w", pady=4)

    # ------------------------------------------------------------- right panel
    def build_right(self):
        right = ttk.Frame(self.root, padding=(6, 12, 14, 12))
        right.pack(side="left", fill="both", expand=True)
        self.tabs = ttk.Notebook(right)
        self.tabs.pack(fill="both", expand=True)

        # results table
        t1 = ttk.Frame(self.tabs, padding=8)
        self.tabs.add(t1, text="Results")
        cols = ("Algorithm", "Avg value", "Best value", "Worst value", "Weight / Cap",
                "Gap %", "Optimum hit", "Avg time (s)")
        self.table = ttk.Treeview(t1, columns=cols, show="headings", height=5)
        for c in cols:
            self.table.heading(c, text=c)
            self.table.column(c, width=105, anchor="center")
        self.table.pack(fill="x")
        ttk.Label(t1, text="Gap % = (optimum - average value) / optimum x 100   "
                           "(same definition as the notebooks)", style="Sub.TLabel").pack(anchor="w", pady=4)
        self.summary = tk.Text(t1, height=14, wrap="word", relief="flat", bg="white",
                               font=("Consolas", 10), state="disabled")
        self.summary.pack(fill="both", expand=True, pady=(4, 0))

        # plots
        self.fig_conv = self.make_plot_tab("Convergence")
        self.fig_comp = self.make_plot_tab("Comparison")

        # details
        t4 = ttk.Frame(self.tabs, padding=8)
        self.tabs.add(t4, text="Solutions")
        self.details = tk.Text(t4, wrap="word", relief="flat", bg="white",
                               font=("Consolas", 10), state="disabled")
        self.details.pack(fill="both", expand=True)

    def make_plot_tab(self, title):
        frame = ttk.Frame(self.tabs, padding=4)
        self.tabs.add(frame, text=title)
        if not HAS_PLOT:
            ttk.Label(frame, text="matplotlib is not installed (pip install matplotlib)").pack(pady=30)
            return None
        fig = Figure(figsize=(7, 5), dpi=100)
        canvas = FigureCanvasTkAgg(fig, master=frame)
        canvas.get_tk_widget().pack(fill="both", expand=True)
        fig.canvas_ref = canvas
        return fig

    # ------------------------------------------------------------- data loading
    def mode_changed(self):
        self.datasets = find_datasets(self.mode.get())
        names = list(self.datasets)
        self.dataset["values"] = names
        if names:
            self.dataset.current(0)
            self.dataset_changed()
        else:
            self.dataset.set("")
            self.df = None
            self.count_label.config(text="no csv found")
            self.status.config(text="No dataset found. Put the csv files in a 'data' folder "
                                    "next to gui.py, or type an instance by hand.")

    def dataset_changed(self):
        path = self.datasets.get(self.dataset.get())
        try:
            self.df = pd.read_csv(path)
        except Exception as e:
            messagebox.showerror("Error", f"Could not read the dataset:\n{e}")
            return
        self.row_spin.config(to=max(len(self.df) - 1, 0))
        self.row_spin.set(0)
        self.count_label.config(text=f"{len(self.df)} instances")
        self.load_instance()

    def load_instance(self):
        if self.df is None:
            return
        try:
            row = self.df.iloc[int(self.row_spin.get())]
        except (ValueError, IndexError):
            messagebox.showerror("Error", "Instance number is out of range.")
            return
        for entry, text in ((self.weights_e, row["Weights"]), (self.values_e, row["Prices"]),
                            (self.cap_e, row["Capacity"])):
            entry.delete(0, "end")
            entry.insert(0, str(text).strip("[] "))
        self.info_label.config(text=f"{len(parse_numbers(row['Weights']))} items")

    # ------------------------------------------------------------- running
    def read_inputs(self):
        try:
            weights = parse_numbers(self.weights_e.get())
            values = parse_numbers(self.values_e.get())
            capacity = int(self.cap_e.get())
            runs = int(self.runs.get())
            seed = int(self.seed.get())
        except ValueError:
            raise ValueError("Weights, values, capacity, runs and seed must be whole numbers.")
        if not weights or len(weights) != len(values):
            raise ValueError("Weights and values must have the same (non-zero) length.")
        if min(weights) <= 0 or min(values) <= 0:
            raise ValueError("Weights and values must be positive.")
        if capacity <= 0:
            raise ValueError("Capacity must be positive.")
        if not 1 <= runs <= 50:
            raise ValueError("Runs must be between 1 and 50.")
        if len(weights) < 2:
            raise ValueError("Use at least 2 items.")
        return weights, values, capacity, runs, seed

    def run(self):
        if self.running:
            return
        try:
            weights, values, capacity, runs, seed = self.read_inputs()
        except ValueError as e:
            messagebox.showerror("Input error", str(e))
            return
        module = MODES[self.mode.get()]
        choice = self.algo.get()
        names = ["GA", "MA"] if choice.startswith("Compare") else [choice[:2]]
        self.running = True
        self.run_btn.config(state="disabled")
        self.progress.config(maximum=runs * len(names), value=0)
        self.status.config(text="Running ...")
        args = (module, weights, values, capacity, runs, seed, names, self.use_dp.get())
        threading.Thread(target=self.worker, args=args, daemon=True).start()
        self.root.after(100, self.poll)

    def worker(self, module, weights, values, capacity, runs, seed, names, use_dp):
        """Runs in a background thread so the window never freezes."""
        try:
            out = {"names": names, "runs": {n: [] for n in names}, "capacity": capacity,
                   "optimum": None, "dp_time": None, "mode": self.mode.get(),
                   "n_items": len(weights)}
            if use_dp and capacity <= 300000:
                out["optimum"], out["dp_time"] = module.dp_optimum(weights, values, capacity)
            done = 0
            for r in range(runs):
                for name in names:
                    fn = module.run_ga if name == "GA" else module.run_ma
                    out["runs"][name].append(fn(weights, values, capacity, seed=seed + r))
                    done += 1
                    self.queue.put(("progress", done, f"{name}: run {r + 1}/{runs}"))
            self.queue.put(("done", out))
        except Exception as e:
            self.queue.put(("error", repr(e)))

    def poll(self):
        try:
            while True:
                msg = self.queue.get_nowait()
                if msg[0] == "progress":
                    self.progress.config(value=msg[1])
                    self.status.config(text="Running ... " + msg[2])
                elif msg[0] == "done":
                    self.finish(msg[1])
                    return
                else:
                    self.running = False
                    self.run_btn.config(state="normal")
                    self.status.config(text="Error while running.")
                    messagebox.showerror("Error", msg[1])
                    return
        except queue.Empty:
            pass
        self.root.after(100, self.poll)

    # ------------------------------------------------------------- show results
    def finish(self, out):
        self.running = False
        self.run_btn.config(state="normal")
        self.last = out
        opt = out["optimum"]
        cap = out["capacity"]
        stats = {}
        for name in out["names"]:
            rs = out["runs"][name]
            vals = [r["value"] for r in rs]
            stats[name] = {
                "avg": float(np.mean(vals)), "best": max(vals), "worst": min(vals),
                "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                "weight": rs[int(np.argmax(vals))]["weight"],
                "time": float(np.mean([r["time"] for r in rs])),
                "hit": sum(1 for v in vals if opt is not None and v == opt),
                "gap": None if not opt else (opt - float(np.mean(vals))) / opt * 100,
            }
        self.stats = stats

        self.table.delete(*self.table.get_children())
        for name, s in stats.items():
            self.table.insert("", "end", values=(
                name, f"{s['avg']:.2f}", s["best"], s["worst"], f"{s['weight']} / {cap}",
                "-" if s["gap"] is None else f"{s['gap']:.3f}",
                "-" if opt is None else f"{s['hit']} / {len(out['runs'][name])}",
                f"{s['time']:.4f}"))
        if opt is not None:
            self.table.insert("", "end", values=("DP (exact)", opt, opt, opt, "-", "0.000", "-",
                                                 f"{out['dp_time']:.4f}"))

        self.write(self.summary, self.make_summary(out, stats))
        self.write(self.details, self.make_details(out))
        self.draw_convergence(out)
        self.draw_comparison(out, stats)
        self.tabs.select(0)
        self.status.config(text="Done.")
        self.progress.config(value=self.progress["maximum"])

    def make_summary(self, out, stats):
        lines = [f"{out['mode']}  -  {out['n_items']} items, capacity {out['capacity']}, "
                 f"{len(next(iter(out['runs'].values())))} run(s) per algorithm", ""]
        opt = out["optimum"]
        if opt is not None:
            lines.append(f"Exact optimum (DP): {opt}")
        if len(stats) == 2:
            ga, ma = stats["GA"], stats["MA"]
            lines += ["",
                      f"Average value  : GA {ga['avg']:.2f}   MA {ma['avg']:.2f}",
                      f"Std over runs  : GA {ga['std']:.2f}   MA {ma['std']:.2f}",
                      f"Average time   : GA {ga['time']:.4f} s   MA {ma['time']:.4f} s"
                      + (f"   (MA is {ma['time'] / ga['time']:.1f}x slower)" if ga["time"] > 0 else "")]
            if ga["gap"] is not None:
                lines.append(f"Gap to optimum : GA {ga['gap']:.3f} %   MA {ma['gap']:.3f} %")
            if ma["avg"] > ga["avg"]:
                lines += ["", "-> MA found better solutions on average."]
            elif ga["avg"] > ma["avg"]:
                lines += ["", "-> GA found better solutions on average."]
            else:
                lines += ["", "-> Both algorithms have the same average value."]
            lines.append("   (with only a few runs this can change; the report uses many instances)")
        return "\n".join(lines)

    def make_details(self, out):
        lines = []
        for name in out["names"]:
            rs = out["runs"][name]
            best = max(rs, key=lambda r: r["value"])
            lines += [f"=== {name}: best run ===",
                      f"value  : {best['value']}",
                      f"weight : {best['weight']} / {out['capacity']}",
                      f"solution: {best['solution']}", ""]
            lines.append(f"values of all runs: {[r['value'] for r in rs]}")
            lines.append("")
        return "\n".join(lines)

    @staticmethod
    def write(widget, text):
        widget.config(state="normal")
        widget.delete("1.0", "end")
        widget.insert("end", text)
        widget.config(state="disabled")

    # ------------------------------------------------------------- plots
    def draw_convergence(self, out):
        fig = self.fig_conv
        if fig is None:
            return
        fig.clear()
        ax = fig.add_subplot(111)
        opt = out["optimum"]
        for name in out["names"]:
            hist = np.array([r["history"] for r in out["runs"][name]], dtype=float)
            color = C_GA if name == "GA" else C_MA
            if opt:
                curve = (opt - hist) / opt * 100              # gap of the best-so-far solution
                ylabel = "Gap to optimum (%)  [symlog scale]"
            else:
                curve = hist
                ylabel = "Best value so far"
            x = np.arange(curve.shape[1])
            ax.plot(x, curve.mean(axis=0), label=f"{name} (mean of {len(hist)} runs)",
                    color=color, linewidth=2)
            if len(hist) > 1:
                ax.fill_between(x, np.percentile(curve, 25, axis=0), np.percentile(curve, 75, axis=0),
                                color=color, alpha=0.2)
        if opt:
            ax.set_yscale("symlog", linthresh=0.01)
        ax.set_xlabel("Generation (0 = initial population)")
        ax.set_ylabel(ylabel)
        ax.set_title("Convergence: GA vs MA" if len(out["names"]) == 2 else "Convergence")
        ax.grid(alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.canvas_ref.draw()

    def draw_comparison(self, out, stats):
        fig = self.fig_comp
        if fig is None:
            return
        fig.clear()
        names = out["names"]
        colors = [C_GA if n == "GA" else C_MA for n in names]
        opt = out["optimum"]
        panels = [("Average value", [stats[n]["avg"] for n in names], "{:.1f}"),
                  ("Average time (s)", [stats[n]["time"] for n in names], "{:.3f}")]
        if opt:
            panels.insert(1, ("Gap to optimum (%)", [stats[n]["gap"] for n in names], "{:.2f}"))
        for k, (title, vals, fmt) in enumerate(panels, start=1):
            ax = fig.add_subplot(1, len(panels), k)
            bars = ax.bar(names, vals, color=colors)
            ax.set_title(title, fontsize=10)
            ax.grid(axis="y", alpha=0.3)
            top = max(vals) if max(vals) > 0 else 1
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, b.get_height() + top * 0.02,
                        fmt.format(v), ha="center", fontsize=9)
            ax.set_ylim(0, top * 1.15)
            if k == 1 and opt:
                ax.axhline(opt, color="black", linestyle="--", linewidth=1)
                ax.text(0.5, opt, " optimum", transform=ax.get_yaxis_transform(), fontsize=8, va="bottom")
                ax.set_ylim(0, max(top, opt) * 1.15)
        fig.tight_layout()
        fig.canvas_ref.draw()


if __name__ == "__main__":
    root = tk.Tk()
    App(root)
    root.mainloop()
