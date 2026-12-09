import os
import tkinter as tk
from tkinter import ttk, messagebox

import ga_01_ForGUI
import ga_unbounded_ForGUI

try:
    import matplotlib
    matplotlib.use("TkAgg")
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
    HAS_PLOT = True
except ImportError:
    HAS_PLOT = False

FOLDER = os.path.dirname(os.path.abspath(__file__))

# (algorithm, mode) -> function(weights, values, capacity) -> best, value, history, evals
# When the MA files are ready: import them and replace None with their run_ma
ALGORITHMS = {
    ("GA", "0-1"): ga_01_ForGUI.run_ga,
    ("GA", "Unbounded"): ga_unbounded_ForGUI.run_ga,
    ("MA", "0-1"): None,
    ("MA", "Unbounded"): None,
}


def parse_numbers(text):
    # accepts "46 40 42", "[46 40 42]" or "46, 40, 42"
    text = text.replace(",", " ").replace("[", " ").replace("]", " ")
    return [int(x) for x in text.split()]


class App:
    def __init__(self, root):
        self.root = root
        root.title("Knapsack Solver (GA / MA)")
        root.geometry("760x720")
        ttk.Style().theme_use("clam")

        main = ttk.Frame(root, padding=12)
        main.pack(fill="both", expand=True)
        main.columnconfigure(1, weight=1)

        # --- choices
        ttk.Label(main, text="Problem:").grid(row=0, column=0, sticky="w", pady=4)
        self.mode = ttk.Combobox(main, values=["0-1", "Unbounded"], state="readonly", width=15)
        self.mode.current(0)
        self.mode.grid(row=0, column=1, sticky="w")

        ttk.Label(main, text="Algorithm:").grid(row=1, column=0, sticky="w", pady=4)
        self.algo = ttk.Combobox(main, values=["GA", "MA"], state="readonly", width=15)
        self.algo.current(0)
        self.algo.grid(row=1, column=1, sticky="w")

        # --- inputs
        ttk.Label(main, text="Weights:").grid(row=2, column=0, sticky="w", pady=4)
        self.weights_e = ttk.Entry(main)
        self.weights_e.grid(row=2, column=1, sticky="ew")

        ttk.Label(main, text="Values:").grid(row=3, column=0, sticky="w", pady=4)
        self.values_e = ttk.Entry(main)
        self.values_e.grid(row=3, column=1, sticky="ew")

        ttk.Label(main, text="Capacity:").grid(row=4, column=0, sticky="w", pady=4)
        self.cap_e = ttk.Entry(main, width=15)
        self.cap_e.grid(row=4, column=1, sticky="w")

        # --- load from csv
        csv_frame = ttk.Frame(main)
        csv_frame.grid(row=5, column=0, columnspan=2, sticky="w", pady=6)
        ttk.Label(csv_frame, text="Dataset row:").pack(side="left")
        self.row_spin = ttk.Spinbox(csv_frame, from_=0, to=100000, width=7)
        self.row_spin.set(0)
        self.row_spin.pack(side="left", padx=6)
        ttk.Button(csv_frame, text="Load from dataset_Ai.csv", command=self.load_csv).pack(side="left")

        ttk.Button(main, text="Run", command=self.run).grid(row=6, column=0, columnspan=2, pady=8)

        # --- result
        self.result = tk.Text(main, height=9, state="disabled", wrap="word")
        self.result.grid(row=7, column=0, columnspan=2, sticky="ew")

        # --- chart
        if HAS_PLOT:
            self.fig = Figure(figsize=(6, 3), dpi=100)
            self.ax = self.fig.add_subplot(111)
            self.canvas = FigureCanvasTkAgg(self.fig, master=main)
            self.canvas.get_tk_widget().grid(row=8, column=0, columnspan=2, sticky="nsew", pady=8)
            main.rowconfigure(8, weight=1)

    def show(self, text):
        self.result.config(state="normal")
        self.result.delete("1.0", "end")
        self.result.insert("end", text)
        self.result.config(state="disabled")

    def load_csv(self):
        try:
            import pandas as pd
            df = pd.read_csv(os.path.join(FOLDER, "dataset_Ai.csv"))
            row = df.iloc[int(self.row_spin.get())]
            for entry, text in ((self.weights_e, row["Weights"]),
                                (self.values_e, row["Prices"]),
                                (self.cap_e, row["Capacity"])):
                entry.delete(0, "end")
                entry.insert(0, str(text).strip("[] "))
        except Exception as e:
            messagebox.showerror("Error", f"Could not load the dataset:\n{e}")

    def run(self):
        try:
            weights = parse_numbers(self.weights_e.get())
            values = parse_numbers(self.values_e.get())
            capacity = int(self.cap_e.get())
        except ValueError:
            messagebox.showerror("Error", "Weights, values and capacity must be whole numbers.")
            return
        if not weights or len(weights) != len(values):
            messagebox.showerror("Error", "Weights and values must have the same (non-zero) length.")
            return

        func = ALGORITHMS[(self.algo.get(), self.mode.get())]
        if func is None:
            messagebox.showinfo("Not ready", "This algorithm is not added yet.")
            return

        self.show("Running...")
        self.root.update()
        best, value, history, evals = func(weights, values, capacity)
        total_weight = sum(b * w for b, w in zip(best, weights))
        self.show(
            f"{self.algo.get()} - {self.mode.get()}\n"
            f"Best solution: {best}\n"
            f"Total value: {value}\n"
            f"Total weight: {total_weight} / {capacity}\n"
            f"Evaluations: {evals}"
        )
        if HAS_PLOT:
            self.ax.clear()
            self.ax.plot(range(1, len(history) + 1), history)
            self.ax.set_xlabel("Generation")
            self.ax.set_ylabel("Best value")
            self.ax.set_title("Convergence")
            self.fig.tight_layout()
            self.canvas.draw()


if __name__ == "__main__":
    root = tk.Tk()
    App(root)
    root.mainloop()
