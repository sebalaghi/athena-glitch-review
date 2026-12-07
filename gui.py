"""Desktop review tool for Athena projects. Launch with python gui.py."""
import importlib.util
import sys
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

DEPENDENCIES = {"numpy": "numpy", "scipy": "scipy", "sklearn": "scikit-learn",
                "matplotlib": "matplotlib", "larch": "xraylarch"}
missing = [package for module, package in DEPENDENCIES.items()
           if importlib.util.find_spec(module) is None]
if missing:
    sys.exit("Missing packages: " + ", ".join(missing) + "\nRun: python -m pip install -r requirements.txt")

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure
from athena_deglitch import candidates, exafs, read_project, repair, write_project
from cae import load_model, masked_repair


class ReviewApp:
    def __init__(self, root):
        self.root = root
        self.path = None
        self.root.title("Athena Glitch Review")
        self.root.geometry("1130x730")
        self.edge = tk.StringVar()
        self.method = tk.StringVar(value="PCHIP")
        self.model_name = tk.StringVar(value="No model loaded")
        self.model = None
        self.status = tk.StringVar(value="Open an Athena .prj project.")
        top = ttk.Frame(root, padding=8)
        top.pack(fill="x")
        ttk.Button(top, text="Open project", command=self.open_project).pack(side="left")
        ttk.Label(top, text="Comparison E₀ (eV)").pack(side="left", padx=(16, 5))
        ttk.Entry(top, width=9, textvariable=self.edge).pack(side="left")
        ttk.Button(top, text="Find recurring candidates", command=self.detect).pack(side="left", padx=8)
        ttk.Button(top, text="Export corrected PRJ", command=self.export).pack(side="right")
        body = ttk.Panedwindow(root, orient="horizontal")
        body.pack(fill="both", expand=True)
        sidebar = ttk.Frame(body, padding=8, width=310)
        graph = ttk.Frame(body)
        body.add(sidebar, weight=0)
        body.add(graph, weight=1)
        ttk.Label(sidebar, text="Spectrum").pack(anchor="w")
        self.groups = ttk.Combobox(sidebar, width=37, state="readonly")
        self.groups.pack(fill="x", pady=(3, 10))
        self.groups.bind("<<ComboboxSelected>>", self.select)
        ttk.Label(sidebar, text="Candidates (raw eV, number of scans)").pack(anchor="w")
        self.hits = tk.Listbox(sidebar, height=8, exportselection=False)
        self.hits.pack(fill="x", pady=4)
        self.hits.bind("<Double-1>", self.add_candidate)
        ttk.Button(sidebar, text="Add selected candidate window", command=self.add_candidate).pack(fill="x")
        ttk.Label(sidebar, text="Repair intervals for this spectrum\nRaw eV, two bounds per line").pack(anchor="w", pady=(12, 4))
        self.bounds = tk.Text(sidebar, width=34, height=9)
        self.bounds.pack(fill="x")
        ttk.Button(sidebar, text="Apply intervals and preview", command=self.apply).pack(fill="x", pady=6)
        options = ttk.Frame(sidebar)
        options.pack(fill="x", pady=(6, 0))
        ttk.Button(options, text="Load local CAE weights", command=self.choose_model).grid(row=0, column=0, sticky="w")
        ttk.Label(options, textvariable=self.model_name, wraplength=250).grid(row=1, column=0, columnspan=2, sticky="w")
        ttk.Label(options, text="Export method").grid(row=2, column=0, sticky="w")
        ttk.Combobox(options, width=12, state="readonly", textvariable=self.method,
                     values=("PCHIP", "Masked CAE")).grid(row=2, column=1, padx=8, pady=3)
        self.figure = Figure(figsize=(7, 6), layout="constrained")
        self.canvas = FigureCanvasTkAgg(self.figure, master=graph)
        NavigationToolbar2Tk(self.canvas, graph)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        ttk.Label(root, textvariable=self.status, padding=8, wraplength=1060).pack(fill="x")

    def fail(self, exc):
        messagebox.showerror("Athena Glitch Review", str(exc), parent=self.root)

    def open_project(self):
        path = filedialog.askopenfilename(filetypes=[("Athena project", "*.prj")])
        if not path:
            return
        try:
            source, spectra = read_project(path)
            edge = next((s.settings.get("bkg_e0") for s in spectra if "foil" in s.label.lower()),
                        spectra[0].settings.get("bkg_e0"))
            self.path, self.source, self.spectra = Path(path), source, spectra
            self.edge.set(edge or "")
            self.method.set("PCHIP")
            self.model = None
            self.model_name.set("No model loaded")
            self.intervals = [[] for _ in spectra]
            self.groups.configure(values=[s.label for s in spectra])
            self.groups.current(0)
            self.hits.delete(0, "end")
            self.select()
        except (ValueError, OSError) as exc:
            self.fail(exc)

    def select(self, event=None):
        index = self.groups.current()
        self.bounds.delete("1.0", "end")
        self.bounds.insert("1.0", "\n".join(f"{lo:g} {hi:g}" for lo, hi in self.intervals[index]))
        self.preview()

    def detect(self):
        if not self.path:
            return
        try:
            edge = float(self.edge.get())
            self.recurrence = candidates(self.spectra, edge)
            self.hits.delete(0, "end")
            for energy, count in self.recurrence:
                self.hits.insert("end", f"{energy:.3f} eV   ({count} scans)")
            self.status.set(f"{len(self.recurrence)} candidates. Review each against the original spectrum.")
        except ValueError as exc:
            self.fail(exc)

    def add_candidate(self, event=None):
        selected = self.hits.curselection()
        if selected:
            center, _ = self.recurrence[selected[0]]
            self.bounds.insert("end", f"\n{center-1.8:.3f} {center+1.8:.3f}\n")

    def commit_intervals(self):
        index = self.groups.current()
        intervals = []
        for line in self.bounds.get("1.0", "end").splitlines():
            if line.strip():
                lo, hi = map(float, line.split())
                if not lo < hi:
                    raise ValueError("Each row needs increasing energy bounds.")
                intervals.append((lo, hi))
        repair(self.spectra[index], intervals)
        self.intervals[index] = intervals

    def apply(self):
        if self.path:
            try:
                self.commit_intervals()
                self.preview()
            except ValueError as exc:
                self.fail(exc)

    def choose_model(self):
        if not self.path:
            self.status.set("Open a project before selecting compatible local weights.")
            return
        path = filedialog.askopenfilename(filetypes=[("Local CAE weights", "*.npz")])
        if not path:
            return
        try:
            self.model = load_model(path)
            self.model_name.set(Path(path).name)
            self.apply()
        except (ValueError, OSError, KeyError) as exc:
            self.fail(exc)

    def preview(self):
        index = self.groups.current()
        s = self.spectra[index]
        mu, mask = repair(s, self.intervals[index])
        self.figure.clear()
        ax, ak = self.figure.subplots(2, 1)
        x = s.energy
        traces = [("Original", s.mu, "#b44838"), ("PCHIP", mu, "#23816f")]
        note = ""
        if self.model is not None and mask.any():
            try:
                result = masked_repair(s, mask, self.model)
                traces.append(("Masked CAE", result, "#496bb1"))
            except (ValueError, OSError, KeyError) as exc:
                note = f" CAE preview: {exc}"
        for label, values, color in traces:
            ax.plot(x, values, label=label, color=color, lw=1)
            if label != "Original":
                ax.scatter(x[mask], values[mask], s=14, color=color)
        for lo, hi in self.intervals[index]:
            ax.axvspan(lo, hi, color="#e7ae4c", alpha=.25)
        ax.set(xlabel="Raw energy (eV)", ylabel="μ(E)", title=s.label)
        ax.legend()
        try:
            edge = float(self.edge.get())
            k, chi, step = exafs(s, s.mu, edge)
            ak.plot(k, k*k*chi, color=traces[0][2], label="Original")
            if mask.any():
                for label, values, color in traces[1:]:
                    k2, chi2, _ = exafs(s, values, edge, step)
                    ak.plot(k2, k2*k2*chi2, color=color, lw=1, label=label)
            ak.legend()
            ak.set(xlabel="k (Å⁻¹)", ylabel="k²χ(k) (Å⁻²)", title=f"AUTOBK, E₀ = {edge:g} eV")
        except Exception as exc:
            ak.text(.02, .5, f"k-space preview unavailable: {exc}", transform=ak.transAxes, wrap=True)
        self.canvas.draw_idle()
        self.status.set(f"{mask.sum()} points selected in {s.label}. Review energy and k before exporting.{note}")

    def export(self):
        if not self.path:
            return
        try:
            self.commit_intervals()
            if self.method.get() == "Masked CAE" and self.model is None:
                raise ValueError("Load compatible local weights before exporting Masked CAE.")
            edits = []
            for spectrum, intervals in zip(self.spectra, self.intervals, strict=True):
                mu, mask = repair(spectrum, intervals)
                if self.method.get() == "Masked CAE" and mask.any():
                    try:
                        mu = masked_repair(spectrum, mask, self.model)
                    except (ValueError, OSError, KeyError) as exc:
                        raise ValueError(f"{spectrum.label}: {exc}") from exc
                edits.append((mu, mask))
            suffix = "cae" if self.method.get() == "Masked CAE" else "pchip"
            filename = filedialog.asksaveasfilename(defaultextension=".prj",
                         initialfile=f"{self.path.stem}_{suffix}.prj",
                         filetypes=[("Athena project", "*.prj")])
            if not filename:
                return
            if Path(filename).resolve() == self.path.resolve():
                raise ValueError("Choose a different filename from the input project.")
            write_project(filename, self.source, self.spectra, edits)
            self.status.set(f"Saved {Path(filename).name}")
        except (ValueError, OSError) as exc:
            self.fail(exc)


if __name__ == "__main__":
    root = tk.Tk()
    ReviewApp(root)
    root.mainloop()
