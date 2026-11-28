"""
gui.py - Graphical interface for plane detection with the Hit-or-Miss transform.

    python gui.py

Move the threshold slider and the result updates automatically.
"""
import csv
import os
import subprocess
import sys
import threading
from datetime import datetime
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from pathlib import Path

import cv2
import numpy as np
import matplotlib
matplotlib.use("TkAgg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.widgets import RectangleSelector

import hmt

HERE = Path(__file__).parent
DATA = HERE / "data"
OUTPUT = HERE / "output"          # every result is saved here automatically

BG, PANEL, ACCENT, TEXT = "#f4f6fa", "#ffffff", "#2563eb", "#1f2937"


class PlaneApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Plane Detection using Hit-or-Miss Transform  (V7)")
        self.geometry("1380x900")
        try:
            self.state("zoomed")          # start maximised on Windows
        except tk.TclError:
            pass
        self.configure(bg=BG)
        self.style()

        self.img = self.crop = self.gt = self.result = None
        self.after_id = None

        self.make_sidebar()
        self.make_tabs()
        self.clear_all()

    # ============================================================ look and feel
    def style(self):
        s = ttk.Style(self)
        s.theme_use("clam")
        s.configure(".", background=BG, foreground=TEXT, font=("Segoe UI", 10))
        s.configure("Card.TFrame", background=PANEL)
        s.configure("Card.TLabel", background=PANEL)
        s.configure("Head.TLabel", background=PANEL, font=("Segoe UI", 11, "bold"), foreground=ACCENT)
        s.configure("Title.TLabel", background=BG, font=("Segoe UI", 15, "bold"))
        s.configure("Big.TLabel", background=PANEL, font=("Segoe UI", 16, "bold"), foreground=ACCENT)
        s.configure("TButton", padding=4)
        s.configure("Accent.TButton", background=ACCENT, foreground="white", padding=5,
                    font=("Segoe UI", 10, "bold"))
        s.map("Accent.TButton", background=[("active", "#1d4ed8")])
        s.configure("Card.TCheckbutton", background=PANEL)
        s.configure("TNotebook.Tab", padding=(14, 6))

    def card(self, parent, title):
        f = ttk.Frame(parent, style="Card.TFrame", padding=(10, 6))
        f.pack(fill=tk.X, pady=3)
        ttk.Label(f, text=title, style="Head.TLabel").pack(anchor="w", pady=(0, 4))
        return f

    # ============================================================ left panel
    def make_sidebar(self):
        side = ttk.Frame(self, padding=10, width=320)
        side.pack(side=tk.LEFT, fill=tk.Y)
        side.pack_propagate(False)
        ttk.Label(side, text="✈  Plane Detector", style="Title.TLabel").pack(anchor="w", pady=(0, 6))

        c = self.card(side, "1. Inputs")
        ttk.Button(c, text="Open satellite image…", command=self.open_image).pack(fill=tk.X, pady=1)
        ttk.Button(c, text="Select plane window (drag a box)", command=self.select_window).pack(fill=tk.X, pady=1)
        ttk.Button(c, text="Open ground truth (.csv)…", command=self.open_gt).pack(fill=tk.X, pady=1)
        self.input_info = ttk.Label(c, text="", style="Card.TLabel", foreground="gray", wraplength=270)
        self.input_info.pack(anchor="w")

        c = self.card(side, "2. Parameters")
        self.T = self.slider(c, "Edge threshold  T", 5, 70, 22, 1)
        self.scale = self.slider(c, "Image scale", 0.2, 0.6, 0.345, 0.005)
        self.hit_tol = self.slider(c, "Hit tolerance (B1 allowed to miss)", 0, 0.4, 0.12, 0.01)
        self.miss_tol = self.slider(c, "Miss tolerance (B2 allowed on edge)", 0, 0.4, 0.15, 0.01)
        self.mirror = tk.BooleanVar(value=True)
        ttk.Checkbutton(c, text="Also search mirrored plane", variable=self.mirror,
                        style="Card.TCheckbutton", command=self.schedule).pack(anchor="w", pady=(4, 0))

        c = self.card(side, "3. Run")
        ttk.Button(c, text="▶  Detect planes", style="Accent.TButton", command=self.detect_clicked).pack(fill=tk.X, pady=1)
        ttk.Button(c, text="Vary threshold (find best T)", command=self.sweep).pack(fill=tk.X, pady=1)
        row = ttk.Frame(c, style="Card.TFrame")
        row.pack(fill=tk.X, pady=1)
        ttk.Button(row, text="Save image as…", command=self.save).pack(side=tk.LEFT, fill=tk.X, expand=True)
        ttk.Button(row, text="Open output folder", command=self.open_output).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(4, 0))

        self.status = ttk.Label(self, text="Ready", anchor="w", padding=(8, 3))
        self.status.pack(side=tk.BOTTOM, fill=tk.X)

    def slider(self, parent, label, lo, hi, val, step):
        var = tk.DoubleVar(value=val)
        row = ttk.Frame(parent, style="Card.TFrame")
        row.pack(fill=tk.X, pady=1)
        ttk.Label(row, text=label, style="Card.TLabel").pack(anchor="w")
        value = ttk.Label(row, width=6, style="Card.TLabel", font=("Segoe UI", 10, "bold"))
        value.pack(side=tk.RIGHT)

        def moved(_=None):
            var.set(round(round(var.get() / step) * step, 3))
            self.schedule()
        ttk.Scale(row, from_=lo, to=hi, variable=var, command=moved).pack(fill=tk.X, side=tk.LEFT, expand=True)
        var.trace_add("write", lambda *_: value.config(text=f"{var.get():g}"))   # label always matches
        value.config(text=f"{val:g}")
        return var

    # ============================================================ right tabs
    def make_tabs(self):
        right = ttk.Frame(self)
        right.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=(0, 10), pady=(10, 4))

        # result strip, always visible above the pictures
        bar = ttk.Frame(right, style="Card.TFrame", padding=(12, 6))
        bar.pack(fill=tk.X, pady=(0, 6))
        ttk.Label(bar, text="Result", style="Head.TLabel").pack(side=tk.LEFT, padx=(0, 14))
        self.big = ttk.Label(bar, text="–", style="Big.TLabel")
        self.big.pack(side=tk.LEFT, padx=(0, 20))
        self.stats = ttk.Label(bar, text="", style="Card.TLabel", font=("Segoe UI", 11))
        self.stats.pack(side=tk.LEFT)

        self.tabs = ttk.Notebook(right)
        self.tabs.pack(fill=tk.BOTH, expand=True)
        self.pages = {}
        for name in ["Detections", "Edge magnitude", "Binary image", "Plane template", "Threshold sweep"]:
            frame = ttk.Frame(self.tabs)
            self.tabs.add(frame, text=name)
            fig = Figure(figsize=(8, 7), dpi=100, facecolor="white")
            canvas = FigureCanvasTkAgg(fig, master=frame)
            NavigationToolbar2Tk(canvas, frame).update()
            canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
            self.pages[name] = (fig, canvas, frame)
        self.sweep_canvas = canvas.get_tk_widget()

        # results table under the sweep plot
        frame = self.pages["Threshold sweep"][2]
        cols = ("T", "Detections", "Correct", "False", "Missed", "Precision", "Recall", "F1")
        self.table = ttk.Treeview(frame, columns=cols, show="headings", height=8)
        for c in cols:
            self.table.heading(c, text=c)
            self.table.column(c, width=80, anchor="center")
        self.table.tag_configure("best", background="#dbeafe")
        self.table.bind("<Double-1>", self.use_table_row)
        self.table.pack(fill=tk.X, side=tk.BOTTOM, before=self.sweep_canvas)

    def show(self, name, image, title, cmap=None):
        fig, canvas, _ = self.pages[name]
        fig.clf()
        ax = fig.add_subplot(111)
        ax.imshow(image, cmap=cmap)
        ax.set_title(title, fontsize=11)
        ax.axis("off")
        fig.tight_layout()
        canvas.draw()
        return ax

    def say(self, text):
        self.status.config(text=text)

    # ============================================================ inputs
    def clear_all(self):
        """Fresh start: nothing loaded, all pictures and results empty."""
        self.img = self.crop = self.gt = self.result = None
        self.img_name, self.out_dir = "image", None
        for name, (fig, canvas, _) in self.pages.items():
            fig.clf()
            fig.text(0.5, 0.5, "Open a satellite image to begin\n\n(1. Inputs  →  Open satellite image…)"
                     if name == "Detections" else "Nothing yet", ha="center", va="center",
                     fontsize=14 if name == "Detections" else 11, color="gray")
            canvas.draw()
        self.table.delete(*self.table.get_children())
        self.big.config(text="–")
        self.stats.config(text="No image loaded")
        self.update_info()
        self.say("Ready. Step 1: open a satellite image.")

    def update_info(self):
        parts = []
        if self.img is not None:
            parts.append(f"Image: {self.img.shape[1]}×{self.img.shape[0]} px")
        parts.append("Window: selected" if self.crop is not None else "Window: not selected")
        parts.append(f"Ground truth: {len(self.gt)} planes" if self.gt is not None else "Ground truth: none")
        if getattr(self, "out_dir", None):
            parts.append(f"Saving to: output/{self.out_dir.name}")
        self.input_info.config(text="\n".join(parts))

    def open_image(self):
        f = filedialog.askopenfilename(initialdir=DATA,
                                       filetypes=[("Images", "*.jpg *.jpeg *.png *.tif *.tiff")])
        if not f:
            return
        img = cv2.imread(f)
        if img is None:
            return messagebox.showerror("Plane Detector", f"Could not read {f}")
        self.clear_all()                  # forget everything from the previous image
        self.img = img
        self.img_name = Path(f).stem
        self.update_info()
        self.show("Detections", cv2.cvtColor(self.img, cv2.COLOR_BGR2RGB), Path(f).name)
        self.tabs.select(0)
        self.stats.config(text="Step 2: select a plane window")
        self.say("Image loaded. Step 2: select a plane window (drag a box around one plane).")

    def select_window(self):
        if self.img is None:
            return messagebox.showinfo("Plane Detector", "Open an image first.")
        self.tabs.select(0)
        ax = self.show("Detections", cv2.cvtColor(self.img, cv2.COLOR_BGR2RGB),
                       "Drag a box around ONE plane (use the zoom tool first if needed)")

        def chosen(a, b):
            x0, x1 = sorted([int(a.xdata), int(b.xdata)])
            y0, y1 = sorted([int(a.ydata), int(b.ydata)])
            self.crop = self.img[y0:y1, x0:x1].copy()
            self.selector.set_active(False)
            self.new_output_folder(x0, y0)
            self.update_info()
            self.say(f"Window selected ({x1 - x0}×{y1 - y0} px).")
            self.detect()
        self.selector = RectangleSelector(ax, chosen, button=[1], minspanx=10, minspany=10,
                                          spancoords="pixels", useblit=True)
        self.say("Drag a rectangle around one plane…")

    def open_gt(self):
        if self.img is None:
            return messagebox.showinfo("Plane Detector", "Open the image first, then its ground truth.")
        f = filedialog.askopenfilename(initialdir=DATA, filetypes=[("CSV", "*.csv")])
        if f:
            self.gt = hmt.load_gt(f)
            self.update_info()
            self.detect()

    # ============================================================ processing
    def schedule(self):
        """Re-run detection shortly after a slider stops moving (live update)."""
        if self.after_id:
            self.after_cancel(self.after_id)
        self.after_id = self.after(350, self.detect)

    def detect_clicked(self):
        if self.img is None:
            return messagebox.showinfo("Plane Detector", "Step 1: open a satellite image first.")
        if self.crop is None:
            return messagebox.showinfo("Plane Detector", "Step 2: select a plane window first.")
        self.detect()

    def detect(self):
        if self.img is None or self.crop is None:
            return
        T, s = int(self.T.get()), self.scale.get()
        res = hmt.find_planes(self.img, self.crop, T, s, self.hit_tol.get(),
                              self.miss_tol.get(), self.mirror.get())
        if res is None:
            self.big.config(text="–")
            self.stats.config(text=f"T = {T} is too high: the plane window has almost no edges left.")
            return self.say(f"Template unusable at T = {T}")
        self.result = res

        if self.gt is not None:
            gt = self.gt * s
            ev = hmt.evaluate(res["dets"], gt)
            title = (f"T = {T}:  {len(ev['tp'])} correct (green),  {len(ev['fp'])} false (red),  "
                     f"{len(ev['missed'])} missed (yellow)")
            self.big.config(text=f"F1 = {ev['f1']:.2f}")
            self.stats.config(text=f"T = {T}     Detections: {len(res['dets'])}     "
                                   f"Correct: {len(ev['tp'])} / {len(gt)}     "
                                   f"False: {len(ev['fp'])}     Missed: {len(ev['missed'])}     "
                                   f"Precision: {ev['precision']:.2f}     Recall: {ev['recall']:.2f}")
            res["vis"] = hmt.draw(res, gt, ev)
        else:
            title = f"T = {T}:  {len(res['dets'])} planes found"
            self.big.config(text=f"{len(res['dets'])} planes")
            self.stats.config(text=f"T = {T}     (open a ground-truth CSV to get precision / recall)")
            res["vis"] = hmt.draw(res)

        self.show("Detections", res["vis"], title)
        self.show("Edge magnitude", hmt.edge_magnitude(res["small"]), "Sobel edge magnitude", "gray")
        self.show("Binary image", res["A"], f"Binary edge image (magnitude > {T})", "gray")
        self.show_template(res, T)
        self.autosave(T)
        self.say(f"Done: T = {T}, {len(res['dets'])} detections.")

    def show_template(self, res, T):
        fig, canvas, _ = self.pages["Plane template"]
        fig.clf()
        crop_s = cv2.resize(self.crop, None, fx=res["scale"], fy=res["scale"], interpolation=cv2.INTER_AREA)
        pics = [(cv2.cvtColor(self.crop, cv2.COLOR_BGR2RGB), "Plane window", None),
                (hmt.edge_binary(crop_s, T), f"Binary window (T = {T})", "gray"),
                (hmt.template_picture(res["outline"], res["B1"], res["B2"]),
                 "B1 = hit (white)   B2 = miss (red)", None)]
        for i, (im, t, cm) in enumerate(pics):
            ax = fig.add_subplot(1, 3, i + 1)
            ax.imshow(im, cmap=cm); ax.set_title(t, fontsize=10); ax.axis("off")
        fig.tight_layout()
        canvas.draw()

    # ============================================================ threshold sweep
    def sweep(self):
        if self.img is None or self.crop is None or self.gt is None:
            return messagebox.showinfo("Plane Detector",
                                       "The sweep needs an image, a plane window and ground truth.")
        args = (self.scale.get(), self.hit_tol.get(), self.miss_tol.get(), self.mirror.get())

        def work():
            rows = []
            for T in range(10, 62, 2):
                self.after(0, self.say, f"Testing T = {T} …")
                res = hmt.find_planes(self.img, self.crop, T, *args)
                if res is None:
                    rows.append((T, 0, 0, 0, len(self.gt), 0.0, 0.0, 0.0))
                    continue
                ev = hmt.evaluate(res["dets"], self.gt * args[0])
                rows.append((T, len(res["dets"]), len(ev["tp"]), len(ev["fp"]), len(ev["missed"]),
                             ev["precision"], ev["recall"], ev["f1"]))
            self.after(0, self.show_sweep, rows)
        threading.Thread(target=work, daemon=True).start()

    def show_sweep(self, rows):
        best = max(rows, key=lambda r: (round(r[7], 6), -r[3]))
        Ts = [r[0] for r in rows]

        fig, canvas, _ = self.pages["Threshold sweep"]
        fig.clf()
        a1, a2 = fig.add_subplot(121), fig.add_subplot(122)
        a1.plot(Ts, [r[2] for r in rows], "g-o", ms=4, label="correct")
        a1.plot(Ts, [r[3] for r in rows], "r-o", ms=4, label="false")
        a1.axhline(len(self.gt), color="gray", ls="--", label="planes in image")
        a1.set_title("Detections vs threshold")
        for i, name in [(5, "precision"), (6, "recall"), (7, "F1")]:
            a2.plot(Ts, [r[i] for r in rows], "-o", ms=4, label=name)
        a2.set_title(f"Best T = {best[0]}  (F1 = {best[7]:.2f})")
        for a in (a1, a2):
            a.axvline(best[0], color="k", ls=":")
            a.set_xlabel("edge-magnitude threshold T"); a.grid(alpha=0.3); a.legend(fontsize=8)
        fig.tight_layout(rect=(0, 0, 1, 0.95))
        canvas.draw()

        self.table.delete(*self.table.get_children())
        for r in rows:
            vals = list(r[:5]) + [f"{v:.2f}" for v in r[5:]]
            self.table.insert("", tk.END, values=vals, tags=("best",) if r is best else ())

        self.save_sweep(rows, best)
        self.tabs.select(4)
        self.T.set(best[0])
        self.detect()
        self.tabs.select(4)
        self.say(f"Best threshold T = {best[0]} (F1 = {best[7]:.3f}). "
                 "Double-click a table row to view that threshold.")

    def use_table_row(self, _):
        sel = self.table.selection()
        if sel:
            self.T.set(int(self.table.item(sel[0])["values"][0]))
            self.detect()
            self.tabs.select(0)

    # ============================================================ auto-save
    def new_output_folder(self, x0, y0):
        """One folder per selected window: output/<image>_<date>_<time>/"""
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.out_dir = OUTPUT / f"{self.img_name}_{stamp}"
        self.out_dir.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(self.out_dir / "0_selected_window.png"), self.crop)
        h, w = self.crop.shape[:2]
        with open(self.out_dir / "window_position.txt", "w") as f:
            f.write(f"image  : {self.img_name}\nwindow : x={x0}, y={y0}, width={w}, height={h} (pixels)\n")

    def autosave(self, T):
        """Save every tab exactly as shown, for this threshold."""
        if self.out_dir is None:
            return
        files = [("Detections", f"1_detections_T{T}.png"),
                 ("Edge magnitude", "2_edge_magnitude.png"),
                 ("Binary image", f"3_binary_image_T{T}.png"),
                 ("Plane template", f"4_plane_template_T{T}.png")]
        for tab, name in files:
            self.pages[tab][0].savefig(self.out_dir / name, dpi=150, facecolor="white", bbox_inches="tight", pad_inches=0.15)
        self.say(f"Done: T = {T}, {len(self.result['dets'])} detections.  "
                 f"Saved to output/{self.out_dir.name}")

    def save_sweep(self, rows, best):
        if self.out_dir is None:
            return
        self.pages["Threshold sweep"][0].savefig(self.out_dir / "5_threshold_sweep.png",
                                                 dpi=150, facecolor="white", bbox_inches="tight", pad_inches=0.15)
        with open(self.out_dir / "5_threshold_sweep.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["T", "detections", "correct", "false", "missed", "precision", "recall", "F1"])
            for r in rows:
                w.writerow(list(r[:5]) + [f"{v:.3f}" for v in r[5:]])
            w.writerow([])
            w.writerow([f"best T = {best[0]}", f"F1 = {best[7]:.3f}"])

    def open_output(self):
        folder = self.out_dir or OUTPUT
        folder.mkdir(parents=True, exist_ok=True)
        if sys.platform.startswith("win"):
            os.startfile(folder)
        else:
            subprocess.Popen(["xdg-open" if sys.platform.startswith("linux") else "open", str(folder)])

    # ============================================================ save
    def save(self):
        if self.result is None:
            return messagebox.showinfo("Plane Detector", "Run the detection first.")
        f = filedialog.asksaveasfilename(defaultextension=".png", filetypes=[("PNG image", "*.png")],
                                         initialfile=f"detections_T{int(self.T.get())}.png")
        if f:
            cv2.imwrite(f, cv2.cvtColor(self.result["vis"], cv2.COLOR_RGB2BGR))
            self.say(f"Saved {f}")


if __name__ == "__main__":
    PlaneApp().mainloop()
