"""Seikei desktop app (Tkinter).

One window, one job: pick an image, adjust the shape and destination
profile, get a validated GLB with its provenance. Generation runs in a
worker thread; the window stays responsive and reports progress as text.
"""
from __future__ import annotations

import tempfile
import threading
import tkinter as tk
import webbrowser
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from PIL import Image, ImageOps, ImageTk

from . import glbio
from .backends.native import ShapeOptions
from .pipeline import PipelineError, run_pipeline
from .profiles import PROFILES


class SeikeiApp(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title("Seikei   /   成形")
        self.geometry("860x620")
        self.minsize(780, 580)
        self.image_path: Path | None = None
        self.side_path: Path | None = None
        self.output_path: Path | None = None
        self.preview_dir = tempfile.TemporaryDirectory(prefix="seikei-view-")

        workspace = ttk.Frame(self, padding=20)
        workspace.pack(fill="x")
        source = ttk.Frame(workspace)
        source.pack(side="left", anchor="n", padx=(0, 24))
        self.canvas = tk.Canvas(source, width=256, height=256, bg="#e7ecef",
                                highlightthickness=0)
        self.canvas.pack()
        self.canvas.create_text(128, 128, text="透過PNG または 単色背景の写真",
                                fill="#455562")
        self.image_label = ttk.Label(source, text="正面画像を選んでください", wraplength=250)
        self.image_label.pack(pady=8)
        ttk.Button(source, text="正面画像を選ぶ…", command=self._choose_image).pack(fill="x")

        form = ttk.Frame(workspace)
        form.pack(side="left", fill="both", expand=True)
        form.columnconfigure(1, weight=1)
        ttk.Label(form, text="Seikei  /  画像から3Dモデルを作成").grid(
            row=0, column=0, columnspan=2, sticky="w", pady=(0, 8))

        ttk.Label(form, text="出力先").grid(row=1, column=0, sticky="w")
        self.profile_var = tk.StringVar(value="blender")
        profile_box = ttk.Combobox(
            form, textvariable=self.profile_var, state="readonly",
            values=[f"{p.id} — {p.display_name}" for p in PROFILES.values()])
        profile_box.current(0)
        profile_box.grid(row=1, column=1, sticky="ew", padx=8, pady=5)

        self.shape = ttk.Frame(form)
        self.shape.grid(row=2, column=0, columnspan=2, sticky="ew", pady=8)
        self.shape.columnconfigure(1, weight=1)
        self.mode = tk.StringVar(value="rounded")
        self.depth = tk.DoubleVar(value=1)
        self.resolution = tk.IntVar(value=96)
        modes = ttk.Frame(self.shape)
        modes.grid(row=0, column=0, columnspan=3, sticky="w")
        for value, label in [("rounded", "立体"), ("relief", "レリーフ（明るい部分を高く）")]:
            ttk.Radiobutton(modes, text=label, variable=self.mode, value=value,
                            command=self._mode_changed).pack(side="left", padx=(0, 10))
        ttk.Label(self.shape, text="奥行き").grid(row=1, column=0, sticky="w")
        tk.Scale(self.shape, variable=self.depth, from_=0.1, to=2, resolution=0.05,
                 orient="horizontal").grid(row=1, column=1, columnspan=2, sticky="ew")
        ttk.Label(self.shape, text="解像度").grid(row=2, column=0, sticky="w")
        ttk.Combobox(self.shape, textvariable=self.resolution, values=(48, 72, 96, 120, 144),
                     state="readonly", width=8).grid(row=2, column=1, sticky="w", pady=8)
        self.side_row = ttk.Frame(self.shape)
        self.side_row.grid(row=3, column=0, columnspan=3, sticky="ew")
        ttk.Button(self.side_row, text="右側面を追加…",
                   command=lambda: self._choose_image(side=True)).pack(side="left")
        self.side_label = ttk.Label(self.side_row, text="任意", width=22)
        self.side_label.pack(side="left", padx=6)
        ttk.Button(self.side_row, text="外す", command=self._clear_side).pack(side="left")

        self.warning = ttk.Label(form, wraplength=420)
        self.warning.grid(row=3, column=0, columnspan=2, sticky="w", pady=6)
        self._mode_changed()
        actions = ttk.Frame(self)
        actions.pack(fill="x", padx=20, pady=(0, 12))
        self.generate_btn = ttk.Button(actions, text="3Dを生成してGLBを保存…", command=self._generate)
        self.generate_btn.pack(side="left")
        self.preview_btn = ttk.Button(actions, text="前回の出力を回転表示", command=self._preview,
                                      state="disabled")
        self.preview_btn.pack(side="left", padx=12)
        self.progress = ttk.Progressbar(actions, mode="indeterminate")
        self.progress.pack(side="right", fill="x", expand=True)
        self.log = tk.Text(self, height=6, wrap="word", padx=12, pady=10, state="disabled")
        self.log.pack(fill="both", expand=True, padx=20, pady=(0, 20))
        self._say("Seikei はこの端末の CPU で動作します。画像のアップロードやモデルのダウンロードは不要です。")

    # -- helpers ---------------------------------------------------------
    def _say(self, text: str) -> None:
        self.log.config(state="normal")
        self.log.insert("end", text + "\n")
        self.log.see("end")
        self.log.config(state="disabled")

    def _profile_id(self) -> str:
        return self.profile_var.get().split(" — ")[0]

    def _mode_changed(self) -> None:
        if self.mode.get() == "rounded":
            self.side_row.grid()
            self.warning.config(text="正面のみなら断面を丸くします。右側面を加えると形と色に反映します。"
                                     "上下と高さを揃え、正面が写真の左に来る向きで撮影してください。"
                                     "見えない面には正面の色を使います。")
        else:
            self.side_row.grid_remove()
            self.warning.config(text="正面の明暗を凹凸に変え、背面を平らにします。")

    def _clear_side(self) -> None:
        self.side_path = None
        self.side_label.config(text="任意")

    def _choose_image(self, side: bool = False) -> None:
        path = filedialog.askopenfilename(
            title="右側面" if side else "正面",
            filetypes=[("Images", "*.png *.jpg *.jpeg *.webp *.bmp"), ("All", "*.*")])
        if not path:
            return
        if side:
            self.side_path = Path(path)
            self.side_label.config(text=self.side_path.name)
            return
        try:
            with Image.open(path) as image:
                image.thumbnail((248, 248), Image.Resampling.LANCZOS)
                self.thumbnail = ImageTk.PhotoImage(ImageOps.exif_transpose(image))
        except (OSError, ValueError, Image.DecompressionBombError) as exc:
            messagebox.showerror("Seikei", str(exc))
            return
        self.canvas.delete("all")
        self.canvas.create_image(128, 128, image=self.thumbnail)
        self.image_path = Path(path)
        self.image_label.config(text=self.image_path.name)
        self._clear_side()

    def _preview(self) -> None:
        if self.output_path:
            try:
                html = Path(self.preview_dir.name) / "model.html"
                glbio.write_preview(self.output_path, html)
                if not webbrowser.open(html.as_uri()):
                    self._say(f"ブラウザで開いてください  {html}")
            except (ValueError, OSError) as exc:
                self._failed(str(exc))

    def _generate(self) -> None:
        if not self.image_path:
            messagebox.showwarning("Seikei", "正面画像を選んでください。")
            return
        out = filedialog.asksaveasfilename(
            title="GLB の保存先", defaultextension=".glb",
            filetypes=[("glTF binary", "*.glb")],
            initialfile=self.image_path.stem + ".glb")
        if not out:
            return
        profile_id = self._profile_id()
        image = self.image_path
        options = ShapeOptions(self.mode.get(), self.depth.get(), self.resolution.get(),
                               self.side_path if self.mode.get() == "rounded" else None)
        self.generate_btn.config(state="disabled")
        self.preview_btn.config(state="disabled")
        self.progress.start()
        self._say(f"生成中   {image.name}   /   {profile_id}")

        def work() -> None:
            try:
                result = run_pipeline(image_path=image, options=options,
                                      backend_id="seikei",
                                      profile_id=profile_id,
                                      output_path=out)
            except (PipelineError, OSError, ValueError) as exc:
                self.after(0, self._failed, str(exc))
                return
            self.after(0, self._done, result)

        threading.Thread(target=work, daemon=True).start()

    def _failed(self, message: str) -> None:
        self.progress.stop()
        self.generate_btn.config(state="normal")
        if self.output_path:
            self.preview_btn.config(state="normal")
        self._say(f"中断   {message}")
        messagebox.showerror("Seikei", message)

    def _done(self, result) -> None:
        self.progress.stop()
        self.output_path = result.output_path
        self.preview_btn.config(state="normal")
        self.generate_btn.config(state="normal")
        rep = result.report_after
        self._say(f"検証合格   {rep.vertex_count:,} 頂点   /   {rep.face_count:,} 面\n{result.output_path}")
        for action in result.repairs:
            self._say(f"  repair: {action}")


def main() -> None:
    SeikeiApp().mainloop()


if __name__ == "__main__":
    main()
