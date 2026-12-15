"""Seikei desktop app (Tkinter).

One window, one job: pick an image, adjust the shape and destination
profile, get a validated GLB with its provenance. Generation runs in a
worker thread; the window stays responsive and reports progress as text.
"""
from __future__ import annotations

import tempfile
import tkinter as tk
import webbrowser
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from PIL import Image, ImageOps, ImageTk

from . import glbio
from .backends.native import ShapeOptions
from .errors import LatheInputError
from .pipeline import PreparedModel, prepare_model
from .profiles import PROFILES
from .studio import render_views, save_views

VIEW_LABELS = {"side": "右側面", "back": "背面", "left": "左側面", "top": "上面", "bottom": "底面"}


class SeikeiApp(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title("Seikei   /   成形")
        self.geometry("860x620")
        self.minsize(780, 580)
        self.image_path: Path | None = None
        self.view_paths: dict[str, Path] = {}
        self.view_labels: dict[str, ttk.Label] = {}
        self.view_rows: dict[str, ttk.Frame] = {}
        self.draft: PreparedModel | None = None
        self.revision = 0
        self.worker = ThreadPoolExecutor(max_workers=1)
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
        self.ultra = tk.BooleanVar(value=False)
        self.match_colors = tk.BooleanVar(value=False)
        self.match_box = ttk.Checkbutton(source, text="Ultraで追加写真の色を揃える",
                                         variable=self.match_colors, state="disabled")
        self.match_box.pack(anchor="w", pady=6)
        modes = ttk.Frame(self.shape)
        modes.grid(row=0, column=0, columnspan=3, sticky="w")
        for value, label in [("rounded", "立体"), ("lathe", "回転体"), ("relief", "レリーフ")]:
            ttk.Radiobutton(modes, text=label, variable=self.mode, value=value).pack(
                side="left", padx=(0, 10))
        ttk.Label(self.shape, text="奥行き").grid(row=1, column=0, sticky="w")
        tk.Scale(self.shape, variable=self.depth, from_=0.1, to=2, resolution=0.05,
                 orient="horizontal").grid(row=1, column=1, columnspan=2, sticky="ew")
        ttk.Label(self.shape, text="解像度").grid(row=2, column=0, sticky="w")
        ttk.Combobox(self.shape, textvariable=self.resolution, values=(48, 72, 96, 120, 144),
                     state="readonly", width=8).grid(row=2, column=1, sticky="w", pady=8)
        ttk.Checkbutton(self.shape, text="Ultra（写真の質感を保持）",
                        variable=self.ultra).grid(row=2, column=2, sticky="w")
        self.side_row = ttk.Frame(self.shape)
        self.side_row.grid(row=3, column=0, columnspan=3, sticky="ew")
        self.side_row.columnconfigure(0, weight=1)
        for row, (name, label) in enumerate(VIEW_LABELS.items()):
            frame = ttk.Frame(self.side_row)
            frame.grid(row=row, column=0, sticky="ew")
            frame.columnconfigure(1, weight=1)
            self.view_rows[name] = frame
            ttk.Button(frame, text=f"{label}を追加…",
                       command=lambda key=name: self._choose_image(key)).grid(row=row, column=0)
            filename = ttk.Label(frame, text="任意", width=18)
            filename.grid(row=row, column=1, sticky="ew", padx=6)
            self.view_labels[name] = filename
            ttk.Button(frame, text="外す", width=6,
                       command=lambda key=name: self._clear_view(key)).grid(row=row, column=2)

        self.warning = ttk.Label(form, wraplength=420)
        self.warning.grid(row=3, column=0, columnspan=2, sticky="w", pady=6)
        self.retry_btn = ttk.Button(form, text="「立体」で回転表示", command=self._retry_rounded)
        self.mode.trace_add("write", self._mode_changed)
        self.ultra.trace_add("write", self._mode_changed)
        self._mode_changed()
        actions = ttk.Frame(self)
        actions.pack(fill="x", padx=20, pady=(0, 12))
        self.preview_btn = ttk.Button(actions, text="3Dを回転表示", command=self._generate)
        self.preview_btn.pack(side="left")
        self.generate_btn = ttk.Button(actions, text="生成してGLBを保存…", command=self._save)
        self.generate_btn.pack(side="left", padx=12)
        self.studio_btn = ttk.Button(actions, text="TiktokSys用に書き出す…",
                                     command=self._save_views)
        self.studio_btn.pack(side="left", padx=(0, 12))
        self.progress = ttk.Progressbar(actions, mode="indeterminate")
        self.progress.pack(side="right", fill="x", expand=True)
        self.log = tk.Text(self, height=6, wrap="word", padx=12, pady=10, state="disabled")
        self.log.pack(fill="both", expand=True, padx=20, pady=(0, 20))
        for setting in (self.mode, self.depth, self.resolution, self.profile_var,
                        self.ultra, self.match_colors):
            setting.trace_add("write", self._invalidate)
        self._say("「3Dを回転表示」で保存前に形を確認できます。奥行きや解像度を変えて試してください。")

    def destroy(self) -> None:
        self.worker.shutdown(wait=False, cancel_futures=True)
        super().destroy()

    # -- helpers ---------------------------------------------------------
    def _say(self, text: str) -> None:
        self.log.config(state="normal")
        self.log.insert("end", text + "\n")
        self.log.see("end")
        self.log.config(state="disabled")

    def _profile_id(self) -> str:
        return self.profile_var.get().split(" — ")[0]

    def _available_views(self) -> tuple[str, ...]:
        if self.mode.get() == "rounded":
            return tuple(VIEW_LABELS)
        if self.mode.get() == "lathe" and self.ultra.get():
            return ("back",)
        return ()

    def _mode_changed(self, *_args) -> None:
        mode = self.mode.get()
        available = self._available_views()
        if available:
            self.side_row.grid()
            for name, row in self.view_rows.items():
                if name in available:
                    row.grid()
                else:
                    row.grid_remove()
        else:
            self.side_row.grid_remove()
        if mode == "rounded":
            self.warning.config(text="正面のみなら断面を丸くします。追加写真は上下を揃えてください。"
                                     "正面が写る方向は、右側面では左、左側面では右、上面では下、底面では上です。")
        elif mode == "lathe":
            self.warning.config(text="瓶や缶の正面の輪郭を回転させます。Ultraでは背面写真も追加できます。"
                                     "背面は上下を揃え、左右反転せずに撮影してください。"
                                     "正面のみの場合は両端の色から背面を推定します。")
        else:
            self.warning.config(text="正面の明暗を凹凸に変え、背面を平らにします。")

    def _clear_view(self, name: str) -> None:
        self.view_paths.pop(name, None)
        self.view_labels[name].config(text="任意")
        self._invalidate()

    def _retry_rounded(self) -> None:
        # A failed direct save must never commit a different shape automatically.
        self.mode.set("rounded")
        self._generate()

    def _invalidate(self, *_args) -> None:
        self.revision += 1
        self.draft = None
        self.retry_btn.grid_remove()
        enabled = self.ultra.get() and self.mode.get() == "rounded" and bool(self.view_paths)
        self.match_box.config(state="normal" if enabled else "disabled")
        self.generate_btn.config(text="生成してGLBを保存…")

    def _choose_image(self, view: str = "front") -> None:
        path = filedialog.askopenfilename(
            title=VIEW_LABELS.get(view, "正面"),
            filetypes=[("Images", "*.png *.jpg *.jpeg *.webp *.bmp"), ("All", "*.*")])
        if not path:
            return
        if view != "front":
            self.view_paths[view] = Path(path)
            self.view_labels[view].config(text=Path(path).name)
            self._invalidate()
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
        if self.image_path is not None and self.image_path != Path(path):
            for name in list(self.view_paths):
                self._clear_view(name)
        self.image_path = Path(path)
        self.image_label.config(text=self.image_path.name)
        self._invalidate()

    def _save(self) -> None:
        if not self.image_path:
            messagebox.showwarning("Seikei", "正面画像を選んでください。")
            return
        out = filedialog.asksaveasfilename(
            title="GLB の保存先", defaultextension=".glb",
            filetypes=[("glTF binary", "*.glb")],
            initialfile=self.image_path.stem + ".glb")
        if out:
            self._generate(Path(out))

    def _save_views(self) -> None:
        if not self.image_path:
            messagebox.showwarning("Seikei", "正面画像を選んでください。")
            return
        parent = filedialog.askdirectory(title="TiktokSys用の素材フォルダを作る場所")
        if not parent:
            return
        name = self.image_path.stem + "-tiktoksys"
        folder = Path(parent) / name
        suffix = 2
        while folder.exists():
            folder = Path(parent) / f"{name}-{suffix}"
            suffix += 1
        if not self.ultra.get():
            self.ultra.set(True)
        self._generate(studio_dir=folder)

    def _generate(self, destination: Path | None = None, *, studio_dir: Path | None = None) -> None:
        image = self.image_path
        if not image:
            messagebox.showwarning("Seikei", "正面画像を選んでください。")
            return
        revision = self.revision
        draft = self.draft
        profile_id = self._profile_id()
        views = {name: self.view_paths[name] for name in self._available_views() if name in self.view_paths}
        ultra = self.ultra.get()
        match_colors = self.mode.get() == "rounded" and ultra and bool(views) and self.match_colors.get()
        options = ShapeOptions(self.mode.get(), self.depth.get(), self.resolution.get(),
                               ultra=ultra, match_colors=match_colors, **views)
        html = Path(self.preview_dir.name) / f"model-{revision}.html"
        self.retry_btn.grid_remove()
        self.generate_btn.config(state="disabled")
        self.preview_btn.config(state="disabled")
        self.studio_btn.config(state="disabled")
        self.progress.start()
        if draft is None:
            self._say(f"生成中   {image.name}   /   {profile_id}   /   奥行き {options.depth:g}")

        def work() -> tuple[PreparedModel, dict[str, bytes] | None]:
            model = draft or prepare_model(image_path=image, options=options,
                                           backend_id="seikei", profile_id=profile_id)
            if studio_dir is not None:
                return model, render_views(model.data)
            if destination is None:
                glbio.write_preview(model.data, html)
            return model, None

        future = self.worker.submit(work)

        def finish() -> None:
            if not future.done():
                self.after(40, finish)
                return
            self.progress.stop()
            self.generate_btn.config(state="normal")
            self.preview_btn.config(state="normal")
            self.studio_btn.config(state="normal")
            # Only Tk's main thread can accept a completed draft and
            # commit it to disk. Never publish a superseded request.
            if revision != self.revision:
                self._say("設定が変わりました。現在の設定でもう一度生成してください。")
                return
            try:
                self.draft, views = future.result()
                self.generate_btn.config(text="このモデルをGLBで保存…")
                if draft is None:
                    self._report(self.draft, match_colors)
                if studio_dir is not None and views is not None:
                    save_views(views, studio_dir)
                    self._say(f"TiktokSys用の縦長画像3枚とキャラクター台帳を保存しました   {studio_dir}")
                elif destination is not None:
                    self.draft.save(destination)
                    self._say(f"保存しました   {destination}")
                elif not webbrowser.open(html.as_uri()):
                    self._say(f"ブラウザで開いてください  {html}")
            except LatheInputError as exc:
                self._say(f"被写体の上から約{exc.percent}%の位置に隙間があります。"
                          "回転体では穴や取っ手が埋まるため、「立体」で形を確認してください。")
                self.retry_btn.grid(row=4, column=0, columnspan=2, sticky="w")
            except Exception as exc:
                self._say(f"中断   {exc}")
                messagebox.showerror("Seikei", str(exc))

        self.after(40, finish)

    def _report(self, result: PreparedModel, match_colors: bool) -> None:
        rep = result.report_after
        self._say(f"検証合格   {rep.vertex_count:,} 頂点   /   {rep.face_count:,} 面")
        if match_colors:
            record = glbio.extract_provenance(result.data)
            gains = record["parameters"]["color_gains"]
            names = "、".join(VIEW_LABELS[name] for name in gains)
            self._say(f"正面に色を揃えました   {names}" if names else
                      "共通する色の情報が足りないため、元の色を使いました。")
        for action in result.repairs:
            self._say(f"  repair: {action}")


def main() -> None:
    SeikeiApp().mainloop()


if __name__ == "__main__":
    main()
