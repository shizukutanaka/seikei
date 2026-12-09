"""Seikei desktop app (Tkinter).

One window, one job: pick an image, pick a backend and a destination
profile, get a validated GLB with its provenance. Generation runs in a
worker thread; the window stays responsive and reports progress as text.
"""
from __future__ import annotations

import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from . import environment
from .models import BACKENDS
from .pipeline import PipelineError, run_pipeline
from .profiles import PROFILES


class SeikeiApp(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title("Seikei — local image to 3D")
        self.geometry("640x520")
        self.image_path: Path | None = None

        vram = environment.best_vram_gb()
        gpu_text = (f"GPU VRAM detected: {vram:.0f} GB" if vram
                    else "GPU: none detected (only the mock backend will run)")
        ttk.Label(self, text=gpu_text).pack(anchor="w", padx=12, pady=(12, 4))

        row = ttk.Frame(self)
        row.pack(fill="x", padx=12, pady=4)
        ttk.Button(row, text="Choose image…", command=self._choose_image).pack(side="left")
        self.image_label = ttk.Label(row, text="No image selected")
        self.image_label.pack(side="left", padx=8)

        form = ttk.Frame(self)
        form.pack(fill="x", padx=12, pady=4)
        ttk.Label(form, text="Backend:").grid(row=0, column=0, sticky="w")
        self.backend_var = tk.StringVar(value="triposg")
        backend_box = ttk.Combobox(
            form, textvariable=self.backend_var, state="readonly", width=46,
            values=[f"{i.id} — {i.display_name} (VRAM {i.vram_gb:.0f} GB, {i.license})"
                    for i in BACKENDS.values()])
        backend_box.current(0)
        backend_box.grid(row=0, column=1, sticky="w", padx=6)
        backend_box.bind("<<ComboboxSelected>>", self._backend_changed)

        ttk.Label(form, text="Profile:").grid(row=1, column=0, sticky="w")
        self.profile_var = tk.StringVar(value="blender")
        profile_box = ttk.Combobox(
            form, textvariable=self.profile_var, state="readonly", width=46,
            values=[f"{p.id} — {p.display_name}" for p in PROFILES.values()])
        profile_box.current(0)
        profile_box.grid(row=1, column=1, sticky="w", padx=6)
        profile_box.bind("<<ComboboxSelected>>",
                         lambda _e: self.profile_var.set(
                             self.profile_var.get().split(" — ")[0]))

        self.warning = ttk.Label(self, text="", wraplength=600, foreground="#a33")
        self.warning.pack(anchor="w", padx=12)

        self.generate_btn = ttk.Button(self, text="Generate verified GLB…",
                                       command=self._generate)
        self.generate_btn.pack(pady=8)

        self.log = tk.Text(self, height=16, wrap="word")
        self.log.pack(fill="both", expand=True, padx=12, pady=(0, 12))
        self._say("Seikei runs entirely on this machine. Your image is never "
                  "uploaded anywhere.")

    # -- helpers ---------------------------------------------------------
    def _say(self, text: str) -> None:
        self.log.insert("end", text + "\n")
        self.log.see("end")

    def _backend_id(self) -> str:
        return self.backend_var.get().split(" — ")[0]

    def _profile_id(self) -> str:
        return self.profile_var.get().split(" — ")[0]

    def _backend_changed(self, _event=None) -> None:
        info = BACKENDS[self._backend_id()]
        self.warning.config(text=info.license_warning or "")

    def _choose_image(self) -> None:
        path = filedialog.askopenfilename(
            title="Choose a source image",
            filetypes=[("Images", "*.png *.jpg *.jpeg *.webp *.bmp"), ("All", "*.*")])
        if path:
            self.image_path = Path(path)
            self.image_label.config(text=self.image_path.name)

    def _generate(self) -> None:
        if not self.image_path:
            messagebox.showwarning("Seikei", "Choose an image first.")
            return
        out = filedialog.asksaveasfilename(
            title="Save GLB as", defaultextension=".glb",
            filetypes=[("glTF binary", "*.glb")],
            initialfile=self.image_path.stem + ".glb")
        if not out:
            return
        backend_id, profile_id = self._backend_id(), self._profile_id()
        self.generate_btn.config(state="disabled")
        self._say(f"Generating with {backend_id} → profile {profile_id} …")

        def work() -> None:
            try:
                result = run_pipeline(image_path=self.image_path,
                                      backend_id=backend_id,
                                      profile_id=profile_id,
                                      output_path=out)
            except PipelineError as exc:
                self.after(0, self._failed, str(exc))
                return
            self.after(0, self._done, result)

        threading.Thread(target=work, daemon=True).start()

    def _failed(self, message: str) -> None:
        self.generate_btn.config(state="normal")
        self._say(f"Stopped: {message}")
        messagebox.showerror("Seikei", message)

    def _done(self, result) -> None:
        self.generate_btn.config(state="normal")
        rep = result.report_after
        self._say(f"Done: {result.output_path} — {rep.vertex_count} vertices, "
                  f"{rep.face_count} faces, validation PASSED.")
        for action in result.repairs:
            self._say(f"  repair: {action}")
        self._say("Provenance is embedded in the GLB and recorded in the "
                  "local ledger (~/.seikei/ledger.jsonl).")


def main() -> None:
    SeikeiApp().mainloop()


if __name__ == "__main__":
    main()
