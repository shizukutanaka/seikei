# Seikei （成形） — local image-to-3D with verified export

Seikei turns a single image into a 3D model **on your own machine**. Your
source images are never uploaded anywhere, there is no account, no credits
and no subscription. What Seikei adds on top of open generation models is
the part cloud services leave to you:

- **Validation before export** — every generated mesh is checked for
  watertightness, manifold edges, winding, degenerate and duplicate faces.
- **Safe automatic repair** — duplicate vertices, degenerate faces, flipped
  normals and small holes are fixed, and every repair is *reported*, never
  silent.
- **Destination profiles** — Blender / Unity / Unreal / 3D-print profiles
  set the unit scale and budgets; a mesh that fails a profile's hard
  requirements (e.g. watertightness for printing) is not exported at all.
- **Provenance in the file** — each GLB embeds a machine-readable record of
  the input image hash, the backend and its license, parameters, repairs
  and validation results, and the same record is appended to a local ledger.

## Why not just use a cloud generator?

Cloud generators (e.g. Tripo) run bigger proprietary models and are the
right choice when raw generation quality is all that matters. Seikei exists
for the cases they structurally cannot serve:

| | Cloud generator | Seikei |
|---|---|---|
| Source images | uploaded to their servers | never leave your device |
| Free outputs | public; terms waive your copyright in them | yours, under the backend model's license |
| Cost | subscription + per-generation credits | free; your GPU's time |
| Output checking | up to you | validated, repaired, profile-checked |
| Provenance | none | embedded in every GLB |
| Offline | no | yes (after model download) |

The honest trade-off: hosted flagship models are larger than any open
model, so peak generation quality is theirs. Seikei's ground is privacy,
ownership, cost and verified output. A full analysis (in Japanese) is in
the design document this project was built from.

## Backends

Generation is delegated to open models, each in its own isolated
environment, chosen by your GPU:

| Backend | License | VRAM | Output |
|---|---|---|---|
| TripoSG 1.5B (VAST / Tripo) | MIT | ~8 GB | shape only, watertight |
| TripoSR (Stability AI + Tripo) | MIT | ~6 GB | textured, fast |
| TRELLIS (Microsoft) | MIT | ~16 GB | textured |
| TRELLIS.2 4B (Microsoft) | MIT | ~24 GB | PBR textured, highest open quality |
| Hunyuan3D 2.1 (Tencent) | Community License — **not** OSI; void in the EU/UK/South Korea, extra license above 1M MAU | ~29 GB | shape + PBR paint |
| Mock | MIT | 0 | test/demo double, not a generator |

Hunyuan3D 2.1 is opt-in only and always shown with its license warning.
Background removal never uses RMBG-1.4 (non-commercial); Seikei relies on
the image alpha channel or U²-Net (Apache-2.0).

## Quick start

```bash
pip install .                 # from this checkout, Python 3.10+
seikei generate --image photo.png --out model.glb --preview model.html
seikei verify model.glb       # re-check any GLB and show its provenance
seikei-app                    # desktop GUI
```

In the desktop app, use **3Dを回転表示** to preview the current settings
in your browser, then **このモデルをGLBで保存…** to save the same model.
Only a save writes a ledger entry. Changing the inputs or settings clears
the draft. Use **生成してGLBを保存…** for a direct export.

Use a transparent PNG or a plain backdrop. The built-in `seikei` engine
rounds horizontal spans of the silhouette. For two views, photograph the
right side with the front facing left and align the vertical axes. Hidden
surfaces reuse front colors. Relief maps brightness to height on a flat back.

```bash
seikei generate --image front.png --side right.png --out solid.glb
seikei generate --image art.png --mode relief --depth 0.6 --out relief.glb
```

Try the whole pipeline without a GPU (procedural test mesh, clearly
labelled as mock in its provenance):

```bash
seikei generate --image photo.png --backend mock --profile print --out demo.glb
```

## Status and honesty box

- Version 0.1.0. The validation / repair / profile / provenance pipeline is
  complete and covered by the test suite (`pytest`, 38 tests).
- The subprocess contract for real backends is implemented and its error
  handling is tested, but **no real backend has been run on a GPU by this
  project yet** — the development machine has no GPU. First real-hardware
  generation runs are the top roadmap item, ahead of any quality claims.
- The GUI has been import-checked but not yet driven on a real desktop.

## License

MIT. Author: Shizuku Tanaka. Backend models remain under their own
licenses (see the table above); Seikei claims no rights in your outputs.

---

## 日本語の概要

Seikei（成形）は、画像1枚から3Dモデルを**自分のパソコンの中だけで**作る
デスクトップソフトです。素材が外へ出ない、アカウントもクレジットも不要、
生成物には「どのモデル・どのライセンス・どの入力から作ったか」と検証結果が
埋め込まれます。生成そのものは公開モデル（TripoSG、TRELLIS 等、MIT のものが
中心）に任せ、Seikei の仕事は生成後の検証・修復・書き出しプロファイル・
来歴記録です。クラウド生成サービスとの技術比較と設計の根拠は設計文書
（Tripo代替-技術分析と優位性設計）にあります。
