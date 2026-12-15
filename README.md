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
rounds horizontal spans of the silhouette when only the front or front and
back are available. A side, top or bottom view supplies depth. Seikei
intersects the aligned silhouettes, so a circular lid can give a tin its
round cross-section even when the front and side look rectangular.
Relief uses the front image alone and maps brightness to height on a flat back.

For a bottle or tin, choose **回転体** (`--mode lathe`) and supply a
straight-on photo of the upright object. Seikei revolves its outline,
closes the top and bottom, and estimates the unseen rear color from the
edges of each row. It assumes a solid object with circular sections at
`--depth 1`. Ultra preserves label detail and uses fewer rings on straight
sections. If a handle or opening splits the outline, choose **「立体」で回転表示**
to retry in rounded mode and inspect the result before saving.

For a separate rear label, enable **Ultra** and choose **背面を追加…**
(`--back`). Take the rear photo upright from directly behind with the
same lighting and camera height. Leave the photo in its original orientation.
Seikei fits each rear row to the front outline and blends the edges into
the front colors. The front photo determines the shape.

In **立体** mode, start with the front and add any of these views. Photograph
each face straight on, with consistent lighting and minimal perspective.
Keep the vertical views upright. Seikei crops each view around the subject.

| View | CLI | Orientation |
|---|---|---|
| Right | `--side` | Front toward the left edge |
| Back | `--back` | Upright, viewed from behind |
| Left | `--left` | Front toward the right edge |
| Top | `--top` | Front toward the bottom edge |
| Underside | `--bottom` | Front toward the top edge |

```bash
seikei generate --image front.png --side right.png --out solid.glb
seikei generate --image bottle.png --mode lathe --ultra --out bottle.glb --preview bottle.html
seikei generate --image bottle.png --mode lathe --ultra --back rear.png --out labeled.glb
seikei generate --image front.png --side right.png --back back.png --left left.png \
  --top top.png --bottom bottom.png --ultra --out tin.glb --preview tin.html
seikei generate --image art.png --mode relief --depth 0.6 --out relief.glb
```

### Ultra and TiktokSys

Choose **Ultra（写真の質感を保持）** or pass `--ultra` to embed a photo
texture (up to 2048 pixels per source's long edge) in a nonmetallic PBR
material. Geometry resolution still controls shape. Each triangle uses the
closest facing view. Missing directions can reuse an opposite photo, so
lettering there may appear mirrored. Silhouettes cannot capture hidden
recesses. Roughness and lighting are approximations.

For photos taken at different exposures, enable Ultra, add a view, then
select **Ultraで追加写真の色を揃える**. The CLI flag `--match-colors` enables
Ultra automatically. Seikei estimates an RGB correction for each photo from
shared surfaces, using the front as the reference. A side view can connect
the front to the back. Flat colors and sharp corners may give too little
overlap. In that case Seikei keeps the original colors. The GLB records the
applied multipliers in `parameters.color_gains`.

```sh
seikei generate --image front.png --side side.png --top top.png --match-colors --out tin.glb
```

**TiktokSys用に書き出す…** automatically enables Ultra. Choose a parent
folder for a new pack of three 1080×1920 PNG views and a character ledger.
Keep the pack in place for ledger use because the paths are absolute.
The CLI takes a new pack name and also saves the GLB.

```sh
seikei generate --image photo.png --out product.glb --tiktoksys shots
# TiktokSys main
tiktoksys produce "商品紹介" --bg-dir shots --text-y 0.36 --publish draft
# TiktokSys with the character provider
tiktoksys run "商品紹介" --asset-provider character --characters shots/characters.json --renderer ffmpeg
```

### Demo

Try the whole pipeline without a GPU (procedural test mesh, clearly
labelled as mock in its provenance):

```bash
seikei generate --image photo.png --backend mock --profile print --out demo.glb
```

## Status and honesty box

- Version 0.1.0. The validation / repair / profile / provenance pipeline is
  complete and covered by the test suite (`pytest`, 80 tests).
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
