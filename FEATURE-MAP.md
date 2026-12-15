# Seikei 機能地図（FEATURE-MAP）

## 2026-12-15 の変更点

CLI の既定エンジンとデスクトップ版の生成エンジンは CPU で動く `seikei`。透過 PNG または単色背景の写真で `seikei generate --image front.png --out model.glb --preview model.html` を実行する。右側面は `--side right.png`、明暗の浮き彫りは `--mode relief` で指定する。奥行きの倍率は `--depth`（0.1〜2、既定 1）、解像度は `--resolution`（48〜144、既定 96）。TripoSR は選択・実行対象外。

GUI は `seikei-app` →「正面画像を選ぶ」→「3Dを回転表示」→「このモデルをGLBで保存」。入力画像や設定を変えると試作結果を破棄する。「生成してGLBを保存」で直接書き出すこともできる。台帳への記録はGLB保存時のみ。初期サイズは 860×620。出力先の既定は Blender。macOS で `pytest -q` を実行し 80 件合格。

「回転体」（`--mode lathe`）は瓶や缶の正面写真から輪郭を回転させ、上下を閉じた形を作る。正面1枚の場合は各行の両端から背面の色を推定する。Ultraでは直線部分の面数を抑え、輪郭の変化が大きい位置に細かく面を配置する。取っ手などの隙間を検出した場合は位置を表示し、「立体」で回転表示してから保存し直せる。

「回転体」でUltraを有効にすると「背面を追加…」（`--back`）で裏ラベルを指定できる。正面と同じ高さ、照明で真後ろから撮影し、左右反転せずに指定する。正面の輪郭に合わせて背面写真の行ごとに幅と中心を調整し、両端の色を正面につなぐ。GLBの生成記録には背面画像のSHA-256と `back_fill`（写真なら `photo`、推定なら `edge_colors`）を残す。

側面の継ぎ目では輪郭の少し内側から色を取り、首や胴の幅に合わせて背面のグラデーションを調整する。片側だけにある短い印刷の伸びを抑え、両端に共通する細い帯を残す。輪郭ぎりぎりの模様は補正で薄くなる場合がある。

白に近い背景で撮った正面写真1枚では、輪郭の中心が片側にずれる位置と背景の色から、取っ手の内側の影を推定する。「回転体」では白いラベルや反射による輪郭内部の欠けと、瓶底から張り出す薄い接地影も補正する。背景と同じ色の無地のラベルや明るい台座で誤判定した場合は、透過PNGで輪郭を指定できる。

立体モードは正面に加え、右側面（`--side`）、背面（`--back`）、左側面（`--left`）、上面（`--top`）、底面（`--bottom`）を任意で指定できる。被写体の正面が右側面写真では左、左側面では右、上面では下、底面では上を向くように撮る。各方向の輪郭が重なる範囲から形状を求め、通常は頂点色、Ultraでは面の向きに合う写真を使う。未撮影の面では反対側の文字が反転して見える場合がある。

「Ultra」（`--ultra`）で元写真をGLBにテクスチャとして埋め込む。「TiktokSys用に書き出す」（`--tiktoksys 新規フォルダ`）はUltraを有効にし、縦長画像3枚とキャラクター台帳を生成する。

立体モードでUltraを有効にして写真を追加すると「Ultraで追加写真の色を揃える」を選べる。CLIの `--match-colors` はUltraを自動で有効にする。写真に共通して写る曲面から正面を基準にRGBの倍率を求め、補正した方向を表示する。十分な対応点がない写真は元の色を使う。GLBの生成記録に `parameters.color_gains` として倍率を保存する。

以下は変更前の測定記録。旧版の既定値、画面、テスト件数を含む。

測定日: 2026-12-14。測定したコードは base commit `72e02a904187787990eb0b4acaea4cd4e297aff6`（`Seikei 0.1.0`）と同一の作業ツリー。数値は、この lane の GPU なし Linux 環境で実走した値か、現行コードに書かれた定数だけを記す。実機確認できていないものは「未確認」または「未検証」と明記する。

## 1. 機能一覧

Seikei は GUI アプリであると同時に CLI / Python パッケージでもある。UI に要素 id は無いため、GUI の識別子は Tkinter widget を保持する属性名とハンドラ名を記す。

| 機能 | 到達方法 / 入口 | 操作対象の識別子 | 備考 |
|---|---|---|---|
| CLI 全体・版表示 | `seikei --version` | `seikei.cli:main`, `__version__` | 実測出力は `Seikei 0.1.0`。 |
| backend 一覧と VRAM 適合表示 | `seikei models` | `_cmd_models`, `BACKENDS`, `recommend`, `best_vram_gb` | GPU 検出は `nvidia-smi` 依存。この lane では `none found` と表示された。 |
| backend 環境の準備 | `seikei install <backend>` | `_cmd_install`, `install_backend`, `env_dir_for`, `env_python` | 現行実装が直接行うのは分離 venv の作成。重み取得の実挙動は未確認（CLI メッセージでは初回生成時または backend README を案内）。 |
| 画像から GLB 生成 | `seikei generate --image <画像> --backend <id> --profile <id> --out <file.glb>` | `_cmd_generate`, `run_pipeline` | 既定: `--backend triposg`, `--profile blender`, `--seed 0`。検証不合格なら export せず `PipelineError`。 |
| GLB 再検証と来歴表示 | `seikei verify <file.glb>` | `_cmd_verify`, `load_mesh`, `validate_mesh`, `extract_provenance` | 検証合格で終了コード 0、不合格で 1。来歴が無い GLB でも検証は行う。 |
| desktop GUI | `seikei-app` | `seikei.app:main`, `SeikeiApp` | 1 ウィンドウで画像選択・backend/profile 選択・生成・ログ表示を行う。実デスクトップ上の操作は未検証。 |
| GUI での画像選択 | `Choose image…` ボタン | `SeikeiApp._choose_image`, `image_label` | ファイルダイアログの表示拡張子は `*.png *.jpg *.jpeg *.webp *.bmp`。CLI 側では Seikei 本体が形式を検査しない。 |
| GUI での backend/profile 選択 | 2 つの読み取り専用コンボボックス | `backend_var`, `profile_var`, `SeikeiApp._backend_changed` | backend 変更時にライセンス警告を `warning` label へ表示する。 |
| GUI での生成 | `Generate verified GLB…` ボタン | `generate_btn`, `SeikeiApp._generate`, `SeikeiApp._done`, `SeikeiApp._failed` | 生成は worker thread。結果と修復内容を `log` に表示する。 |
| GPU 検出 | CLI / GUI 起動時、Python API | `detect_gpus`, `best_vram_gb`, `GpuInfo` | NVIDIA GPU のみを対象に `nvidia-smi` を 10 秒 timeout で呼ぶ。検出失敗はエラーではなく「不明」。 |
| backend registry / 推薦 | Python API、CLI `models` | `BACKENDS`, `get_backend`, `recommend` | 6 件。`recommend` は mock を推薦しない。VRAM・重みサイズは upstream 登録値であり、この lane で実測したものではない。 |
| mock backend | `--backend mock`、Python API | `MockBackend` | 入力画像ハッシュから決定論的に変形した icosphere を作るテスト/デモ用。実生成器ではない。 |
| 実 backend 実行 adapter | 実 backend 選択時 | `SubprocessBackend`, `Backend`, `BackendUnavailable` | 分離環境の Python で `python -m seikei_runners.<id>` を実行する設計。GPU 実機での生成は未検証。環境未作成の `triposg` をこの lane で実行した場合は終了コード 1 で「environment is not installed yet」と表示された。 |
| 生成 pipeline | Python API `from seikei.pipeline import run_pipeline` | `run_pipeline`, `GenerationResult`, `PipelineError` | 生成 → 検証 → 修復 → profile 適用 → 再検証 → GLB 化 → provenance 埋め込み → ledger 追記。 |
| mesh 検証 | Python API、`seikei verify`、生成 pipeline | `validate_mesh`, `ValidationReport`, `CheckResult` | 常時 7 件の check、watertight かつ winding consistent の場合に `valid_volume` を追加。検査名は「上限と定数」参照。 |
| mesh 自動修復 | 生成 pipeline | `repair_mesh`, `MAX_FILL_HOLE_FRACTION` | 重複頂点・重複面・退化面・未参照頂点・winding/normal・小さい穴だけを扱う。実行した修復は必ず文字列で報告する。 |
| export profile | `--profile <id>`、Python API | `PROFILES`, `get_profile`, `apply_profile` | Blender / Unity / Unreal / 3D print / raw の 5 件。単位スケールと面数 budget を適用する。 |
| GLB 入出力 | Python API、生成/verify pipeline | `mesh_to_glb_bytes`, `load_mesh`, `inject_provenance`, `extract_provenance` | glTF binary v2。provenance は `asset.extras.seikei` に入る。 |
| provenance / 台帳 | 生成 pipeline、Python API | `build_record`, `append_ledger`, `ledger_path`, `sha256_file`, `sha256_bytes`, `SCHEMA` | schema は `seikei.provenance/1`。既定 ledger は `~/.seikei/ledger.jsonl`、`SEIKEI_HOME` で変更可能。 |

## 2. 核の流れ: 最初の成功まで

### 実測値（CLI + mock backend）

条件: パッケージと依存関係はインストール済み、有効な PNG 入力は用意済み、GPU なし、`SEIKEI_HOME` は一時 directory。操作数には入力画像作成やパッケージ install を含めない。

| 操作 | 実行内容 | 実測結果 |
|---:|---|---|
| 1 | `seikei generate --image photo.png --backend mock --profile print --out demo.glb --seed 3` | 終了コード 0。`demo.glb` が作られ、642 vertices / 1280 faces / validation PASSED。repairs は空。ledger に 1 行追加。 |
| 2（確認のみ、成功には不要） | `seikei verify demo.glb` | 終了コード 0。8 検査すべて `ok`、embedded provenance を表示。 |

したがって、mock backend での最初の export 成功は **1 コマンド**、export 後の再確認まで含めると **2 コマンド**。実測した GLB は 25,256 bytes、入力 PNG の SHA-256 は `c37ef6332483f232b2a9d17e8734d5262758a881edd5d728ea42850bc02c7925`、provenance 中の `output_sha256` は `fa00872557c2f7a9159791ddf35fb8acfc0a6eb939cf400a15c36d6500876f4e` だった。これらのハッシュは再現用手順の入力が同一なら再測できるが、成功判定そのものではない。

### 設計上の値（実 backend、未検証）

GPU 実機で backend 環境が未作成の場合、コード上の最少経路は次の **2 コマンド**と読める。

1. `seikei install triposg`
2. `seikei generate --image <画像> --backend triposg --profile <id> --out <file.glb>`

ただし実 backend はこの project では一度も GPU 実機で実行されていないため、所要時間・ダウンロード量・成功率は **未検証**。`seikei models` は選択確認のための任意操作であり、必須操作には数えていない。

### 設計上の値（GUI、未検証）

実デスクトップで駆動していないため操作数は未検証。コード上、GPU なし環境で mock を選ぶ最少経路は「`seikei-app` 起動」「Choose image…」「ファイルダイアログで画像確定」「backend コンボボックスを開く」「mock を選択」「Generate verified GLB…」「保存ダイアログで保存先確定」の **7 操作**と数えられる。OS のファイルダイアログ操作を何操作と数えるかで値は変わるため、実測値ではなく設計上の目安である。

## 3. 上限と定数

### backend registry の登録値

| backend id | 種別 | VRAM 登録値 | 重み登録値 | license / 注意 |
|---|---:|---:|---:|---|
| `triposg` | shape | 8.0 GB | 6.0 GB | MIT |
| `triposr` | textured | 6.0 GB | 1.6 GB | MIT |
| `trellis` | textured | 16.0 GB | 5.0 GB | MIT |
| `trellis2` | textured | 24.0 GB | 16.0 GB | MIT。依存 component に別 license がある旨の警告あり。 |
| `hunyuan3d21` | textured | 29.0 GB | 14.0 GB | Tencent Hunyuan 3D 2.1 Community License。OSI license ではなく、EU/UK/Korea や 100 万 MAU 超に関する警告あり。`explicit_opt_in=True`。 |
| `mock` | shape | 0.0 GB | 0.0 GB | MIT。実生成器ではない。 |

これらは `models.py` の registry に記録された upstream 情報であり、ダウンロード実測値ではない。実 backend の生成品質・速度・実 VRAM 使用量は未確認。

### export profile の定数

| profile id | unit | `scale_from_meters` | `max_faces` | `require_watertight` |
|---|---|---:|---:|---|
| `blender` | meter | 1.0 | 2,000,000 | false |
| `unity` | meter | 1.0 | 500,000 | false |
| `unreal` | centimeter | 100.0 | 2,000,000 | false |
| `print` | millimeter | 1000.0 | 5,000,000 | true |
| `raw` | meter | 1.0 | 2,147,483,647 (`2**31 - 1`) | false |

`max_faces` 超過は validation check `within_face_budget` の失敗として追加され、export しない。Unity の 500,000 はコード注記上「実用的な per-asset budget」であって engine 上限ではない。

### その他の定数・既定値

| 定数 / 既定値 | 値 | 意味 |
|---|---:|---|
| `RUNNER_TIMEOUT_S` | 3600 秒（60 分） | 実 backend runner subprocess の timeout。 |
| `MAX_FILL_HOLE_FRACTION` | 0.05 | boundary edge 数が全 edge 数の 5% 以下の場合だけ hole filling を試みる。大きな開口部は形状を invent するため埋めない。 |
| `--seed` | 0 | CLI generate の既定 seed。 |
| `--backend` | `triposg` | CLI generate の既定 backend。 |
| `--profile` | `blender` | CLI generate の既定 profile。 |
| GUI 初期 backend / profile | `triposg` / `blender` | `StringVar` の初期値。 |
| GUI window size | `640x520` | `SeikeiApp` の初期 geometry。 |
| GPU 検出 timeout | 10 秒 | `nvidia-smi` 呼び出し timeout。 |
| GLB version | 2 | `glbio` が受理・生成する glTF binary version。 |
| provenance schema | `seikei.provenance/1` | `asset.extras.seikei` に埋め込む record schema。 |
| 既定 ledger | `~/.seikei/ledger.jsonl` | `SEIKEI_HOME` 指定時は `<SEIKEI_HOME>/ledger.jsonl`。 |
| 既定 backend env | `~/.seikei/envs/<backend>` | `SEIKEI_HOME` 指定時は `<SEIKEI_HOME>/envs/<backend>`。 |

### validation check 名

`validate_mesh` が常に作る 7 件: `nonempty`, `finite_vertices`, `no_degenerate_faces`, `no_duplicate_faces`, `manifold_edges`, `watertight`, `winding_consistent`。mesh が watertight かつ winding consistent の場合だけ `valid_volume` が追加される。`require_watertight=False` では非 watertight は失敗ではなく報告、`print` profile では失敗になる。

### provenance 上の注意

`output_sha256` は provenance 埋め込み前の GLB payload に対する hash。埋め込み後の最終ファイル bytes とは一致しない設計であることが `pipeline.py` のコメントに明記されている。入力画像自体は record に入らず、ファイル名と SHA-256 だけが入る。

## 4. 確かめ方

### テスト全走

```bash
pip install -e . pytest
pytest -q
```

この lane では `.venv/bin/python -m pytest -q` を実行し、**30 件中 30 件合格**だった。地図追加前に `tests/` を grep し、リポジトリ内ファイル一覧や `FEATURE-MAP.md` の有無を固定する不変条件は見つからなかった（見つかった `out.exists()` は生成物の存在確認であり、リポジトリ構成の固定ではない）。

### CLI の最初の成功を再測定する

ユーザー home を汚さないよう一時的な `SEIKEI_HOME` を使う。次の Python 片は、この lane の実測に使った 64x64 PNG（赤い円）を作る手順である。Pillow は project dependency に含まれる。

```bash
tmp=$(mktemp -d)
python - <<'PY' "$tmp/photo.png"
import sys
from PIL import Image, ImageDraw
img = Image.new("RGB", (64, 64), (240, 240, 240))
d = ImageDraw.Draw(img)
d.ellipse((12, 12, 52, 52), fill=(180, 40, 40))
img.save(sys.argv[1])
PY
SEIKEI_HOME="$tmp/home" seikei generate \
  --image "$tmp/photo.png" --backend mock --profile print \
  --out "$tmp/demo.glb" --seed 3
SEIKEI_HOME="$tmp/home" seikei verify "$tmp/demo.glb"
wc -l "$tmp/home/ledger.jsonl"
```

`generate` の終了コードと出力行、頂点数・面数・validation、`verify` の各 check、ledger 行数を数え直す。mock backend は入力ハッシュと seed に対して決定論的だが、画像内容を変えればハッシュと変形パラメータは変わる。

### 識別子の実在確認

次のような検索で、地図に書いた識別子が現行コードに残っているか確認する。

```bash
rg 'run_pipeline|validate_mesh|repair_mesh|apply_profile|inject_provenance|extract_provenance|install_backend|SubprocessBackend|MockBackend|SeikeiApp' src/seikei
rg '_cmd_models|_cmd_generate|_cmd_verify|_cmd_install' src/seikei/cli.py
rg 'MAX_FILL_HOLE_FRACTION|RUNNER_TIMEOUT_S|PROFILES|BACKENDS|SCHEMA' src/seikei
```

### 定数の再確認

backend の VRAM / 重み / license は `src/seikei/models.py` の `BACKENDS`、profile の上限と倍率は `src/seikei/profiles.py` の `PROFILES`、修復上限は `src/seikei/repair.py` の `MAX_FILL_HOLE_FRACTION`、runner timeout は `src/seikei/backends/subprocess_backend.py` の `RUNNER_TIMEOUT_S` を読み直す。README の説明と差異が出た場合は、地図では現行コードの値を優先し、差異を備考へ書く。

### 未検証部分の確認方法

- GUI: 実デスクトップで `seikei-app` を起動し、「2. 核の流れ」の操作数を数え直す。import 済みだけでは実測とみなさない。
- 実 backend: GPU 実機で `seikei install triposg` → `seikei generate` を行い、ダウンロード量、VRAM、時間、成功率を記録する。現状はすべて未検証。
- 画像形式: GUI の filter と実 backend が受け付ける形式は別問題。各 backend runner 実装後に実ファイルで確認する。
