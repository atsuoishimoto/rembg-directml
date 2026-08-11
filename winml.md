# Windows ML サポート メモ

作業メモ（2026-08-11 時点）。

## 現状の実装

- extras `winml`: `onnxruntime-windowsml` + `windowsml`（いずれも win32 限定）。
  他の onnxruntime 系パッケージ（cpu/gpu/rocm/dml）とは import 名が同じため同居不可。
- `rembg/winml.py`: WinML 関連コードを集約。
  - `winml_ort_installed()`: `onnxruntime-windowsml` の有無（`importlib.metadata`、遅延 + キャッシュ）。
    `windowsml` の有無はモジュールグローバルの try-import で判定。両者は別パッケージなので別々に見る。
  - `register_eps()`: インストール済み EP のみ ORT に登録（ダウンロードはしない）。プロセスごとに一度。
  - `list_eps()` / `download_eps()`
- `BaseSession.__init__`: `winml_ort_installed()` なら
  `set_provider_selection_policy(MAX_PERFORMANCE)` で EP 自動選択（`providers=[]` で作成）。
  それ以外は従来チェーン（CUDA → DML → ROCm → OpenVINO → CPU）。
- `rembg e`: EP のダウンロード。`rembg e --list` で一覧と状態表示。

## 検証で分かったこと

検証環境: Windows 11 build 26200 / RTX 4060 Ti / Intel i7-14700F

- EP のダウンロードは Windows Update 経由。**WU が一時停止中だと
  `0x80073D3B`「製品が適用できないか、見つかりません」で失敗する**（約 6 秒で返る。
  ローカル判定ではなく配信サービスへの照会結果）。WU 再開後は成功。
- この機種でカタログから取得できた EP: OpenVINO、NvTensorRT-RTX（115 秒）、WebGPU。
  WebGPU は `library_path` が相対パスで返り ORT が解決できないため登録スキップ。
- `ort.get_device()` は onnxruntime-windowsml / onnxruntime-directml とも `"CPU-DML"`。
  windowsml ビルドの `build_and_package_info.package_name` は `'onnxruntime-directml'`
  （実体は DirectML ビルド + WinML 統合）で、モジュール内省ではフレーバーを区別できない。
- import 時の警告 `Init provider bridge failed.` は、windowsml ホイールが
  `onnxruntime_providers_shared.dll`（CUDA/TRT の従来型動的ロード用）を同梱しないため。無害。

## 性能（birefnet-general, 928MB）

| 構成 | セッション作成 | 推論 1 枚 |
|---|---|---|
| WinML ポリシー（NvTensorRT-RTX 選択） | 80 秒（**毎プロセス**） | 0.4–0.8 秒 |
| DML 明示指定 | 4.5 秒 | 2.4–3.8 秒 |
| （u2net の場合の参考: ポリシー 7.6 秒 / DML 1.0 秒） | | |

- 80 秒は TensorRT-RTX の JIT コンパイル。**プロセスをまたいでキャッシュされない**。
- サーバー・大量バッチなら回収できるが、CLI で数枚処理する用途では実用に耐えない。
- 回避策（暫定、README 記載済み）: `providers=["DmlExecutionProvider", "CPUExecutionProvider"]`
  を明示、CLI は `-x '{"providers": [...]}'`。

## 次の実装予定: 透過的コンパイルキャッシュ

「キャッシュがなければ DML にフォールバック」案は不採用。
それでは dml extra と変わらず winml の存在価値（TRT の推論速度、NPU 対応、DirectML legacy 後の後継）がなくなる。
選択ポリシーは維持し、コンパイル結果を永続化する。

1. `rembg/winml.py` にキャッシュ機構
   - 置き場: `~/.u2net/<モデル名>.compiled-<key>.onnx`。
     key は登録済み EP の (名前, バージョン) から作るハッシュ。EP 更新で key が変わり自動再コンパイル。
     同一モデルの古い key のキャッシュは削除。
   - `ort.ModelCompiler` でコンパイル。出力がない EP もあるので、その場合は元モデルにフォールバック。
   - コンパイル中は「one-time, may take minutes」の旨を表示。
2. `BaseSession.__init__` WinML パス: キャッシュがあればロード、なければコンパイル + 保存してから使用。
3. `rembg d` 拡張: ダウンロード後、WinML 利用可能なら事前コンパイルまで行う。

留意点:
- ディスク消費はモデルと同等程度増える（birefnet で約 1GB）。
- コンパイル済みモデルはマシン固有（EP・GPU・ドライバ依存）。
- `sam` セッションは独自 `__init__`（常に CPU、本家由来）のため対象外。
