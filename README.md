# APE Prediction and Beta Convergence

AM（Air Mass）、可降水量 ω、AODから地点別の物理係数 β を推定し、線形物理モデルで説明できないAPE残差をMLPで補正する研究用パイプラインです。元の実データは含めず、合成データで全処理を確認できます。実データの結合・学習スモーク結果は `artifacts/tsukuba_real_smoke/` に、行レベル値を除いた派生成果物として保存しています。

独立Testにおける研究結果と解釈上の注意は [`reports/research_results.md`](reports/research_results.md) にまとめています。

関連リポジトリ：

- [HSR/TSR multi-surface analysis](https://github.com/yukichacha0227-stack/ape-hsr-tsr-multisurface-analysis)
- [Tabular model benchmark](https://github.com/yukichacha0227-stack/ape-tabular-model-benchmark)
- [Transformer baseline](https://github.com/yukichacha0227-stack/ape-transformer-baseline)

## モデル構成

```text
AM, ω, AOD
    │
    ├─ 符号制約付きglobal β
    │      └─ 地点データ量に応じて部分プーリング ── β_local
    │
    └─ APE_beta = β0 + β_AM AM + β_ω ω + β_AOD AOD
                    │
                    └─ r = APE_true - APE_beta
                              │
                              └─ Residual MLP
                                  入力: 時刻、季節、AM、ω、AOD、
                                        APE_beta、β、光学経路項、過去残差
                                           │
                                           └─ r_hat

APE_corrected = APE_beta + clip(gate × r_hat)
```

物理枝とMLP枝には次の安全策があります。

- 既定では `β_AM ≤ 0`、`β_ω ≥ 0`、`β_AOD ≤ 0` を有界最小二乗で課します。
- 地点別βはglobal βへ縮約します。データの少ない地点や学習時に存在しない地点ではglobal βへフォールバックします。
- 残差MLPの訓練用 `APE_beta` は expanding-window OOF で生成し、その時刻より後のAPEをβ推定へ混ぜません。
- train/validation/testは同一時刻の全地点をまとめた時系列分割とし、境界にpurge gapを設けます。
- スケーラーは訓練期間だけでfitします。
- testでは実測APE由来の過去残差を使わず、過去のraw予測残差（訓練残差スケールでclip）だけを再帰入力します。
- 検証期間をAPE真値由来lagなしで再帰rolloutし、補正が有効でなければ `gate=0` として物理モデルだけに戻します。補正値には訓練残差から決めた上限も設けます。

## 必要環境

- Python 3.11または3.12
- Windows / macOS / Linux

PowerShellでの例です。

```powershell
py -3.12 -m venv .venv
& .\.venv\Scripts\python.exe -m pip install --upgrade pip
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

依存を完全固定したい場合は、公式の `uv` を用意して次を実行できます。

```powershell
uv sync --locked --extra dev
```

このPCで `py` や `python` が見つからない場合は、先にPython 3.11/3.12をインストールし、ターミナルを開き直してください。

## 合成データで動作確認

```powershell
& .\.venv\Scripts\python.exe ".\APE予測・ベータ収束.py" --demo --quick
```

`data/demo/` に4入力を生成し、短い学習を行います。合成データは物理的な符号と非線形残差を模したもので、実データ上の性能を示すものではありません。

通常設定（最大300 epoch、early stoppingあり）は次のとおりです。

```powershell
& .\.venv\Scripts\python.exe ".\APE予測・ベータ収束.py" --demo
```

## 実データを使う

### 1. 4ファイルを指定する

`APE予測・ベータ収束.py` 冒頭の4行を編集します。

```python
ape_file = "xxx.pkl"
am_file  = "xxx.csv"
aod_file = "xxx.csv"
w_file   = "xxx.csv"
```

または、ファイルを変更せずCLIで指定できます。

```powershell
& .\.venv\Scripts\python.exe ".\APE予測・ベータ収束.py" `
  --ape-file "C:\data\ape.pkl" `
  --am-file "C:\data\am_folder" `
  --aod-file "C:\data\aod.csv" `
  --w-file "C:\data\omega.csv"
```

### 2. データ契約を設定する

`config/default_config.yaml` で、各ファイルの日時列・値列・地点列・タイムゾーンを設定します。完全一致する安全な別名（`Datetime`, `APE`, `AM`, `AOD`, `Omega`, `Station`など）は自動解決できますが、候補が0件または複数件なら停止します。

このリポジトリには、つくばの実データ構成に合わせた `config/tsukuba_config.yaml` も同梱しています。データ本体やフォルダ構成は変更しません。

単地点で地点列がない場合も、地点名をファイル名から推測しません。

```yaml
data:
  ape:
    datetime_column: Datetime
    value_column: APE
    station_column: null
    constant_site_id: Tsukuba
    timezone: Asia/Tokyo
    unit: eV
    trusted_pickle: true  # 既定false。信頼できる自作ファイルだけ明示的に許可

  am:
    # 外側フォルダーを指定し、必要なCSV系列だけを再帰的に選択できる
    file_glob: "**/*MET*.csv"
    csv_skiprows: 1
    datetime_column: null
    date_column: Date
    time_column: Time
    value_column: AM
    station_column: SiteName
    timezone: Asia/Tokyo
    datetime_format: "%Y/%m/%d %H:%M"
    allow_24_hour_time: true
    encoding: cp932
    unit: dimensionless

  aod:
    datetime_column: time
    value_column: TOTEXTTAU
    constant_site_id: Tsukuba
    timezone: UTC
    unit: dimensionless

  omega:
    datetime_column: time
    value_column: TQV
    constant_site_id: Tsukuba
    timezone: UTC
    unit: kg/m2
```

注意点は次のとおりです。

- pickleは読み込み時にコードを実行し得るため、自分で作成した信頼できるファイルだけを使ってください。
- joblib圧縮PKLはmimetypeを自動推測しません。`pickle_loader: joblib`を指定し、dict内のDataFrameは`pickle_object_key`で明示的に選びます。
- ディレクトリ入力は元CSVを変更せず、`file_glob`に一致するCSVだけを決定的順序で結合します。列名または列順が1ファイルでも異なれば停止し、ファイル別と集約SHA-256をmanifestに残します。
- `allow_24_hour_time: true`は分離した日付＋時刻列の厳密な`24:00`だけを翌日`00:00`に変換し、変換件数をmanifestに記録します。
- naive datetimeには元のタイムゾーン指定が必須です。MERRA-2をUTC、NEDOをJSTとして扱う場合は別々に明示します。
- APEを結合の左表とし、既定では `direction: backward` です。許容時間はAMが15分、AOD/ωが70分で、各採用ソース時刻と時間差を保存します。
- AODとωの採用時刻が既定で5分を超えて異なると停止します。
- 欠測によりAODとωが異なる大気状態を参照する行は、既定では停止します。`atmosphere_inconsistency_policy: drop`を明示した場合のみ除外し、件数をmanifestに残します。
- AODの観測波長を `aod_wavelength_nm` に記録してください。未指定でも学習できますが、異なる製品・波長の `β_AOD` を直接比較できません。
- NEDO品質フラグを使う場合は `quality_column` と `allowed_quality_values` を明示します。たとえば `Remark` の1と2だけなら `[1, 2]` です。
- 負のAOD/ω、0以下のAM/APE、無限値、未宣言の非数値はclipせずエラーにします。

## 出力

実験ごとに `outputs/<UTC timestamp>/` を作ります。

| ファイル | 内容 |
|---|---|
| `resolved_config.yaml` | 実際に使った全設定 |
| `data_manifest.json` | 入力SHA-256、列対応、単位、時刻範囲、match率・時間差 |
| `split_manifest.json` | 時系列分割、purge、未知地点 |
| `beta_model.json` | global/site β、標準化情報、solver収束状態 |
| `beta_coefficients.csv` | β値、反復回数、optimality、条件数、符号制約境界 |
| `residual_mlp.pt` | MLPのstate dictと訓練データfitのスケーラー |
| `model_bundle.json` | β/MLP/補正ゲートを結ぶ推論メタデータ |
| `correction_safeguard.json` | gate、補正上限、検証改善量 |
| `training_history.csv` | epoch別train/validation loss |
| `predictions.csv` | APE_true、APE_beta、残差補正、APE_corrected |
| `metrics.csv` / `metrics.json` | MAE、RMSE、R²、MBE、Durbin–Watson、残差lag-1相関 |
| `prediction_quality.json` | 物理範囲逸脱率、補正量、clip到達率、global β fallback率 |
| `run_manifest.json` | Python/依存版、seed、device、実行時間、既知の制約 |
| `figures/` | 散布図、時系列、残差、β、学習履歴 |

指標はbeta-onlyとbeta+MLPを、全体・地点別・季節別に保存します。最終判断ではR²だけでなく、MAE/RMSE、残差自己相関、βの符号・安定性、補正量が物理枝を支配していないかを併せて確認してください。

## テスト

```powershell
& .\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
& .\.venv\Scripts\python.exe -m pytest -q -m "not slow"
& .\.venv\Scripts\python.exe -m pytest -q -m "slow"
```

通常テストは、日時・地点の結合、曖昧列、pickle信頼フラグ、β符号と式、未知地点fallback、残差lagの地点分離、時系列分割、補正ゲートを確認します。slowテストは合成4ファイルの読込から学習・保存までを通します。

## 研究上の解釈と限界

- `β_local` は地点ごとの自由なOLSではなく、global βへ部分プーリングした推定値です。サンプル数が少ない地点ほどglobalへ寄るため、改善性・堅牢性を優先しています。
- βの符号制約は既知の物理傾向を表しますが、「物理的妥当性の証明」ではありません。係数が境界0へ張り付く、条件数が大きい、補正MLPが大きい場合は、共線性・単位・時刻結合・モデル不足を再確認してください。
- β枝の符号制約は、MLP補正後のAPE全体の単調性までは保証しません。最終的な研究評価ではAM/ω/AODの反実仮想摂動による符号違反率も確認してください。
- 単地点データで確認できるのは時系列汎化です。地点汎化を主張するには複数地点を用い、leave-one-site-out評価を追加する必要があります。
- 過去残差はオンラインの1ステップ先予測では観測値を使えますが、全国一括推論では取得できません。この実装のvalidation/testはraw予測残差を再帰利用し、対象期間の実測APEを入力しません。30分を超える観測ギャップでは履歴をresetします。
- MLP訓練では訓練期間内の過去残差を使います。validationのearly stoppingは残差履歴を0/missingとして行い、gate選択と保存評価はAPE真値由来lagなしの再帰予測です。testのAPEは評価専用です。
- 実測APEと `APE_beta` は明確に別列で保持します。将来の発電量予測へ渡す物理特徴量は `APE_beta` または、運用条件を満たす場合の `APE_corrected` です。
- βの「収束」を研究結果として示す場合は、solver成功だけでなく、年ブロックbootstrap信頼区間、年・季節別安定性、符号境界への張り付きも評価してください。

## 主なコード

```text
APE予測・ベータ収束.py       CLI・4入力パス
config/default_config.yaml   データ契約・学習条件
src/ape_beta/data.py         厳格な読込・検証・merge_asof
src/ape_beta/physics.py      β推定・部分プーリング・OOF
src/ape_beta/features.py     時刻・季節・物理・残差lag特徴
src/ape_beta/model.py        残差MLP・再帰推論・保存/復元
src/ape_beta/evaluation.py   指標・残差診断・補正ゲート
src/ape_beta/pipeline.py     学習から成果物保存まで
tests/                       単体・統合・リーク防止テスト
```

## 保存モデルでAPEを予測する

学習済みrun directoryと新しいAM/AOD/ωだけを渡せます。APE真値ファイルは不要です。AMの時刻列を推論アンカーとして、保存βと残差MLPを復元します。

```powershell
& .\.venv\Scripts\python.exe ".\APE予測・ベータ収束.py" `
  --predict-model-dir ".\outputs\20260713T000000_000000Z" `
  --am-file "C:\data\future_am.csv" `
  --aod-file "C:\data\future_aod.csv" `
  --w-file "C:\data\future_omega.csv" `
  --prediction-output ".\ape_predictions.csv"
```

予測CSVには `ape_beta`、`residual_correction`、`ape_corrected`、適用したβを保存し、隣に入力ハッシュ・地点・補正条件を含むmanifestを作成します。未知地点はglobal βへフォールバックします。
