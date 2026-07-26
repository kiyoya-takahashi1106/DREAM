# DREAM Stage 1：Pretrained Model実装仕様

## 1. Stage 1の目的と実装範囲

DREAMのStage 1では、後続のPSS・PAS計算に使用するマルチモーダル分類器を事前に学習する。DREAM論文では、この分類器を「Pre-trained Model」と呼び、そのbackboneとしてCorrKDを採用している。

DREAM Figure 2では、Text・Audio・Visualの元特徴をそれぞれConv1Dへ入力し、共通の200次元へ射影した特徴を、Missing Modality Generation ModuleとPre-trained Modelの両方へ渡す構造として解釈する。

したがって、Stage 1では次の処理をまとめて学習対象とする。

**MOSI元特徴 → 欠損処理 → モダリティ別Conv1Dで200次元化 → CorrKD backbone相当のTransformer処理 → Concat → Global Average Pooling → 感情分類**

CorrKD全体に含まれるTeacher–Student構造、SCD、CPD、RCDなどの知識蒸留処理は、今回のStage 1には含めない。実装対象は、DREAMでPSS・PASを計算するために必要な分類backboneのみとする。

論文との対応は次のとおり。

| 実装内容 | 参照箇所 |
|---|---|
| Pre-trained ModelとしてCorrKD backboneを使用 | DREAM Implementation Details |
| 元特徴をConv1Dへ通して共通次元へ変換 | DREAM Figure 2 |
| embedding dimensionを200に設定 | DREAM Appendix A.2 |
| Conv1D、位置埋め込み、Transformer、Concat、GAP、FCという構造 | CorrKD Modality Representation Fusion |
| 欠損モダリティをゼロベクトルへ置換 | DREAM・CorrKDの欠損設定 |
| Adam、MOSIのlearning rate `1e-4`、batch size 32、30epoch | DREAM Appendix A.2 |

ただし、以下はDREAM論文から確定できない。

- Conv1Dのkernel size
- Transformerの層数
- FFN次元
- dropout
- activation
- 位置埋め込み方式
- Pre-trained Model専用のlearning rate
- Stage 1の具体的な欠損率
- 欠損パターンのサンプリング確率

これらは再現実装上の仮設定として、コマンドライン引数から変更可能にする。論文に記載された値と、実装上決めた値を混同しないこと。

## 2. 入力データと次元

MOSIのword-level aligned済み特徴を使用する。Datasetは200次元へ変換せず、元データに含まれる特徴次元を維持して返す。

CorrKDと同じ特徴セットを使用する場合は、TextがGloVe 300次元、AudioがCOVAREP 74次元、VisualがFacet 35次元になると想定される。ただし、これらをモデル内へ固定値として直接書かず、データ読み込み時に実際の特徴次元を取得する。

| 変数 | Shape | 内容 |
|---|---:|---|
| `text` | `[B, T, d_t]` | Text特徴 |
| `audio` | `[B, T, d_a]` | Audio特徴 |
| `visual` | `[B, T, d_v]` | Visual特徴 |
| `valid_mask` | `[B, T]` | 実データ位置がTrue、PaddingがFalse |
| `modality_mask` | `[B, 3]` | Text・Audio・Visualの利用可否 |
| `label` | `[B]` | MOSIの二値分類ラベル |
| `sample_id` | 長さB | サンプル識別子 |

各記号の意味は次のとおり。

- `B`：batch size
- `T`：バッチ内でPaddingした後の最大単語数
- `d_t`：Textの元特徴次元
- `d_a`：Audioの元特徴次元
- `d_v`：Visualの元特徴次元

Datasetは各サンプルの可変長特徴を返し、CollateFnがバッチ内最大長に合わせてPaddingする。

Text・Audio・Visualはword-level aligned済みなので、同一サンプル内では3モダリティの系列長を一致させる。系列長が一致していないデータを検出した場合は、黙って切り詰めず、データ構造を確認する。

実装開始時には`data/MOSI/`を確認し、次をログへ表示する。

- 実際のファイル名
- ファイル形式
- train・validation・testのサンプル数
- Text・Audio・VisualのShape
- Text・Audio・Visualの実際の特徴次元
- ラベルのShape
- ラベルの最小値・最大値
- ラベル分布
- 各モダリティの系列長が一致しているか

データを確認せずに、ファイル名、辞書キー、特徴次元、split構造を推測してハードコードしない。

## 3. 欠損データの生成

欠損処理はPretrained Model内部へ直接埋め込まず、`utils/missing_mask.py`で行う。

学習スクリプトが欠損パターンを選択し、元特徴へゼロマスクを適用してからモデルへ渡す。

Audio欠損の場合は、次の処理を行う。

| 入力 | 欠損後 |
|---|---|
| `text: [B,T,d_t]` | 変更なし |
| `audio: [B,T,d_a]` | 全要素0 |
| `visual: [B,T,d_v]` | 変更なし |
| `modality_mask` | `[1,0,1]` |

`valid_mask`は単語位置のPaddingを表すため、Audioが欠損しても変更しない。

`valid_mask`と`modality_mask`は役割が異なる。

- `valid_mask`：時間位置が実データかPaddingかを表す
- `modality_mask`：モダリティ全体が利用可能か欠損しているかを表す

サポートするモダリティパターンは次の8種類とする。

| パターン | Text | Audio | Visual | 用途 |
|---|---:|---:|---:|---|
| `TAV` | 1 | 1 | 1 | 完全入力 |
| `TA` | 1 | 1 | 0 | Visual欠損 |
| `TV` | 1 | 0 | 1 | Audio欠損 |
| `AV` | 0 | 1 | 1 | Text欠損 |
| `T` | 1 | 0 | 0 | Textのみ |
| `A` | 0 | 1 | 0 | Audioのみ |
| `V` | 0 | 0 | 1 | Visualのみ |
| `EMPTY` | 0 | 0 | 0 | Shapley Value用の空集合 |

`EMPTY`はStage 1の通常学習には含めず、推論時の動作確認および将来のPSS・PAS計算用として扱う。

学習時の欠損率はDREAM論文に明記されていないため、モデル内へ固定しない。`train_stage1.sh`から指定可能にする。

| 引数 | 内容 |
|---|---|
| `--missing_policy complete_only` | 完全な`TAV`だけで学習 |
| `--missing_policy mixed_inter` | 完全データとInter-modal欠損を混合 |
| `--missing_rate` | 欠損サンプルの割合 |
| `--custom_subset_probabilities` | 欠損パターンごとの重み。未指定時は`TA・TV・AV・T・A・V`を等重みで扱う |

初期の独自設定として`missing_rate=0.5`を使用する場合は、次の分布とする。

- 50%：`TAV`
- 残り50%：`TA・TV・AV・T・A・V`から均等にサンプリング

この場合、各欠損パターンの全体に占める割合は約8.33%となる。

この50%という値は論文値ではなく、各モダリティ部分集合に対して予測できるPretrained Modelを作るための実装上の設定である。仕様書、ログ、checkpoint、resultへ独自設定であることを記録する。

Intra-modal missingはStage 1の初期実装には含めない。ただし、後から時間位置単位のマスクを追加できるように、`missing_mask.py`のインターフェースはInter-modal専用に固定しすぎない。

## 4. Stage 1モデルのアーキテクチャ

モデル全体は次の要素から構成する。

- 3つのModality Projector
- 3つのPositional Encoding
- 3つのModality-specific Transformer Encoder
- Feature Concatenation
- Masked Global Average Pooling
- Classification Head

全体の処理順は次のとおり。

**欠損済み元特徴 → Conv1Dで200次元化 → 位置情報追加 → モダリティ別Transformer → 特徴次元でConcat → Masked GAP → Linear分類**

全体の次元変化は次のとおり。

| 処理 | Text | Audio | Visual |
|---|---:|---:|---:|
| 元特徴 | `[B,T,d_t]` | `[B,T,d_a]` | `[B,T,d_v]` |
| Conv1D後 | `[B,T,200]` | `[B,T,200]` | `[B,T,200]` |
| Positional Encoding後 | `[B,T,200]` | `[B,T,200]` | `[B,T,200]` |
| Transformer後 | `[B,T,200]` | `[B,T,200]` | `[B,T,200]` |

3モダリティをConcatした後は`[B,T,600]`、Masked Global Average Pooling後は`[B,600]`、最終分類出力は`[B,2]`となる。

### 4.1 Modality Projector

Text・Audio・Visualは、それぞれ独立したConv1Dを持つ。

| モジュール | 入力 | 出力 |
|---|---:|---:|
| `text_conv` | `[B,T,d_t]` | `[B,T,200]` |
| `audio_conv` | `[B,T,d_a]` | `[B,T,200]` |
| `visual_conv` | `[B,T,d_v]` | `[B,T,200]` |

PyTorchの`Conv1d`は`[B, channel, T]`を受け取る。そのため、各入力を`[B,T,d_m]`から`[B,d_m,T]`へtransposeしてConv1Dへ渡し、出力を`[B,200,T]`から`[B,T,200]`へ戻す。

暫定設定は次のとおり。

| 設定 | 初期値 |
|---|---:|
| `out_channels` | 200 |
| `kernel_size` | 3 |
| `stride` | 1 |
| `padding` | 1 |

`kernel_size=3、stride=1、padding=1`とすることで系列長`T`を維持する。

kernel sizeはDREAM論文に明記されていないため、CLI引数から変更可能にする。

200次元化はDataset側ではなく、このConv1Dで行う。

### 4.2 Positional Encoding

Conv1D後の各モダリティ特徴`[B,T,200]`へ位置情報を加える。

Text・Audio・Visualで位置埋め込みを共有せず、各モダリティ専用に持たせる。

初期実装ではsinusoidal positional encodingを使用する。ただし、CorrKDおよびDREAMでは固定式か学習可能方式かが明記されていないため、次を切り替え可能にする。

- `sinusoidal`
- `learned`

位置埋め込み加算前後でShapeは`[B,T,200]`のまま変化しない。

Positional Encodingの最大系列長は、MOSIデータの最大`T`を確認した上で決定する。データを確認せずに必要以上に大きな値を固定しない。

### 4.3 Modality-specific Transformer Encoder

Text・Audio・Visualごとに、パラメータを共有しない独立したTransformer Encoderを用意する。

| モジュール | 入力 | 出力 |
|---|---:|---:|
| `text_encoder` | `[B,T,200]` | `[B,T,200]` |
| `audio_encoder` | `[B,T,200]` | `[B,T,200]` |
| `visual_encoder` | `[B,T,200]` | `[B,T,200]` |

このTransformerはモダリティ間の融合ではなく、各モダリティ内部の単語・時間位置間の関係を処理するために使用する。

暫定設定は次のとおり。

| 設定 | 初期値 |
|---|---:|
| `d_model` | 200 |
| `nhead` | 10 |
| `num_layers` | 1 |
| `dim_feedforward` | 800 |
| `dropout` | 0.1 |
| `activation` | GELU |
| `batch_first` | True |
| `norm_first` | False |

`nhead=10`はCorrKDのMOSI設定を参考にし、200が10で割り切れるため採用する。

`num_layers・dim_feedforward・dropout・activation・norm_first`はDREAM論文に明記されていないため、CLI引数から変更可能にする。

Transformerには`src_key_padding_mask=~valid_mask`を渡し、Padding位置をSelf-Attentionの対象から除外する。

`valid_mask`はTrueが有効位置である一方、PyTorchの`src_key_padding_mask`はTrueが無視する位置である。そのため反転が必要になる。

3つのTransformerは、初期実装ではパラメータを共有しない。

### 4.4 FusionとTemporal Pooling

3つのTransformer出力を、同じ単語位置ごとに特徴次元方向へConcatする。

- Text：`[B,T,200]`
- Audio：`[B,T,200]`
- Visual：`[B,T,200]`

Concat後は次になる。

`joint_sequence: [B,T,600]`

Concatする次元は最後の特徴次元であり、時間方向`T`ではない。

その後、時間方向`T`に対してMasked Global Average Poolingを行う。

Padding位置を平均から除外し、有効単語位置だけを平均する。

入力と出力は次のとおり。

- 入力：`[B,T,600]`
- mask：`[B,T]`
- 出力：`[B,600]`

出力を`joint_representation`とする。

実装上は、`valid_mask`を`[B,T,1]`へ拡張して`joint_sequence`へ掛ける。その後、時間方向に合計し、有効単語数で割る。

有効要素数が0の場合にNaNが発生しないよう、分母は最小値1でclampする。

### 4.5 Classification Head

`joint_representation:[B,600]`を`Linear(600,2)`へ入力し、`logits:[B,2]`を出力する。

初期実装は1層のLinearのみとする。

DREAMおよびCorrKDの記述からMLPの詳細を確定できないため、根拠なくReLU、Dropout、複数Linear層を追加しない。

Softmaxは分類Loss前には適用しない。CrossEntropyLossには生の`logits`を渡す。

PSS・PAS計算時に確率が必要な場合のみ、評価処理側で次を計算する。

`probabilities = softmax(logits, dim=-1)`

## 5. forwardの契約

`PretrainedModel.forward`は、欠損処理済みの次の値を受け取る。

| 引数 | Shape |
|---|---:|
| `text` | `[B,T,d_t]` |
| `audio` | `[B,T,d_a]` |
| `visual` | `[B,T,d_v]` |
| `valid_mask` | `[B,T]` |
| `modality_mask` | `[B,3]`。任意 |

`modality_mask`はデバッグやログには利用できるが、ゼロ化そのものはモデル外で完了させる。

forwardの処理順は次のとおり。

**欠損済み元特徴 → モダリティ別Conv1D → Positional Encoding → モダリティ別Transformer → 特徴次元でConcat → Masked GAP → Linear分類**

戻り値は辞書形式とする。

| 戻り値 | Shape | 用途 |
|---|---:|---|
| `logits` | `[B,2]` | CrossEntropyLossと予測 |
| `joint_representation` | `[B,600]` | 分類前の融合表現 |
| `joint_sequence` | `[B,T,600]` | Pooling前の融合系列 |
| `text_representation` | `[B,T,200]` | Text Encoder出力 |
| `audio_representation` | `[B,T,200]` | Audio Encoder出力 |
| `visual_representation` | `[B,T,200]` | Visual Encoder出力 |

`probabilities`はモデル内部で常に返す必要はない。推論ヘルパーまたは評価処理側で`logits`から計算する。

通常の学習では`logits`だけをLoss計算に使用するが、後続のStage 2やデバッグで中間表現を利用できるようにする。

## 6. 学習仕様

Stage 1のLossは二値分類のCrossEntropyLossのみとする。

Stage 1では次を使用しない。

- PSS
- PAS
- KL divergence
- Missing Modality Generation
- Modality-aware Masked Fusion
- DREAM本体の最終Loss
- CorrKDのTeacher–Student distillation
- SCD
- CPD
- RCD

DREAMのMOSI設定を優先した初期値は次のとおり。

| 項目 | 初期値 | 根拠 |
|---|---:|---|
| Optimizer | Adam | DREAM Appendix A.2 |
| Learning rate | `1e-4` | DREAMのMOSI設定 |
| Batch size | 32 | DREAM Appendix A.2 |
| Epochs | 30 | DREAM Appendix A.2 |
| Embedding dimension | 200 | DREAM Appendix A.2 |
| Loss | CrossEntropyLoss | 二値分類 |
| Checkpoint基準 | Validation weighted F1 | MOSI評価 |
| Seeds | 5個 | DREAMの実験設定 |

Pre-trained ModelだけにCorrKDのlearning rateを使ったかどうかはDREAM論文に書かれていない。そのため、初期値はDREAMの`1e-4`とし、比較用に別のlearning rateをCLIから指定可能にする。

Scheduler、weight decay、gradient clipping、early stoppingは論文に明記されていない。

初期実装では次とする。

| 項目 | 初期値 |
|---|---:|
| Scheduler | なし |
| Weight decay | 0 |
| Gradient clipping | なし |
| Early stopping | なし |

ただし、CLI引数から変更できる構造にしてよい。

各epochでは、次の順番で処理する。

1. Datasetから元特徴とラベルを取得する
2. 学習時のみ欠損パターンをサンプリングする
3. 欠損対象モダリティをゼロ化する
4. Pretrained Modelへ入力する
5. `logits:[B,2]`を得る
6. CrossEntropyLossを計算する
7. backwardする
8. Optimizerを更新する
9. epoch終了後にValidationを行う
10. Validation weighted F1が改善した場合にcheckpointを保存する

Validation時の欠損条件は、学習時のランダム性によって結果が変わらないようにする。基本的には`TAV`でbest checkpointを判定し、必要に応じて固定された欠損条件の平均も別途ログへ記録する。

どのValidation指標をbest checkpoint判定へ使用するかは、実装内で明示する。

checkpointには、モデル重みだけでなく次を保存する。

- Text・Audio・Visualの元入力次元
- embedding dimension
- Conv1D設定
- Positional Encoding設定
- Transformer設定
- Classification Head設定
- ラベル変換設定
- 欠損ポリシー
- 欠損率
- subset sampling設定
- seed
- epoch
- Validation loss
- Validation Accuracy
- Validation macro F1
- Validation weighted F1

Conv1DはPre-trained Modelへ入力する200次元特徴を作る処理でもあるため、Stage 1のcheckpointには3つのConv1Dを必ず含める。

## 7. MOSIラベル

MOSIの元ラベルは連続sentiment scoreなので、Dataset側で二値ラベルへ変換する。

モデルの`num_classes`は初期設定で2とする。

scoreが0のサンプルはMultiBenchのMOSI分類ローダーに合わせ、negative側として扱う。

| 値 | 処理 |
|---|---|
| `negative` | scoreが0以下をnegativeとする |

学習・Validation・testで同じルールを使用する。

ラベルポリシーはcheckpoint、log、resultへ保存する。

Dataset読み込み時に、変換前と変換後のラベル分布をログへ表示する。

## 8. ファイル構成と既存プロジェクトの踏襲

今回の実装では、過去プロジェクト`kiyoya-takahashi1106/PSYCHOLOGY-ERC`の構成、命名、学習スクリプトの書き方を優先して踏襲する。

PSYCHOLOGY-ERCと同様に、ルートに学習・評価スクリプトとShellスクリプトを置き、`model/`へモデル、`utils/`へ共通処理を分離する。

ただし、実データとDataset実装は明確に分離する。

- 実データ：`data/`
- Datasetクラス：`dataset/`

想定構成は次のとおり。

    DREAM/
    ├── data/
    │   └── MOSI/
    ├── dataset/
    │   └── mosi_dataset.py
    ├── model/
    │   └── pretrained_model.py
    ├── utils/
    │   ├── collate_fn.py
    │   ├── missing_mask.py
    │   └── utility.py
    ├── logs/
    │   ├── train/
    │   └── test/
    ├── runs/
    │   └── train/
    ├── saved_models/
    ├── results/
    │   ├── train/
    │   └── test/
    ├── train_stage1.py
    ├── test_stage1.py
    ├── train_stage1.sh
    ├── test_stage1.sh
    └── stage1.md

各パスの責務は次のとおり。

| パス | 責務 |
|---|---|
| `data/MOSI/` | MOSIの実データのみを配置する |
| `dataset/mosi_dataset.py` | MOSI特徴、ラベル、split、sample IDの読み込み |
| `utils/collate_fn.py` | 可変長系列のPaddingと`valid_mask`生成 |
| `utils/missing_mask.py` | 欠損パターン生成とモダリティのゼロ化 |
| `utils/utility.py` | seed固定、評価指標、実験名生成などの共通処理 |
| `model/pretrained_model.py` | Stage 1のPretrained Model |
| `train_stage1.py` | Stage 1の学習、Validation、log、checkpoint、result保存 |
| `test_stage1.py` | checkpoint読み込み、欠損パターン別のtest評価 |
| `train_stage1.sh` | ハイパーパラメータ、複数seed、ログパスの管理 |
| `test_stage1.sh` | 評価対象checkpoint、複数seed、ログパスの管理 |
| `logs/` | 標準出力と標準エラーを保存したテキストログ |
| `runs/` | TensorBoardイベント |
| `saved_models/` | Validationで最良となったcheckpoint |
| `results/` | 学習結果・test結果をJSON形式で保存 |
| `stage1.md` | 本仕様書 |

`data/MOSI/`には実際のデータファイルだけを置く。Pythonコードを置かない。

`data/MOSI/`に置くファイル名や内部形式は、実際に存在するデータを確認して決定する。データ形式を確認せずに、`train.pkl・valid.pkl・test.pkl`などの名前を仮定しない。

`dataset/mosi_dataset.py`は、Text・Audio・Visualを元の特徴次元のまま返す。

Dataset内では次を行わない。

- 200次元化
- Conv1D
- Transformer処理
- 欠損パターンのランダム生成
- モデルforward
- 評価指標計算

`model/pretrained_model.py`の内部は、必要に応じて次のクラスへ分けてよい。

- `ModalityProjector`
- `PositionalEncoding`
- `ModalityEncoder`
- `PretrainedModel`

ただし、小規模なStage 1実装なので、ファイルを細かく分けすぎない。

## 9. PSYCHOLOGY-ERCのtrain.pyを基準にした実験管理

`train_stage1.py`は、新しく独自の実験管理方式を設計するのではなく、PSYCHOLOGY-ERCの`train.py`をベースに実装する。

特に、次の構造を既存の`train.py`から引き継ぐ。

- `argparse`による設定の受け取り
- 実行開始時の全引数表示
- seed固定
- deviceの決定
- DatasetとDataLoaderの作成
- epoch単位のtrain処理
- epoch単位のValidation処理
- `tqdm`による進捗表示
- `SummaryWriter`によるTensorBoard記録
- Validation指標が改善した場合のみbest checkpointを保存
- `exp_name`とseedを使った保存先の統一
- 学習後にbest checkpointを使用して評価する流れ

同じ設定の異なるseedは同じ`exp_name`を共有し、保存先の末尾だけを`seed<seed>`で分ける。

`exp_name`には、少なくとも次を含める。

- learning rate
- embedding dimension
- attention head数
- Transformer layer数
- FFN次元
- dropout
- Conv1Dのkernel size
- missing policy
- missing rate
- zero label policy

ただし、`exp_name`が長くなりすぎる場合は、PSYCHOLOGY-ERCの命名方法を優先して短縮する。

### 9.1 Log

テキストログの保存方法は、PSYCHOLOGY-ERCの`train.sh`と同じ方式を使う。

`train_stage1.sh`で複数seedをループし、次の形式で標準出力と標準エラーをseedごとのファイルへ保存する。

`python -u train_stage1.py ... 2>&1 | tee <log_path>`

保存先は次に統一する。

| 種類 | 保存先 |
|---|---|
| 学習テキストログ | `logs/train/MOSI/<exp_name>/seed<seed>.log` |
| 評価テキストログ | `logs/test/MOSI/<exp_name>/seed<seed>.log` |
| TensorBoard | `runs/train/MOSI/<exp_name>/seed<seed>/` |

TensorBoardへ次を記録する。

| タグ | 内容 |
|---|---|
| `Loss/Train` | epoch単位の平均train loss |
| `Loss/Validation` | epoch単位の平均Validation loss |
| `Metrics/Validation/Accuracy` | Validation Accuracy |
| `Metrics/Validation/MacroF1` | Validation macro F1 |
| `Metrics/Validation/WeightedF1` | Validation weighted F1 |
| `LearningRate` | 現在のlearning rate |

通常ログには次を表示する。

- 実行引数
- 使用device
- seed
- データ件数
- 元ラベル分布
- 二値化後のラベル分布
- Text・Audio・Visualの入力次元
- 最大系列長
- モデルのtrainable parameter数
- 各epochのtrain loss
- 各epochのValidation loss
- Accuracy
- macro F1
- weighted F1
- best checkpointが更新されたか
- checkpoint保存先

欠損学習を行う場合は、各epochで実際に選択された`TAV・TA・TV・AV・T・A・V`の件数もログへ出す。

### 9.2 Checkpoint

Checkpointの保存パスとbest更新処理は、PSYCHOLOGY-ERCの`train.py`を参考にする。

保存先は次とする。

`saved_models/MOSI/best_<exp_name>/seed<seed>.pth`

best checkpointは、Validation weighted F1が最高値を更新した場合のみ上書きする。

保存する内容は次のとおり。

| キー | 保存内容 |
|---|---|
| `model_state_dict` | Conv1Dを含むPretrained Model全体の重み |
| `optimizer_state_dict` | Optimizerの状態 |
| `epoch` | 保存されたepoch |
| `best_weighted_f1` | 最高Validation weighted F1 |
| `validation_loss` | 保存時のValidation loss |
| `validation_accuracy` | 保存時のValidation Accuracy |
| `validation_macro_f1` | 保存時のmacro F1 |
| `args` | 実行時の全CLI引数 |
| `input_dims` | `d_t・d_a・d_v` |
| `model_config` | Conv1D、位置埋め込み、Transformer、Classifierの設定 |
| `missing_config` | 欠損ポリシー、欠損率、subset sampling |
| `zero_label_policy` | MOSIの0ラベル処理 |
| `seed` | seed |

`test_stage1.py`はcheckpoint内の設定を読み取り、学習時と同じ入力次元、モデル構成、ラベル処理を再構成する。

CLI引数とcheckpoint内設定が矛盾した場合は、勝手に一方を選ばずエラーにする。

### 9.3 Result

PSYCHOLOGY-ERCの`test.py`を基準に、保存モデルを使用して予測を集計し、Accuracy、macro F1、weighted F1、クラス別F1を計算する。

PSYCHOLOGY-ERCには構造化された結果ファイルの保存がない場合、JSON保存を今回追加する。

学習終了時には次へ保存する。

`results/train/MOSI/<exp_name>/seed<seed>.json`

保存内容は次とする。

- seed
- best epoch
- best Validation loss
- best Validation Accuracy
- best Validation macro F1
- best Validation weighted F1
- 実行引数
- 入力特徴次元
- モデル設定
- 欠損設定
- checkpointパス

test実行後は次へ保存する。

`results/test/MOSI/<exp_name>/seed<seed>.json`

JSONには、`TAV・TA・TV・AV・T・A・V・EMPTY`のパターンごとに次を保存する。

- Accuracy
- macro F1
- weighted F1
- クラス別F1
- 正解ラベル分布
- 予測ラベル分布
- サンプル数

`EMPTY`はforwardと予測分布のみ保存し、Accuracy・F1の主要比較には含めない。

複数seedの評価完了後は、次を生成する。

`results/test/MOSI/<exp_name>/summary.json`

`summary.json`には、各欠損パターンについて次を保存する。

- seed別の値
- 平均
- 標準偏差

また、`TA・TV・AV・T・A・V`の6欠損条件を平均したweighted F1も保存する。

## 10. 評価仕様と実装完了条件

`test_stage1.py`では、同じcheckpointを次の8条件でforwardする。

- `TAV`
- `TA`
- `TV`
- `AV`
- `T`
- `A`
- `V`
- `EMPTY`

`EMPTY`はPSS・PASのShapley計算に備えた動作確認用であり、分類性能の主要評価には含めない。

各条件について、次を記録する。

- Accuracy
- weighted F1
- macro F1
- クラス別F1
- 正解ラベル分布
- 予測ラベル分布
- サンプル数

また、`TA・TV・AV・T・A・V`の6欠損条件の平均weighted F1も出力する。

完全入力の性能だけでなく、各部分集合で予測が極端に崩れていないことを確認する。

PSS・PASは複数のモダリティ部分集合の予測差から計算するため、完全入力だけ高精度でも十分ではない。

次を満たしたらStage 1実装完了とする。

- MOSI読み込み時にsplit数と各モダリティの実次元をログへ表示する
- Datasetが元特徴次元を維持し、200次元を仮定していない
- Conv1D後の3モダリティがそれぞれ`[B,T,200]`
- Positional Encoding後がそれぞれ`[B,T,200]`
- Transformer後もそれぞれ`[B,T,200]`
- Concat後が`[B,T,600]`
- Masked GAP後が`[B,600]`
- logitsが`[B,2]`
- 8種類のモダリティパターンすべてでforwardできる
- 全モダリティがゼロでもNaNが発生しない
- Padding量を変えても有効部分が同じなら出力が大きく変化しない
- 32件程度の小規模データでoverfitできる
- Validation weighted F1が最良のcheckpointを保存できる
- 保存checkpointを読み込み、test結果を再現できる
- seedごとにlog、checkpoint、resultを分離できる
- 同じseedと設定で結果を再現できる
- モデルのtrainable parameter数をログへ表示できる
- 論文にない仮設定がCLI引数から変更できる

Shapeを確認する単体テストまたはデバッグ処理も用意する。

少なくとも、1バッチについて次のShapeをassertする。

| 変数 | 期待Shape |
|---|---:|
| `text` | `[B,T,d_t]` |
| `audio` | `[B,T,d_a]` |
| `visual` | `[B,T,d_v]` |
| `text_representation` | `[B,T,200]` |
| `audio_representation` | `[B,T,200]` |
| `visual_representation` | `[B,T,200]` |
| `joint_sequence` | `[B,T,600]` |
| `joint_representation` | `[B,600]` |
| `logits` | `[B,2]` |

## 11. ShellスクリプトとCodexへの明示的な実装指示

`train_stage1.sh`はPSYCHOLOGY-ERCの`train.sh`をベースにする。

Shellスクリプト先頭にハイパーパラメータをまとめ、`EXP_NAME`を生成し、seedをループしながら学習ログを`tee`で保存する。

`train_stage1.sh`が管理する主な値は次とする。

| 設定 | 初期値 |
|---|---:|
| Dataset | `MOSI` |
| Seeds | 5個。値はShell側で指定 |
| Number of classes | 2 |
| Epochs | 30 |
| Batch size | 32 |
| Learning rate | `1e-4` |
| Embedding dimension | 200 |
| Attention heads | 10 |
| Transformer layers | 1 |
| FFN dimension | 800 |
| Dropout | 0.1 |
| Conv kernel size | 3 |
| Missing policy | `mixed_inter`または`complete_only` |
| Missing rate | 0.5または0.0 |
| Subset sampling | `uniform` |
| Positional Encoding | `sinusoidal` |
| Zero label policy | 実装前に確認した値 |

各seedについて、`train_stage1.py`が正常終了した場合だけ`test_stage1.py`を実行する。

学習に失敗した場合に、以前の実験で保存された古いcheckpointを誤って評価しないようにする。

`test_stage1.sh`は学習を行わず、既存checkpointだけを複数seedについて評価する。

評価ログは次へ保存する。

`logs/test/MOSI/<exp_name>/seed<seed>.log`

Codexは次の方針を必ず守ること。

> `kiyoya-takahashi1106/PSYCHOLOGY-ERC`を参照し、特に`train.py`、`test.py`、`train.sh`、`test.sh`の構造をベースに実装すること。log、TensorBoard、checkpoint、result、exp_name、seed管理を新しく別方式で設計しないこと。既存プロジェクトの流れを維持し、DREAM Stage 1用のDataset、Pretrained Model、欠損処理、評価指標へ差し替えること。

> `data/`にはMOSIの実データだけを置き、Dataset実装は`dataset/mosi_dataset.py`へ置くこと。データファイルとPythonコードを同じディレクトリへ混在させないこと。

> `train_stage1.py`はPSYCHOLOGY-ERCの`train.py`をベースにし、引数処理、seed固定、DataLoader、train・Validationループ、TensorBoard、best F1更新、checkpoint保存を踏襲すること。ただし、今回のbest判定はValidation weighted F1とすること。

> `test_stage1.py`はPSYCHOLOGY-ERCの`test.py`をベースにし、予測の収集と評価指標の計算を踏襲すること。その上で、8種類のモダリティ条件を評価する処理を追加すること。

> 実装前に`data/MOSI/`を確認し、実際のファイル名、データ構造、split、Text・Audio・VisualのShape、ラベル形式を特定すること。確認できない値を推測してハードコードしないこと。

> 仕様と実際のデータ、論文、既存プロジェクトのコードが矛盾した場合は、勝手に補完せず、どの箇所が矛盾しているかを示してユーザーへ確認すること。

> 特に、MOSIのファイル形式、0ラベルの扱い、学習時欠損率、Validation時の欠損条件、Transformerの未記載設定については、未確認のまま実装を確定しないこと。

> DREAM Figure 2の解釈に従い、元特徴はモダリティ別Conv1Dで200次元化してからPretrained ModelのTransformer処理へ渡すこと。Datasetが最初から200次元特徴を返すと仮定しないこと。

> Stage 1ではCorrKDのTeacher–Student、SCD、CPD、RCDを実装しないこと。今回実装するのは、PSS・PAS算出に利用するPretrained Modelの分類backboneである。

> 実装完了後は、変更したファイル、採用した仮設定、論文から確定できなかった設定、実行方法、保存されるlog・checkpoint・resultのパスを報告すること。
