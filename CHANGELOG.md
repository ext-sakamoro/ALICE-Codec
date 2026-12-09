# Changelog

All notable changes to ALICE-Codec will be documented in this file.

## [Unreleased]

### Changed
- CI: 公開文の検査 (`scripts/public_text.sh` / `.github/workflows/public-text.yml` / `scripts/test_public_text.py`) を ALICE-Audit の版にそろえ、検査器の pin を ALICE-Law a5824065 に上げた 枝の最初の push はその push が新しく公開する commit だけを読む
- `pyo3` / `numpy` を 0.23 から 0.30 に上げた (Python 3.9〜3.15、0.23 は 3.13 まで) binding は `py.allow_threads` を `py.detach` に (名前の変更だけ)、安全になった `frame.dims()` の `unsafe` を外した これで dispatch 専用の package integrity (`cargo check --all-features`) も runner の Python 3.14 で build できる
- `FrameDecoder.decode` は呼ぶたびに decoder を作り直さず、保持している decoder を使う (decoder は状態を持たないので結果は同じ)
- CI: `python` job (runner の python3 で `python` feature の clippy と、拡張を debug で build して import する試験、numpy は venv) これまで `python` feature は CI で build されていなかった
- 依存: alice-db 0.7 (展開は上限付きだけ、blob の圧縮値に元の長さを記録、config は `#[non_exhaustive]`) この crate は config を組み立てないので code の変更なし

### Security
- serde / serde_core / serde_derive を 1.0.229 から 1.0.230 へ (1.0.229 が取り下げられた、Cargo.lock、他の依存は動かしていない)
- serde_json を 1.0.157 へ (RUSTSEC-2026-0649 / RUSTSEC-2026-0650、Cargo.lock 1 個、他の依存は動かしていない)
- **`container::list_mp4_boxes` / `list_ebml_elements` が細工された長さで桁あふれしていた** — `offset += total` は overflow check の無い release で wrap し、先頭へ戻った位置から存在しないボックスを列挙した (check のある build では panic) この crate の中と ALICE-* の src に呼び出し元は無い

### Changed
- 依存: alice-crypto を 0.7 に上げた (`std` の API は同じ、0.7 は module ごとの feature を足した版)
- 変異試験の script に時間制限を入れた 時間を超えた変異は process group ごと止めて red に数える
- **Breaking (0.2.0)**: `parse_mp4_box` / `parse_ebml_element` は `Result<Option<_>, ContainerError>`、`list_mp4_boxes` / `list_ebml_elements` は `Result<Vec<_>, ContainerError>` になった 以前は不正な長さで短い一覧を返し、完全な一覧と区別できなかった `ContainerError` は `Truncated` (ヘッダーの途中で終わる) / `InvalidSize` (ISO/IEC 14496-12 §4.2.2 の `size` 2 から 7、`largesize` 16 未満、`uuid` のヘッダーより短い長さ、RFC 8794 §5 の全 0・全 1 の ID と最短でない ID、この parser の上限である幅 9 以上の VINT) / `PastEnd` (本体がデータの外) / `UnknownSize` (RFC 8794 の unknown size は正当だが長さを求めない) `uuid` ボックスの `payload_size` と `data_offset` は 16 バイトの `usertype` を含まない
- CI: `fuzz.yml` の `Run fuzz target` の `continue-on-error` を外し、crash で job を red にする artifact は残す
- CI: `ci.yml` に `cargo test --release --test container_sizes` を足した
- CI: 公開する文面の検査 (`Public text` workflow、`scripts/public_text.sh`) を追加 ALICE-Law の `scripts/public_text_check.py` を `.github/public-text-pin` の revision で取得し、SHA-256 が一致した時だけ使って、HEAD の全 tracked file (path と本文) と送った commit (message・追加行・追加 path) を読む 何も比較できなければ失敗する preflight でも走る
- 依存: alice-det-math を git ALICE-DetMath の branch main + version 0.6 (0.5.2 の rev から)、alice-ml / alice-db を git の branch main + version 0.4 / 0.6 (rev から)、alice-crypto を crates.io の 0.1 から git ALICE-Crypto の branch main + version 0.6、alice-cache を crates.io の 0.2 から git ALICE-Cache の branch main + version 0.2 に変更 crates.io から取る alice-* は 0 件 deny.toml の allow-git に 7 つの repo を、license の例外に alice-serial (alice-db が引く) を追加し、alice-crypto / alice-cache の例外を main の宣言 (LicenseRef-Proprietary) にした
- CI: test と clippy に `std,ml,db,crypto,cache` の段を足し、feature の組合せの検査から ml / db / crypto / cache を外さない (以前は 4 つの bridge を build する job が無かった) `scripts/preflight.sh` を workflow から作り直した

### Added
- 試験 `scripts/test_python_bindings.py`: 登録した名前の export、RGB → YCoCg-R を Malvar の lifting (script に書き下す) と比べ逆変換が厳密に戻ること、encoder / decoder の往復、GIL を外す関数を 8 thread から同時に呼んでも単独の結果と一致することを確かめる 6 本 (試験 0 本は失敗) `src/python.rs` の pyclass 3 型に `align_of <= 16` の compile 時 assert、raw pointer を thread に渡す `SendPtr` / `SendPtrI16` の SAFETY に、有効である理由と書き手が居ない理由を書いた
- `appearance` module: 描画を手本と比べる指標 `linear_from_srgb8` (IEC 61966-2-1) / `lab_from_linear_srgb` (CIELAB、D65 の白は行列による (1, 1, 1) の像) / `delta_e2000` と `delta_e_stats` (平均・nearest rank の 95 パーセンタイル・最大) / `radial_power_spectrum` (平均を引いた画像の power を整数半径の環に集める、半径 min(w, h)/2 まで) / `wasserstein1` (経験分布関数で比べる、件数が違ってよい) / `normal_angle_stats` / `dominant_period` (x 方向) 超越関数はすべて `alice-det-math` を通すので、どの platform でも同じ bit になる 測れない入力 (長さの不一致・比べる物が無い・非有限・長さ 0 の法線・平坦な画像) は数値でなく `Err` を返す oracle は `tests/appearance_oracle.rs`: Sharma ら 2005 の Table 1 (34 組、5e-5 以内、対称)、sRGB の変換 256 値、CIELAB の白・灰・赤、Parseval と cosine ごとに 1 つの環、W1 の閉形式、法線の角度、縞の周期 2-16 `examples/appearance.rs` が生成した 2 つの模様で各指標を示す
- `CodecError::InvalidInput`: `appearance` の指標に測れない入力を渡した時の error

### Fixed
- **`python` feature が compile 不能だった (E0603、publish 済 0.1.3 を含む)** `src/python.rs` が `CodecError` を `crate::pipeline` から import していたが、`pipeline.rs` の `use crate::error::CodecError;` は **private import** なので経由できない (定義元は `src/error.rs`) 定義元から直接 import するよう修正 **`alice-codec 0.1.3` は `python` feature 付きで crates.io に出ているが、その feature では誰も build できない状態だった** 見逃されていた理由は CI が `python` を一度も compile していなかったこと (`cargo hack ... --exclude-features python,ml,db,crypto,cache`、他 job も `$NATIVE_FEATURES` 限定) 新設の `package-integrity` job (`cargo check --all-features`) が初回の compile で検出した 検証: arm64 機 で `cargo check --all-features` が error 0 で完走

### Changed
- CI: package integrity (`cargo package` で作った .crate の隔離 build) を dispatch 専用の `.github/workflows/package-integrity.yml` に移した alice-det-math 0.5.2 / alice-ml 0.4.0 / alice-db 0.6.0 を git の rev で引き、`cargo package` は git の source を落として crates.io で解決するので、これらが crates.io に出るまで通らない (alice-codec は publish = false) 代わりに `scripts/test_git_consumer.py` が sibling の無い場所に置いた tracked tree を consumer から既定の feature・`ml`・`db` で build し、alice-codec と依存が compile された数を確かめる (0 件は失敗) ci.yml の fmt job と preflight で走る alice-* の依存がすべて crates.io から引けるようになったら元に戻す scripts/preflight.sh を現行の生成器で作り直した
- 依存: `alice-det-math` を追加 (git ALICE-DetMath 2d01c63) / `alice-ml` 0.2 (crates.io) → 0.4.0 (git ALICE-ML 6e0dd06) / `alice-db` 0.2.0-beta.2 (crates.io) → 0.6.0 (git ALICE-DB 866b8f1、`CodecMetricsSink::open` が要る `fs` feature 付き) 全 feature で `alice-det-math` は 1 版だけ link される (ML と DB が同じ revision を使う) deny.toml の license 例外は固定した rev の宣言 (LicenseRef-Proprietary) に合わせ、`alice-det-math` と DB が引く `alice-zip` を足した
- CI: 上限の無かった 16 job に `timeout-minutes` を付けた (止まった step は共有 runner を GitHub の上限の 6 時間まで占有しうる) 値は直近の成功した run 10 本の所要時間の最大の 2 倍・中央値の 4 倍の大きい方を 5 分単位に切り上げ、cargo を使う job は最低 15 分 (cache が外れた build のため)、他は最低 10 分 fuzz は 30 分で、`workflow_dispatch` の `duration_seconds` は 1 から 1200 の整数 (先頭の 0 は不可、0 は libFuzzer で無制限になる) でなければ理由を出して止める (それより長い run は build と合わせて上限を超え途中で切れる) 入力は script に埋め込まず `env` で渡す `scripts/workflow_timeouts.py` (試験 `scripts/test_workflow_timeouts.py`、ALICE-LOL と byte 一致) が全 job の上限を検査し、job を 1 つも読めなければ失敗する CI (actionlint job) と preflight で走る
- CI: どの workflow も `ci/**` の branch への push でも走るようにした (`push.branches` に `ci/**` を足した) main に入れる前の commit をその branch で検証するため これまでは main への push と pull request でしか走らず、branch の commit には CI の結果が無かった ci.yml には concurrency を足し、同じ branch に新しい commit が来たら古い run を止める (main では commit ごとに別の group で止めない) path の条件がある workflow (fuzz / security-audit) は従来どおり対象の path が変わった時だけ走る
- Licence: `AGPL-3.0-or-later` → `LicenseRef-Proprietary`

## [0.1.3] - 2026-09-17

### Changed
- README / lib.rs の全称 claim を実態に限定し、各 claim 行に `<!-- claim-test: fn -->` で検証 test を紐付け (strict-eval 検査 1、2026-09-17)

### Added
- `tests/analytic_oracle.rs` — 閉形式 / 独立参照との突合 oracle 15 本: lifting wavelet の完全再構成 (任意 i32 / 奇数長 / 2D) / JPEG2000 5/3 impulse response (T.800 タップ) / Haar pair / 定数・線形・3 次多項式の vanishing moment / f64 lifting 参照 / 2D 分離可能性、rANS の Shannon bound (≤ +2 %) + round-trip + interleaved ≡ scalar、dead-zone 量子化の bin 閉形式、YCoCg-R 可逆 + 灰 ⇒ Co = Cg = 0、PSNR / SSIM 閉形式、pipeline 既定 path (定数 frame ⇒ 定数 + DC bound、quality 単調、quality 100 ≥ 40 dB)、rate control 閉形式
- `EncodedChunk::quant_steps()` — channel 毎に実際に使った量子化 step (encoder が symbol 範囲のため広げた値)
- `CodecError::SymbolOverflow` — `to_symbols` が `|q| > 127` で fail fast (以前は u8 に silent wrap)

### Fixed (oracle 先行 red 8 → 修正、いずれも既存 test 193 本は green のまま壊れていた)
- **wavelet lifting の係数が全て半分** (`coeff · (l + r) / 2¹³`): `cdf97()` は定数 1000 の detail band に −324 が漏れ (vanishing moment 0)、`cdf53()` は update が JPEG2000 の半分、`haar()` は実際には 5/3 filter だった → Q12 係数を近傍和に掛ける法則に統一、5/3 は T.800 と bit-exact (low (−1 2 6 2 −1)/8、high (−1 2 −1)/2)、Haar は pair stencil
- **wavelet 逆変換が `−coeff` で丸め直し** → rounding tie で完全再構成が崩れる (n = 2 で ±1) → forward と同じ delta を減算
- **奇数長 signal の末尾 sample が de/interleave で消失** (0 に置換) → low band 末尾に保持
- **rANS `FrequencyTable::from_histogram`**: 不在 symbol に 1 slot ずつ + 残差を symbol 255 に押し付け → 偏った histogram (wavelet 係数の典型 = 0 が 87 %) で総和が 4096 を超え、symbol 255 の頻度が負に wrap、実 symbol の累積範囲が 4096 を跨いで **round-trip 不能** → 不在 symbol は 0、残差は最頻 symbol が吸収
- **量子化 symbol の u8 wrap**: quality 100 (step 1) で係数 > 127 が `to_symbols` で silent wrap → decode が **6.4 dB PSNR** (quality 70 の 20.9 dB より悪化) → encoder が channel 毎に `step ≥ max|c| / 127` に広げる (header に記録済)、quality 100 は 8-bit 入力で step ≤ 3 = near-lossless (実測 ≥ 40 dB)
- **dead-zone 量子化の再構成 bias**: `⌊(|v| − dz/2)/step⌋` + `q·step` は `[dz, dz/2 + step)` も 0 に落とし、非 0 係数を平均 1 step 分ゼロ側に寄せていた (誤差 ≤ step + dz/2) → bin `[dz + (|q|−1)·step, +step)` の中点再構成、誤差 ≤ step/2 `Quantizer` / `FastQuantizer` / AVX2 path 同法則、`dead_zone ≤ 0` は 1 扱い 既存 test の pin 値 (`dequantize(1) == 8` 等) は法則値に更新

### Changed

- The optional bridges (`alice-ml` / `alice-db` / `alice-crypto` / `alice-cache`)
  are plain crates.io dependencies (`path = "../ALICE-*"` removed); CI no
  longer builds manifest-only sibling stubs, so `cargo audit` / `cargo deny`
  see the real dependency tree. `alice-db` requirement `0.2.0-beta.2`.

### Fixed
- **FFI 17 関数の panic 隔離** (`src/ffi.rs`): 全 `extern "C"` (`const fn` の field 読み出し 3 本を除く) の本体を `ffi_guard(sentinel, || ..)` で包み、panic は host を落とさず sentinel (null / −1.0 / ()) + `alice_codec_last_error()` (新規、`alice_codec_clear_last_error` / `alice_codec_free_error_string` も) で通知 `[profile.release] panic = "abort"` を撤去 (abort では `catch_unwind` が機能しない) release profile で guard test 通過
- **`no_std` build が一度も通っていなかった** (`--no-default-features` で 22 error: `container` の `std::collections::HashMap` / `String` / `Vec`、`ssim` / `quant` / `rate_control` の f64 `mul_add` / `ln` / `exp`) — `src/math.rs` の `FloatExt` trait (`libm` 委譲、`std` 時は不使用) で修正、`container` module は `HashMap` metadata のため `std` 専用に gate (no_std では従来も compile 不能だったので API 影響なし) host rlib / `simd` / bare-metal `thumbv7em-none-eabihf` / `x86_64` cross で build を確認 (`crate-type` に cdylib を含むため `cargo check` では panic_handler / allocator 要求で落ちる、検証は `cargo rustc --crate-type rlib`)
- x86_64 + `simd` の未使用 import 2 件 (`quant::simd` の `use super::*`、`rans` の空 `pub use simd::*`) と `ffi` test の `vec!` 2 件 (CI に clippy が無く未検出)

### Changed
- CI: それまで fmt + actionlint のみだったところに test (default + `std,cli,simd,ffi`) / clippy `--all-targets -D warnings` 2 variant / `no_std` job (rlib + thumbv7em + clippy-driver wrapper) / `msrv` job (`rust-version = 1.87` を `cargo +1.87 check` で実 compile) / `feature-powerset` (cargo-hack、std 固定 depth 2) / doc `-D warnings` を追加、rust-cache

## [0.1.2] - 2026-03-05

### Changed
- `FastQuantizer::new` now returns `CodecError::InvalidQuantStep` instead of misusing `InvalidDimensions`
- Added `// SAFETY:` inline comments to all FFI unsafe blocks
- Updated quality metrics: 155 tests (140 unit + 15 doc-test)
- `const fn` promotion: Quantizer, FastQuantizer, AnalyticalRDO, FrequencyTable, RansEncoder, Wavelet2D/3D, FFI getters
- `mul_add` for numerically stable floating-point in RDO quality mapping
- `Self::` for all `SubBand3D` match arms (clippy `use_self`)
- `map_or` for FFI match→Result patterns (clippy `option_if_let_else`)
- proptest property-based tests: quant (3), wavelet (2), color (2)

### Fixed
- `Cargo.toml` version synced to 0.1.1 (was behind CHANGELOG)

## [0.1.1] - 2026-03-04

### Added
- `ffi` — 20 `extern "C"` FFI functions (Wavelet1D, FrameEncoder, EncodedChunk, Metrics)
- Unity C# bindings (`bindings/unity/AliceCodec.cs`) — 20 DllImport + RAII classes
- UE5 C++ header (`bindings/ue5/AliceCodec.h`) — 20 extern C + RAII wrappers

## [0.1.0] - 2026-02-23

### Added
- `Wavelet1D` / `Wavelet3D` — integer CDF 9/7 lifting (forward / inverse)
- `RansEncoder` / `RansDecoder` — rANS entropy coder with frequency tables
- `YCoCgR` colour-space conversion (RGB ↔ YCoCg-R, lossless integer lifting)
- `QuantEngine` — analytical RDO quantizer with lambda-rate model
- `SubBand3D` enum — named sub-band addressing for 3D wavelet decomposition
- `Segment` / `SegmentHeader` — bitstream framing with magic-number validation
- `MetricsCollector` — encoding statistics (PSNR, bits/voxel, timing)
- `Pipeline` — encode / decode orchestration tying all stages together
- Bridge modules: `ml_bridge`, `db_bridge`, `crypto_bridge`, `cache_bridge`
- `cli` feature — `alice-codec` command-line binary (clap)
- `python` feature — PyO3 + NumPy bindings
- `no_std` compatible core (with `alloc`)
- 121 tests (114 unit + 7 doc-test)
