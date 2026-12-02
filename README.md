# LightGBM-rs

A pure-Rust reimplementation of [Microsoft LightGBM](https://github.com/microsoft/LightGBM)
gradient boosting, built as a Cargo workspace on [CubeCL](https://github.com/tracel-ai/cubecl)
for CPU and GPU (ROCm / CUDA) compute.

**Numerical contract:** for identical inputs and configuration, outputs match C++
LightGBM 4.6 to within ~1e-6 absolute using `f32` end-to-end. The CPU path
(`cubecl-cpu`, f64 fold) is the deterministic anchor and is bit-exact with the C++
reference where the algorithm permits (binning, serial tree learner).

> Status: pre-1.0, under active development. APIs may change.

## Workspace layout

| Crate | Purpose |
|---|---|
| `lgbm` | High-level facade: `Dataset` / `Booster` |
| `lgbm-core` | `Config` (parameters, aliases, defaults), shared types, errors |
| `lgbm-dataset` | Feature binning and binned storage |
| `lgbm-compute` | CubeCL kernels (histograms, split finding, partitioning) |
| `lgbm-treelearner` | Serial tree learner |
| `lgbm-objective` / `lgbm-metric` | Objectives (gradients/hessians) and evaluation metrics |
| `lgbm-boosting` | GBDT boosting loop |
| `lgbm-model` | Tree / model text format I/O |
| `lgbm-python` | Python bindings (`lightgbm_rs`), mirrors the `lightgbm` API — see its [README](crates/lgbm-python/README.md) |
| `oracle-harness` | Parity tests against captured C++ LightGBM outputs (not published) |
| `xtask` | Developer tooling for capturing C++ oracles (not published) |

## Building

Requires Rust 1.95+ (pinned in `rust-toolchain.toml`).

```bash
cargo build --release
cargo test --workspace
```

The first build downloads an LLVM bundle (via `tracel-llvm-bundler`, used by the
`cubecl-cpu` JIT backend) from GitHub releases, so network access is required.

GPU backends are opt-in Cargo features (`rocm`, `cuda` on the `lgbm` crate); the backend is chosen at runtime from
`device_type`.

### Patched CubeCL

The workspace `[patch.crates-io]` points `cubecl-common` and `cubecl-llvm` (both
0.11.4) at `vendor/`. `cubecl-common` carries an env-gated performance lever
(`CUBECL_DEVICE_INLINE`) and is byte-for-byte upstream behavior otherwise.
`cubecl-llvm` disables upstream's automatic `a*b±c → fma` fusion on the CPU target
only, which keeps the cubecl-cpu anchor bit-exact with the C++ reference. Downstream
users of published crates get upstream CubeCL.

## License

MIT — see [LICENSE](LICENSE). LightGBM is © Microsoft Corporation, MIT-licensed.
