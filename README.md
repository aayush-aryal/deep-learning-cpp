# A Small Language Model from Scratch (C++ and Rust)

A deep learning framework written from scratch in C++, used to build and train a small GPT-style language model on Shakespeare. No PyTorch, no math libraries: tensors, automatic differentiation, every transformer layer, the optimizer and training loop are all hand-written. A C API exposes the engine, and a Rust command-line tool drives training and text generation.

Senior project, Computer Science, Luther College.

```
ROMEO:
But I have tave I lie?

LEONTES:
Pompey, but more.

Second Murderer:
I am thousand still with admired shall heard
```

_Output of the largest model (612K parameters) after 20,000 training steps._

---

## What it does

The model is a **character-level language model**: given some text, it predicts the next character, one at a time. Trained on [Tiny Shakespeare](https://github.com/karpathy/char-rnn) (about 1.1 million characters, 65 distinct characters), it learns to write text that looks like a Shakespeare play, with speaker names, line breaks and mostly real words, without understanding meaning.

## Features

**Engine (C++)**

- N-dimensional strided tensors with broadcasting
- Reverse-mode automatic differentiation (each op records a backward node; gradients accumulate)
- Ops: add, multiply, matmul (batched), ReLU, sum/max along an axis, softmax (numerically stable), reshape, permute/transpose, gather
- Every op's gradient verified against finite differences

**Model**

- Token embedding and sinusoidal positional encoding
- Pre-norm transformer blocks: LayerNorm → causal multi-head self-attention → residual → LayerNorm → feed-forward (D → 4D → D, ReLU) → residual
- Final LayerNorm and a linear head over the vocabulary
- Cross-entropy loss (stable log-softmax) and the Adam optimizer
- Sampling with temperature and a fixed seed
- Binary checkpoints (config, vocabulary and weights)

**Interfaces**

- C API with opaque handles and error reporting (`capi.h`)
- Rust bindings and CLI: training with warmup and cosine learning-rate decay, logging, checkpointing and sampling

## How it is organized

| Layer        | Role                                 | Main files                                                                                                                            |
| ------------ | ------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------- |
| C++ engine   | Tensors, autograd, ops               | `Tensor.*`, `*Backward.*`, `utility.*`                                                                                                |
| C++ model    | Transformer layers and LM            | `nn/` (`Embedding`, `PositionalEncoding`, `LayerNorm`, `MultiHeadAttention`, `FeedForwardBlock`, `TransformerBlock`, `TransformerLM`) |
| C++ training | Optimizer, data, sampling, saving    | `Adam.*`, `Tokenizer.*`, `TextDataset.*`, `Generate.*`, `Checkpoint.*`                                                                |
| C API        | Stable interface for other languages | `capi.h`, `capi.cpp`                                                                                                                  |
| Rust         | Safe wrapper and CLI                 | `bindings/rust/src/ffi.rs`, `lm.rs`, `main.rs`, `build.rs`                                                                            |
| Tools        | Loss-curve plots                     | `plot_losses.py`                                                                                                                      |

## Requirements

- CMake and a C++17 compiler (Clang or GCC)
- Rust and Cargo
- Python 3 with matplotlib (only for plotting)

`build.rs` links against `libc++`, which is right for macOS. On Linux, change `dylib=c++` to `dylib=stdc++`.

## Build

```bash
# C++ engine and static library (from the project root)
mkdir -p build-release && cd build-release
cmake -DCMAKE_BUILD_TYPE=Release ..
make -j8
cd ..

# Rust CLI (links build-release/libdl_capi.a)
cd bindings/rust
cargo build --release
```

Always build in Release mode. A debug build is about 9× slower.

Running `./build-release/run_engine` with no arguments runs the C++ test suite, including the gradient checks.

## Usage

All commands run from `bindings/rust`. Put your training text there as `input.txt`, or pass any path.

### Train

```bash
cargo run --release -- train <text file> <steps> <size>
```

```bash
cargo run --release -- train input.txt 20000 medium
```

| Size     | d_model | Heads | Layers | Feed-forward | Parameters (Shakespeare) |
| -------- | ------- | ----- | ------ | ------------ | ------------------------ |
| `small`  | 32      | 2     | 2      | 128          | 29,697                   |
| `medium` | 64      | 4     | 3      | 256          | 158,465                  |
| `large`  | 128     | 4     | 3      | 512          | 611,777                  |

All sizes use a 32-character context, batch size 16 and peak learning rate 2e-3 with 200 warmup steps and cosine decay to 10%.

Each run writes to `runs/<size>/`:

- `log.txt`: everything printed during training (loss every 50 steps, test loss every 200, a sample every 1,000 steps, final test loss and time per step)
- `loss.csv`: `step,train_loss,val_loss`
- `model.bin`: the trained checkpoint

Rerunning a size overwrites its folder, so copy results you want to keep.

The three sizes use one CPU core each and can train in parallel in separate terminals.

### Generate

```bash
cargo run --release -- generate <model.bin> "<prompt>"
```

```bash
cargo run --release -- generate runs/medium/model.bin "ROMEO:"
```

This prints 300 characters at temperatures 0.2, 0.8 and 1.0 (seed 42) and saves them to `runs/medium/model_samples.txt`. Low temperatures repeat themselves; high temperatures invent more words. 0.8 works best.

### Plot loss curves

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install matplotlib
python3 plot_losses.py runs
```

This saves `runs/<size>/loss_curve.png` for each model and `runs/compare_test_loss.png` comparing them.

### Training on your own text

Any text file works. The tokenizer builds its character set from the file, and the vocabulary is stored in the checkpoint. Some things to keep in mind:

- **Prompts must only use characters that appear in the training file**, or encoding fails. The samples printed during training use the prompt `ROMEO:`, so change it in `main.rs` (or add a prompt argument) for text that lacks those characters.
- **Prefer plain ASCII.** The tokenizer works on bytes, so multi-byte UTF-8 characters are split up.
- **Use enough text.** About 1 MB or more works well; small files are memorized.

## Results (Tiny Shakespeare, 20,000 steps)

| Model  | Parameters | Test loss | Time / step\* | Training time\* |
| ------ | ---------- | --------- | ------------- | --------------- |
| Small  | 29,697     | 1.85      | 0.089 s       | 30 min          |
| Medium | 158,465    | 1.68      | 0.247 s       | 82 min          |
| Large  | 611,777    | 1.60      | 0.515 s       | 2.9 h           |

\*All three trained at the same time on one laptop, one CPU core each. Medium alone runs at 0.194 s/step.

Random guessing gives a loss of ln(65) ≈ 4.17. For reference, nanoGPT's PyTorch character-level Shakespeare model (about 10M parameters, 256-character context, trained on a GPU) reaches 1.47.

## Performance work

| Change                                                                                | Speedup |
| ------------------------------------------------------------------------------------- | ------- |
| Release build (compiler optimizations)                                                | ~9×     |
| Pass index vectors by const reference instead of copying them on every element access | ~3.8×   |
| Reorder matmul loops (i-k-j) so memory is read in order                               | ~1.4×   |

A 20,000-step run of the medium model went from about 5.8 hours to about 65 minutes. Gradient checks were re-run after every change.

## Verification

Every differentiable op, and the full model, is tested with **gradient checking**: each parameter is nudged up and down, the change in loss is measured by central differences in double precision, and the result is compared with the engine's analytic gradient. A separate test confirms the causal mask works: changing a later character never changes the output at an earlier position.

## Limitations

- Runs on a single CPU core; no GPU support
- Character-level with a 32-character context
- Learns spelling, format and style, not meaning

## Future work

- Grow the Rust side into a full deep learning library, with tensors and autograd usable directly from Rust
- CUDA support for GPU training
- Multi-core CPU support (OpenMP)

## Acknowledgments

- Tiny Shakespeare dataset from Andrej Karpathy's [char-rnn](https://github.com/karpathy/char-rnn)
- Architecture follows _Attention Is All You Need_ (Vaswani et al., 2017) in the decoder-only, pre-norm form used by GPT-2
- [Advisor name], Luther College Computer Science
