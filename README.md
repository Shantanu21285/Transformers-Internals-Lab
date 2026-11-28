# Transformers Internals Lab 🔬

Building Transformer architecture from the ground up, component by component, in pure Python with zero high-level abstractions.

---

## 📅 Curriculum Roadmap

| Week | Module | Status | Highlights |
| :--- | :--- | :--- | :--- |
| **[Week 1](./Week-1)** | **Byte Pair Encoding (BPE)** | ✅ Complete | Byte-level BPE, pair frequency counting, greedy merge loop, compounding tokens, model caching (`.pkl`), encode/decode |
| **[Week 2](./Week-2)** | **Embeddings & Positional Encodings** | ⏳ Next | Token embeddings ($W_E$), sinusoidal & learned positional encodings, input representations |
| **Week 3** | **Attention Mechanisms** | 📋 Planned | Scaled dot-product attention, multi-head attention (MHA), causal masking |
| **Week 4** | **Transformer Block & LayerNorm** | 📋 Planned | Pre-LN vs Post-LN, Feed-Forward Networks (FFN), residual connections |
| **Week 5** | **Training Loop & Loss** | 📋 Planned | Cross-entropy loss, optimizer, learning rate scheduling |
| **Week 6** | **Inference & Sampling** | 📋 Planned | KV caching, temperature, top-k, top-p (nucleus) sampling |

---

## 📁 Repository Structure

```
Transformers-Internals-Lab/
├── Week-1/                         # Week 1: Byte Pair Encoding Tokenizer
│   ├── bpe.py                      # Core BPE implementation (training, inference, caching, CLI)
│   ├── corpus.txt                  # Training corpus
│   ├── bpe_model.pkl               # Serialized model checkpoint
│   └── README.md                   # Week 1 detailed notes and findings
├── Week-2/                         # Week 2: Embeddings & Positional Encodings (Upcoming)
│   └── README.md                   # Week 2 roadmap & notes
├── .gitignore                      # Git ignore rules
└── README.md                       # Project overview and roadmap
```

---

## 🚀 Getting Started with Week 1

```bash
# Navigate to Week 1
cd Week-1

# Run in clean mode
python3 bpe.py

# Run with full merge diagnostics and compression stats
python3 bpe.py --verbose
```
