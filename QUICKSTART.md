# 🚀 Quick Start Guide - Local GPU Model

Get your offline PDF chatbot running in 5 steps!

## ⚡ Fast Setup (5 Minutes)

### Step 1: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 2: Configure Environment
```bash
copy .env.example .env
```

**That's it!** The default settings use:
- **Phi-3-mini** (7.6GB, good quality)
- **MiniLM** embeddings (80MB, fast)

### Step 3: Download Models (One-Time)
```bash
python download_models.py
```

Wait 5-10 minutes for models to download.

### Step 4: Run the App
```bash
streamlit run app_local.py
```

### Step 5: Use It!
1. Upload PDFs in sidebar
2. Click "Submit & Process"
3. Ask questions!

---

## 🎮 GPU Requirements

| Your GPU VRAM | Recommended Model | Edit `.env` |
|---------------|-------------------|-------------|
| **4GB** | TinyLlama | `LLM_MODEL=TinyLlama/TinyLlama-1.1B-Chat-v1.0` |
| **8GB** | Phi-3 (default) | No changes needed ✅ |
| **16GB+** | Mistral-7B | `LLM_MODEL=mistralai/Mistral-7B-Instruct-v0.2` |

---

## ✅ Verify GPU

```bash
python -c "import torch; print('GPU:', torch.cuda.is_available())"
```

Should print: `GPU: True`

If `False`, install CUDA from: https://developer.nvidia.com/cuda-downloads

---

## 🆘 Common Issues

**"Out of memory"**
→ Use smaller model: Edit `.env` and set `LLM_MODEL=TinyLlama/TinyLlama-1.1B-Chat-v1.0`

**"No GPU detected"**
→ Install CUDA toolkit and reinstall PyTorch with CUDA support

**Models downloading slowly**
→ Normal! First download takes time. Models are cached for future use.

---

## 📖 Full Documentation

See `README_LOCAL.md` for complete guide with:
- Detailed installation steps
- Model comparisons
- Advanced configuration
- Troubleshooting

---

**Ready to go offline? Run:** `streamlit run app_local.py` 🚀
