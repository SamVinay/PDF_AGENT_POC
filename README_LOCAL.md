# Multi-PDF Chat Agent (Local/Offline) 🤖📚

An intelligent AI-powered chatbot that runs **100% offline on your GPU** using local Hugging Face models. Upload multiple PDF documents and ask questions without any API calls or internet connection.

## 🌟 Key Features

- 🔒 **100% Offline**: No API keys, no internet required after setup
- 🚀 **GPU Accelerated**: Runs on your NVIDIA GPU for fast inference
- 📄 **Multi-PDF Support**: Upload and analyze multiple PDFs simultaneously
- 🤖 **Local LLM**: Uses Hugging Face models (Phi-3, Mistral, TinyLlama, etc.)
- 🔍 **Vector Search**: FAISS-based semantic search with local embeddings
- 💬 **Privacy First**: All data stays on your machine

## 📋 Prerequisites

### Hardware Requirements
- **GPU**: NVIDIA GPU with CUDA support (recommended 8GB+ VRAM)
- **RAM**: 16GB+ system RAM recommended
- **Storage**: 10-20GB free space for models

### Software Requirements
- Python 3.9 or higher
- CUDA Toolkit 11.8+ (for GPU support)
- Windows/Linux/macOS

## 🚀 Installation

### 1. Install CUDA (for GPU support)

**Windows:**
- Download from: https://developer.nvidia.com/cuda-downloads
- Install CUDA Toolkit 11.8 or 12.x

**Linux:**
```bash
# Ubuntu/Debian
sudo apt install nvidia-cuda-toolkit
```

Verify installation:
```bash
nvidia-smi
```

### 2. Clone/Navigate to Project

```bash
cd "c:/Users/SMARUVADA/source/repos_Dec/AI POC/CascadeProjects/windsurf-project"
```

### 3. Create Virtual Environment (Recommended)

```bash
python -m venv venv
.\venv\Scripts\activate  # Windows
# source venv/bin/activate  # Linux/Mac
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

**Note:** If you have CUDA issues, install PyTorch separately:
```bash
# For CUDA 11.8
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# For CUDA 12.1
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

### 5. Configure Models

Copy the environment template:
```bash
copy .env.example .env
```

Edit `.env` to choose your models:
```env
# Lightweight & Fast (recommended for 8GB VRAM)
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
LLM_MODEL=microsoft/Phi-3-mini-4k-instruct

# Or for faster but lower quality:
# LLM_MODEL=TinyLlama/TinyLlama-1.1B-Chat-v1.0

# Or for better quality (requires 16GB+ VRAM):
# LLM_MODEL=mistralai/Mistral-7B-Instruct-v0.2
```

### 6. Download Models (One-Time Setup)

Run the download script to pre-download models:
```bash
python download_models.py
```

This will download:
- Embedding model (~80MB - 420MB)
- LLM model (~2GB - 14GB depending on choice)

Models are cached in: `~/.cache/huggingface/hub`

## 🎮 Usage

### Start the Application

```bash
streamlit run app_local.py
```

The app will open in your browser at `http://localhost:8501`

### Using the App

1. **Check GPU Status**: Sidebar shows if running on GPU or CPU
2. **Upload PDFs**: Use the file uploader in the sidebar
3. **Process Documents**: Click "Submit & Process"
4. **Ask Questions**: Type questions in the main input field
5. **Get Answers**: AI generates responses based on your PDFs

## 🎯 Model Recommendations

### For 8GB VRAM (Most Users)
```env
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
LLM_MODEL=microsoft/Phi-3-mini-4k-instruct
```
- **Speed**: Fast
- **Quality**: Good
- **Memory**: ~7-8GB VRAM

### For 4GB VRAM (Budget GPUs)
```env
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
LLM_MODEL=TinyLlama/TinyLlama-1.1B-Chat-v1.0
```
- **Speed**: Very Fast
- **Quality**: Decent
- **Memory**: ~3-4GB VRAM

### For 16GB+ VRAM (High-End)
```env
EMBEDDING_MODEL=sentence-transformers/all-mpnet-base-v2
LLM_MODEL=mistralai/Mistral-7B-Instruct-v0.2
```
- **Speed**: Moderate
- **Quality**: Excellent
- **Memory**: ~14-15GB VRAM

## 🔧 Troubleshooting

### GPU Not Detected
```bash
# Check CUDA installation
python -c "import torch; print(torch.cuda.is_available())"
```
If `False`, reinstall PyTorch with CUDA support.

### Out of Memory Error
- Use a smaller model (TinyLlama)
- Reduce chunk size in code
- Close other GPU applications

### Model Download Fails
- Check internet connection
- For gated models (Llama), add HF_TOKEN to `.env`
- Try a different model

### Slow Performance
- Ensure running on GPU (check sidebar)
- Use smaller models
- Reduce `max_new_tokens` in code

## 📊 Performance Comparison

| Model | Size | VRAM | Speed | Quality |
|-------|------|------|-------|---------|
| TinyLlama-1.1B | 2.2GB | 4GB | ⚡⚡⚡ | ⭐⭐ |
| Phi-3-mini-4k | 7.6GB | 8GB | ⚡⚡ | ⭐⭐⭐⭐ |
| Mistral-7B | 14GB | 16GB | ⚡ | ⭐⭐⭐⭐⭐ |

## 🆚 Comparison: Local vs Cloud

| Feature | Local (This App) | Cloud (Original) |
|---------|------------------|------------------|
| Internet Required | ❌ No | ✅ Yes |
| API Costs | ❌ Free | 💰 Pay per use |
| Privacy | ✅ 100% Private | ⚠️ Data sent to API |
| Speed | ⚡ Fast (GPU) | 🌐 Network dependent |
| Setup | 🔧 More complex | ✅ Simple |
| Hardware | 🖥️ GPU required | ☁️ Any device |

## 📁 Project Structure

```
windsurf-project/
├── app_local.py          # Local model Streamlit app
├── app.py                # Original cloud-based app
├── download_models.py    # Model download helper
├── requirements.txt      # Python dependencies
├── .env.example         # Environment template
├── .env                 # Your configuration
├── README_LOCAL.md      # This file
├── README.md            # Original README
└── faiss_index/         # Generated vector DB
```

## 🔐 Privacy & Security

- ✅ All processing happens locally
- ✅ No data sent to external servers
- ✅ No API keys or tracking
- ✅ Models cached on your machine
- ✅ Complete control over your data

## 🛠️ Advanced Configuration

### Custom Models

Edit `app_local.py` to use any Hugging Face model:

```python
# In load_llm_model() function
model_name = "your-username/your-model-name"
```

### Adjust Generation Parameters

In `app_local.py`, modify:
```python
pipe = pipeline(
    "text-generation",
    max_new_tokens=512,      # Increase for longer answers
    temperature=0.3,         # 0.0-1.0 (lower = more focused)
    top_p=0.95,             # Nucleus sampling
    repetition_penalty=1.15  # Prevent repetition
)
```

### Change Chunk Size

```python
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,    # Adjust based on model context
    chunk_overlap=200   # Overlap between chunks
)
```

## 🤝 Contributing

Feel free to:
- Add support for more models
- Optimize performance
- Improve UI/UX
- Add new features

## 📝 License

MIT License - Free to use and modify

## 🙏 Credits

- **Hugging Face**: For model hosting and transformers library
- **LangChain**: For document processing framework
- **Streamlit**: For the web interface
- **FAISS**: For vector similarity search

## 📚 Additional Resources

- [Hugging Face Models](https://huggingface.co/models)
- [CUDA Installation Guide](https://docs.nvidia.com/cuda/cuda-installation-guide-microsoft-windows/)
- [PyTorch GPU Setup](https://pytorch.org/get-started/locally/)
- [Streamlit Documentation](https://docs.streamlit.io/)

---

**Need Help?** Check the troubleshooting section or open an issue!
