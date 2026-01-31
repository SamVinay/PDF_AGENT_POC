"""
Helper script to pre-download Hugging Face models for offline use.
Run this script once with internet connection to download models.
"""

import os
from dotenv import load_dotenv
from transformers import AutoTokenizer, AutoModelForCausalLM
from sentence_transformers import SentenceTransformer
import torch

load_dotenv()

def download_embedding_model():
    """Download the embedding model"""
    model_name = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    print(f"\n📥 Downloading embedding model: {model_name}")
    print("=" * 60)
    
    try:
        model = SentenceTransformer(model_name)
        print(f"✅ Successfully downloaded: {model_name}")
        print(f"   Saved to: {model._model_card_vars['model_name']}")
        return True
    except Exception as e:
        print(f"❌ Error downloading embedding model: {e}")
        return False

def download_llm_model():
    """Download the LLM model"""
    model_name = os.getenv("LLM_MODEL", "microsoft/Phi-3-mini-4k-instruct")
    print(f"\n📥 Downloading LLM model: {model_name}")
    print("=" * 60)
    print("⚠️  This may take several minutes depending on model size...")
    
    try:
        hf_token = os.getenv("HF_TOKEN")
        kwargs = {"trust_remote_code": True}
        if hf_token and hf_token != "your_huggingface_token_here":
            kwargs["token"] = hf_token
        
        print("   Downloading tokenizer...")
        tokenizer = AutoTokenizer.from_pretrained(model_name, **kwargs)
        
        print("   Downloading model weights...")
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            **kwargs
        )
        
        print(f"✅ Successfully downloaded: {model_name}")
        cache_dir = os.path.expanduser("~/.cache/huggingface/hub")
        print(f"   Saved to: {cache_dir}")
        return True
    except Exception as e:
        print(f"❌ Error downloading LLM model: {e}")
        if "gated" in str(e).lower() or "access" in str(e).lower():
            print("\n⚠️  This model requires authentication.")
            print("   1. Create account at https://huggingface.co")
            print("   2. Request access to the model")
            print("   3. Get token from https://huggingface.co/settings/tokens")
            print("   4. Add HF_TOKEN to your .env file")
        return False

def check_gpu():
    """Check GPU availability"""
    print("\n🖥️  System Information")
    print("=" * 60)
    
    if torch.cuda.is_available():
        print(f"✅ GPU Available: {torch.cuda.get_device_name(0)}")
        print(f"   CUDA Version: {torch.version.cuda}")
        print(f"   GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
    else:
        print("⚠️  No GPU detected - models will run on CPU (slower)")
        print("   Consider installing CUDA for GPU acceleration")

def main():
    print("\n" + "=" * 60)
    print("🤖 Hugging Face Model Downloader")
    print("=" * 60)
    
    check_gpu()
    
    print("\n📋 Models to download:")
    print(f"   Embedding: {os.getenv('EMBEDDING_MODEL', 'sentence-transformers/all-MiniLM-L6-v2')}")
    print(f"   LLM: {os.getenv('LLM_MODEL', 'microsoft/Phi-3-mini-4k-instruct')}")
    
    input("\nPress Enter to start downloading...")
    
    success = True
    
    if download_embedding_model():
        print("\n✅ Embedding model ready!")
    else:
        success = False
    
    if download_llm_model():
        print("\n✅ LLM model ready!")
    else:
        success = False
    
    print("\n" + "=" * 60)
    if success:
        print("🎉 All models downloaded successfully!")
        print("   You can now run the app offline with: streamlit run app_local.py")
    else:
        print("⚠️  Some models failed to download. Check errors above.")
    print("=" * 60 + "\n")

if __name__ == "__main__":
    main()
