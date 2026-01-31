# Multi-PDF Chat Agent 🤖📚

An intelligent AI-powered chatbot that allows you to upload multiple PDF documents and ask questions about their content using Google's Gemini AI.

## Features

- 📄 **Multi-PDF Support**: Upload and process multiple PDF files simultaneously
- 🤖 **AI-Powered Responses**: Uses Google Gemini Pro for intelligent question answering
- 🔍 **Vector Search**: Implements FAISS for efficient semantic search
- 💬 **Conversational Interface**: Clean and intuitive Streamlit UI
- 🎯 **Context-Aware**: Provides detailed answers based on uploaded document context

## Prerequisites

- Python 3.8 or higher
- Google API Key (for Gemini AI)

## Installation

1. **Clone or navigate to the project directory**

2. **Install dependencies**:
```bash
pip install -r requirements.txt
```

3. **Set up your Google API Key**:
   - Copy `.env.example` to `.env`
   ```bash
   copy .env.example .env
   ```
   - Edit `.env` and add your Google API key:
   ```
   GOOGLE_API_KEY=your_actual_api_key_here
   ```
   - Get your API key from: https://makersuite.google.com/app/apikey

4. **Create the img folder and add images** (optional):
   - Create an `img` folder in the project root
   - Add `Robot.jpg` and `gkj.jpg` images to the `img` folder
   - Or modify the code to remove image references

## Usage

1. **Run the Streamlit app**:
```bash
streamlit run app.py
```

2. **Upload PDFs**:
   - Use the sidebar to upload one or more PDF files
   - Click "Submit & Process" to process the documents

3. **Ask Questions**:
   - Type your question in the text input field
   - The AI will search through your uploaded PDFs and provide detailed answers

## How It Works

1. **PDF Processing**: Extracts text from uploaded PDF files using PyPDF2
2. **Text Chunking**: Splits large documents into manageable chunks using RecursiveCharacterTextSplitter
3. **Embeddings**: Converts text chunks into vector embeddings using Google's embedding model
4. **Vector Storage**: Stores embeddings in FAISS for fast similarity search
5. **Question Answering**: Uses Gemini Pro to generate context-aware answers based on relevant document chunks

## Project Structure

```
windsurf-project/
├── app.py                 # Main Streamlit application
├── requirements.txt       # Python dependencies
├── .env.example          # Environment variable template
├── .env                  # Your API keys (create this)
├── README.md             # This file
├── img/                  # Image assets folder
│   ├── Robot.jpg
│   └── gkj.jpg
└── faiss_index/          # Generated vector database (created after first use)
```

## Configuration

### Chunk Size Settings
In `app.py`, you can adjust the text chunking parameters:
```python
chunk_size=50000      # Size of each text chunk
chunk_overlap=1000    # Overlap between chunks
```

### Model Settings
```python
model="gemini-pro"    # Google Gemini model
temperature=0.3       # Response creativity (0.0-1.0)
```

## Troubleshooting

**Issue**: "GOOGLE_API_KEY not found"
- **Solution**: Ensure you've created a `.env` file with your API key

**Issue**: Images not displaying
- **Solution**: Add image files to the `img/` folder or comment out the image lines in `app.py`

**Issue**: FAISS index error
- **Solution**: Delete the `faiss_index` folder and reprocess your PDFs

## Technologies Used

- **Streamlit**: Web interface
- **LangChain**: LLM framework and document processing
- **Google Gemini**: AI model for embeddings and chat
- **FAISS**: Vector similarity search
- **PyPDF2**: PDF text extraction

## Credits

Original concept by Gurpreet Kaur Jethra

## License

MIT License - Feel free to use and modify for your projects
