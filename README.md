# Medical Device Technical Data Assistant

A RAG-powered agent using LangChain and DeepSeek to provide technical information about medical devices and equipment based on uploaded documentation.

## Overview

This project helps medical device sales representatives serve their customers around the clock with an AI assistant that can answer technical questions about medical devices based on product documentation (brochures, IFUs, technical data sheets, user manuals, specifications, etc.).

### Features

- **RAG-powered responses**: Answers based exclusively on your uploaded documentation
- **DeepSeek integration**: Uses DeepSeek-V3 (deepseek-chat) for intelligent responses
- **Conversation memory**: Maintains context across multiple questions
- **Source citations**: Every response includes references to source documents
- **Strict compliance**: Follows medical device regulatory guidelines (no clinical advice)

## Installation

### Prerequisites

- Python 3.10 or higher
- DeepSeek API key ([Get one here](https://platform.deepseek.com/api_keys))

### Setup

1. Clone the repository:
```bash
git clone https://github.com/yourusername/HelthSalesRepBestFriend.git
cd HelthSalesRepBestFriend
```

2. Create a virtual environment:
```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux/Mac
source .venv/bin/activate
```

3. Install dependencies:
```bash
pip install -e .
```

4. Configure environment variables:
```bash
cp .env.example .env
# Edit .env and add your DEEPSEEK_API_KEY
```

## Usage

### 1. Ingest Documents

Place your medical device documentation (PDFs, DOCX, TXT files) in the `data/documents` directory, then run:

```bash
medical-agent ingest
```

Or specify a custom directory:

```bash
medical-agent ingest -d /path/to/your/documents
```

### 2. Interactive Chat

Start an interactive chat session:

```bash
medical-agent chat
```

With verbose mode to see source documents:

```bash
medical-agent chat -v
```

### 3. Single Query

Run a single query:

```bash
medical-agent query "What are the dimensions of the XYZ catheter model 123?"
```

## Project Structure

```
HelthSalesRepBestFriend/
├── src/
│   └── medical_device_agent/
│       ├── __init__.py
│       ├── agent.py          # Main agent with DeepSeek integration
│       ├── cli.py            # Command-line interface
│       ├── config.py         # Configuration management
│       ├── prompts.py        # System prompts
│       └── rag/
│           ├── __init__.py
│           ├── ingestion.py  # Document loading and vectorization
│           └── retriever.py  # RAG retrieval configuration
├── data/
│   ├── documents/            # Source documents (PDFs, DOCX, etc.)
│   └── chroma_db/            # Vector store persistence
├── pyproject.toml
├── .env.example
└── README.md
```

## Configuration

Environment variables (set in `.env`):

| Variable | Description | Default |
|----------|-------------|---------|
| `DEEPSEEK_API_KEY` | Your DeepSeek API key | Required |
| `DEEPSEEK_MODEL` | Model to use | `deepseek-chat` |
| `DEEPSEEK_TEMPERATURE` | Response temperature | `0.0` |
| `CHROMA_PERSIST_DIRECTORY` | Vector store path | `./data/chroma_db` |
| `DOCUMENTS_DIRECTORY` | Documents path | `./data/documents` |
| `CHUNK_SIZE` | Text chunk size | `1000` |
| `CHUNK_OVERLAP` | Chunk overlap | `200` |
| `RETRIEVAL_K` | Number of docs to retrieve | `5` |

## Agent Behavior

The agent follows strict rules for medical device technical data:

### What it DOES provide:
- Technical specifications (codes, dimensions, materials, etc.)
- Indications and contraindications (quoted verbatim from manufacturer)
- Technical comparisons between products

### What it DOES NOT provide:
- Treatment recommendations or clinical advice
- Surgical techniques or procedures
- Clinical judgments about patients

### Source Attribution

Every piece of data includes:
- `[EXPLICIT]` - Verbatim from retrieved documents
- `[INFERRED]` - Deduced from available data
- `[NOT FOUND]` - Not in the knowledge base

## Development

Install development dependencies:

```bash
pip install -e ".[dev]"
```

Run linting:

```bash
ruff check src/
```

Run type checking:

```bash
mypy src/
```

## License

MIT License - see [LICENSE](LICENSE) for details.

## Author

Jay Guzman (j.d.guzman.v@gmail.com)
