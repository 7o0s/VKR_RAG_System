#!/bin/bash
set -e

echo "Creating virtual environment..."
python3.11 -m venv .venv
source .venv/bin/activate

echo "Upgrading pip..."
python -m pip install --upgrade pip

echo "Installing dependencies..."
pip install -r requirements.txt

echo "Downloading embedding model..."
python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('intfloat/multilingual-e5-small')"

echo ""
echo "Setup complete. Run:"
echo "  source .venv/bin/activate && streamlit run app/ui/streamlit_app.py"
