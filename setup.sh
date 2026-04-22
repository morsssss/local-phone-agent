#!/bin/bash
set -e

echo "==> Installing Python dependencies..."
cd server
uv sync
cd ..

echo "==> Downloading models (this will take a while)..."
mkdir -p server/models
cd server/models
huggingface-cli download --local-dir Ministral-3-8B-Instruct-2512-4bit mlx-community/Ministral-3-8B-Instruct-2512-4bit
huggingface-cli download --local-dir Voxtral-Mini-4B-Realtime-2602-4bit mlx-community/Voxtral-Mini-4B-Realtime-2602-4bit
huggingface-cli download --local-dir Voxtral-4B-TTS-2603-mlx-4bit mlx-community/Voxtral-4B-TTS-2603-mlx-4bit
cd ../..

echo "==> Generating embeddings for RAG..."
uv run --project server python generate-embeddings.py

echo "==> Installing frontend dependencies..."
cd web
npm install
cd ..

echo ""
echo "Setup complete. To run:"
echo "  Terminal 1: cd server && uv run api"
echo "  Terminal 2: cd web && npm run dev"
