#!/bin/bash

echo "starting ollama server..."
ollama serve &

sleep 3

echo "ollama is ready, running the model..."
ollama run $1
