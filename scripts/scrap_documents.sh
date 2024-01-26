#!/usr/bin/env bash

if [ "$#" -ne 2 ]; then
    echo "usage: ./scripts/scrap_documents.sh <path_dir_with_pdfs>"
    exit 1
fi

sources="$1"

python3 -m llm_document_analysis scrap \
    --config ./scripts/configs/pdf-scrapper.toml
    $sources/*.pdf
