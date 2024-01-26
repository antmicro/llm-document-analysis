#!/usr/bin/env bash

secret=$(python3 -c "import secrets; print(secrets.token_hex(32))")

JWT_SECRET="$secret" \
    python3 -m llm_document_analysis server \
    --host "127.0.0.1" \
    --port 4414 \
    --no-https \
    --server-resources ~/user_resources \
    --config ./scripts/configs/website.toml \
    mistral