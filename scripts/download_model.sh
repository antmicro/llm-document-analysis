#!/usr/bin/env bash

set -e

if ! which git git-lfs; then
    apt update
    apt install -y git git-lfs
fi

if [[ -z $MODELS_GIT ]]; then
    echo MODELS_GIT is not set
    exit 1
fi

git lfs install

TMP=$(mktemp -dp $(pwd))

git clone -n --depth 1 $MODELS_GIT $TMP
cd $TMP
git sparse-checkout set --no-cone $@
git checkout
cd ..
for MODEL_NAME in "$@"; do
    mv $TMP/$MODEL_NAME ./
done

rm -rf $TMP
