# LLM document analysis examples

## PDF parser
Parse PDF documents using `llm-analysis scrap`.

### Installation

Ensure that CUDA 11.8 and GCC11 are installed. Then use `pip` to install [`detectron2`](https://github.com/facebookresearch/detectron2) and `llm-analysis`:
```shell
pip install --extra-index-url https://download.pytorch.org/whl/cu118 -e .[layoutanalyzer]
pip install --no-build-isolation 'git+https://github.com/facebookresearch/detectron2.git'
```

### Usage
Download model weights and configuration from **TODO: link to kenning-llm-document-analysis/dit-b_mrcnn-publaynet**. Then create the configuration at `llm-analysis.toml`:
```toml
[parsers.pdf]
model_dir = "/path/to/kenning-llm-document-analysis-models/dit-b_mrcnn-publaynet"

[retriever]
location = "test_db"

[logger]
verbosity = "INFO"
```
Now run:

```shell
llm-analysis scrap path/to/document.pdf
```

The document will be parsed and stored in `test_db`.


### Debugging
In order to verify whether the document parsing performs correctly, you can create a document reference with the following script:

```shell
python3 scripts/pdf_reference.py path/to/document.pdf
```

This will create a directory with annotated structural elements and extracted text for each page. Use `--help` to see more options.
