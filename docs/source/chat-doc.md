# LLM Chat

The chat can be started with the following command:

```{typer} llm_document_analysis.main:group:chat
---
prog: llm-analysis chat
width: 110
preferred: text
---
```

It will load necessary models, connect them with the database and prepare chat command-line interface.

## Chat features

The chat interface contains features like:
* chat history - whole chat history is provided to the LLM, if it is too long, model automatically summarize it to fit it into the context,
* prompt history - up and down arrows cycles through the previously used prompts,
* retrieval-augmented generation (RAG) - given prompt is compared with [the knowledge database](vector-db), to find the most meaningful information and append it to the LLM context,
* pointing to the used context information, e.g.:
  ```
  More information can be found in:
   - ../docs/kenning-txt/kenning-api.txt: Kenning API > Dataset > Data flow reporting
   - ../docs/kenning-txt/cmd-usage.txt: Using Kenning via command line arguments > Running inference
   - ../docs/kenning-txt/project-readme.txt: Kenning > Kenning installation > Module installation with pip
  ```
* custom commands - to use them command has to start with `!`, e.g. calling `!help` returns available commands:

  {{chat_help}}

## Models

Currently supported runtimes and models are the following:
* [llama-cpp-python](https://github.com/abetlen/llama-cpp-python)
  * [Mistral](https://huggingface.co/mistralai/Mistral-7B-v0.1)
  * [Mistral-Small](https://huggingface.co/mistralai/Mistral-Small-3.2-24B-Instruct-2506)
  * [Llama](https://huggingface.co/meta-llama/Llama-3.1-8B)
  * [gpt-oss](https://huggingface.co/openai/gpt-oss-20b)
  * [DeepSeek](https://huggingface.co/deepseek-ai/deepseek-llm-7b-base)
  * [Qwen](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct)
  * [TinyLlama](https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0)
* [vLLM](https://github.com/vllm-project/vllm)
  * [Mistral](https://huggingface.co/mistralai/Mistral-7B-v0.1)
  * [SmolLM](https://huggingface.co/HuggingFaceTB/SmolLM-135M-Instruct)
  * [Mistral-Small](https://huggingface.co/mistralai/Mistral-Small-3.2-24B-Instruct-2506)
  * [Llama](https://huggingface.co/meta-llama/Llama-3.1-8B)
  * [Phi-2](https://huggingface.co/microsoft/phi-2)
* [transformers](https://github.com/huggingface/transformers)
  * [Mistral](https://huggingface.co/mistralai/Mistral-7B-v0.1)
  * [SmolLM](https://huggingface.co/HuggingFaceTB/SmolLM-135M-Instruct)

### Define new model

New models (supported by `vLLM` or `transformers`) can be added by:
* implementing class extending `VLLMModel`/`CausalLMModel`:
```{eval-rst}
.. autoclass:: llm_document_analysis.chat.llms.vllm.base.VLLMModel
```
```{eval-rst}
.. autoclass:: llm_document_analysis.chat.llms.transformers.base.CausalLMModel
```
* decorating new class with `register_model` for CLI support:
  ```{eval-rst}
  .. autodecorator:: llm_document_analysis.chat.llms.model_registry.register_model
  ```

For instance, `Mistral` model can be defined in the following way:
```{literalinclude} ../../llm_document_analysis/chat/llms/vllm/mistral.py
  :language: python
  :lines: 19-
```

Or simply creating `VLLMModel`/`CausalLMModel` instance with model-specific options like:
* `model_path` - path to the model,
* `chat_template` - [Jinja template](https://palletsprojects.com/p/jinja/) defining how the prompt should be formatted, for instance:
  ```{literalinclude} ../../llm_document_analysis/chat/llms/utils/prompts.py
  :language: python
  :lines: 12-34
  ```
* `tokens` - dictionary with custom tokens used in `chat_template`,
* `quantization` - whether and how the model was quantized.

### Define new runtime

To add support for different runtimes, class extending `ChatModel` should be added, implementing following functions:

```{eval-rst}
.. autoclass:: llm_document_analysis.chat.llms.base.ChatModel
  :members: prepare_model, _generate
```

````{important}
Also, it is required to add a new runtime name to the list in the line

```python
for model_type in ["vllm", "transformers", "llamacpp"]
```

in the file `llm_document_analysis.chat.llms/__init__.py`.
````

### Define new long prompt handler

Implementing the new type of the long prompt handling should be done by adding the class of extending the `LongPromptHandler`:

```{eval-rst}
.. autoclass:: llm_document_analysis.chat.llms.base.ChatModel.LongPromptHandler
  :members: _handle
```

