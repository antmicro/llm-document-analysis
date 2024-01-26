# OpenAI-compliant chat

The *Kenning LLM Document Analysis* supports chatting with LLMs, handled by servers compliant with [OpenAI API](https://platform.openai.com/docs/api-reference/introduction).
These servers may be either local or remote.

## Example setup

An example shows how to configure a server and the *Kenning LLM Document Analysis* project to work together.
In the example, a local OpenAI-compliant [ollama](https://ollama.com/) server with Llama 3.2 1B model is used.
Also, we assume the *Kenning LLM Document Analysis* project is cloned.

### I. Server setup

1. Download `ollama` from `https://ollama.com/download` or a package manager of your choice and install it.
2. `ollama serve` to start a server.
  It is a long-running process.
  Do not kill it so far.
3. Open a new instance of a terminal and then: `ollama pull llama3.2:1b`.
4. Restart `ollama`: kill the terminal running `ollama serve` with `Ctrl + C` and run `ollama serve` once again.

Now, the `ollama` OpenAI-compliant server is ready.

### II. Kenning LLM Document Analysis Setup

1. Run `llm_document_analysis`:

    ```bash
    python3 -m llm_document_analysis chat --config scripts/configs/llm-analysis.toml --llm-model-name openai
    ```

The value of `--llm-model-name` must be equal to `openai`.
It indicates that a server supporting OpenAI API should be used.

Also, `--config` with `scripts/configs/llm-analysis.tom` provides a default configuration.

Given that the OpenAI-compliant server is running, we should be able to converse with Llama 3.2 1B.

## Configuration

The TOML configuration file `llm-analysis.toml` contains the minimal configuration to connect to an OpenAI-compliant server:

```toml
[llm.openai]
model = "llama3.2:1b"
server = "0.0.0.0"
port = 11434
```

---

Non-mandatory parameters may be configured as well:

```toml
[llm.openai]
model = "llama3.2:1b"
server = "127.0.0.1"
port = 11434
protocol = "https"
api_key = "xxxx-xxxx-xxxx-xxxx"
timeout = 60
```
