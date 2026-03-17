# Introduction

{{project}} provides a set of tools for analyzing various complex documents (e.g. in text, HTML and PDF format) with large language models.
It provides tools for:

* parsing documents delivered in various formats
* preprocessing structured representations of textual data, like tables
* managing documents with vector databases
* querying documents with large language models via:

    * CLI command
    * Interactive terminal prompt
    * HTML interface

This documentation consists of the following chapters:

* [General description](project-readme) - provides instructions for quick start and basic usage.
* [Project structure](structure) - describes the structure of the code base for the project.
* [API reference](api-endpoints) - lists the API endpoints supported by the server.
* [Vector Database](vector-db) - describes how to work with classes wrapping vector databases
* [Subcommands](subcommands) - describes the available `llm-analysis` subcommands
* [LLM Chat](chat-doc) - describes how to work with chat features
* [OpenAI client](openai-chat) - describes using a server supporting OpenAI API
* [Web UI](web-ui) - describes how to use web UI for the tool
* [TOML-based configuration](toml-config) - describes how to create and use *TOML* configuration files,
* [DatasetLoader](dataset-loader) - describes how to load datasets for test purposes.
