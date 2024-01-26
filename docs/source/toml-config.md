# Configuration with .toml file

The project uses [TOML](https://toml.io/en/) configuration files.

## Understanding `Configurable` class

`Configurable` is a class present under `llm_document_analysis.config`.
It plays a crucial role in configuring `chat`, `scrap`, `server` and other subcommands.

To make a class configurable via TOML configuration file, use `Configurable` as a parent class.
Attributes initialized with constructor `__init__(...)` of the class will become configurable.
Also, descriptions of parameters retrieved from docstrings will be used for creating help.
Hence, remember to always describe parameters of a constructor exhaustively.

```{eval-rst}
.. autoclass:: llm_document_analysis.config.Configurable
```

## Example of `Configurable`-based class

This section presents a minimal example of a class, inheriting from `Configurable`.

If, for example, we want to implement a new model (without any runtime for the sake of simplicity) and make it configurable, we can write it as follows:

```python
# Import Configurable.
from llm_document_analysis.config import Configurable

# NewModel is a subclass of the parent class Configurable.
class NewModel(Configurable):
    def __init__(
        self,
        # The below parameters will be used as configurable parameters.
        model_name: str,
        creator: str,
        max_response_time: float = 2.125,
    ):
        """
        Initialize a greeting class.

        Parameters
        ----------
        model_name : str
            Name of the model.
        creator : str
            First and last name of the creator of the model.
        max_response_time : float
            Maximum response time in seconds.
        """
        self.model_name = model_name
        self.creator = creator
        self.max_response_time = max_response_time

    # This overrides a default name if it is not to our liking or too long.
    @classmethod
    def config_name(cls) -> str:
        return "model"
```

```{note}
If you want to implement a new model, check the section *Define new model* in [LLM Chat](chat-doc).
```

In the end, register the new class in `llm_document_analysis.main`:

```python
@CLICommand([NewModel, Parser])
def chat(
    ...
```

The following configuration flags with their descriptions will be created:

|Created flag|Description|
|---|----|
| `--model-model-name` | Name of the model. |
| `--model-creator`| First and last name of the creator of them model. |
| `--model-max-response-time` | Maximum response time in seconds. |

The parameters of the created class can be configured from TOML as follows:

```toml
[model]
model_name = "OpenLLMv999"
creator = "user"
max_response_time = 3.5
```

## Using configuration TOML file

The default configuration file is `llm-analysis.toml`.
It allows a user to configure a logger, encoder, reranker, LLMs, location of files to be scraped and much more.
Having a configuration file, one can run `llm-analysis <command> --config <path_to_config>`, where:

- `<command>` is one of the available commands, you may list all the available commands with `llm-analysis --help`,
- `<path_to_config>` is path to a TOML configuration file.

## Creating TOML configuration file

You can create one manually, see the next section, or you can use automatic generation with `create_config` [subcommand](./subcommands.md#create-config).

## Modifying TOML configuration file

In a TOML-based configuration, there are `[header]` headers and `key = "value"` pairs.

Header is a chain of `Configurable` classes in the Method Resolution Order of a class that is being configured.

Configuration is performed by setting *values* of *keys*, which correspond to *attributes* of the classes (configured by inheriting from `Configurable` class).
Paths to the classes that are being configured corresponds to *headers* in a TOML configuration file.

However, without knowing the available keys this approach has limited utility.

## Discovering available keys

To check what keys are available, you should perform the following steps.

1. Decide, which *command* you want to use.

   All the commands are listed under `llm-analysis --help`.
   For example, you chose the `server` command.
2. Find *parameters* for the chosen *command*. Use `llm-analysis <command> --help`.
   For example, you would write `llm-analysis server --help`.
3. Choose a desired configuration key.
   You should see a long list of options show up. Choose those options you would like to configure.
   An option may consist of two parts: 1) *`Configurable` path* and 2) *key*.
   Let's take an example of `--llm-vllm-mistral-model-path`.
   In this case: `llm.vllm.mistral` is a `Configurable` path and `model_path` is a *key*.
   Thus, in a TOML configuration file, you would write:

   ```toml
   [llm.vllm.mistral]
   model_path = "path/to/mistral"
   ```

   To distinguish between name and a node in `Configurable` path, classes are separated by panes in `--help`.

## Examples

A few example of TOML-based configuration files are provided below.
Also, take a look at scripts in the `scripts` directory to see `Bash` scripts using these configuration files.

### Basic configuration

A basic TOML configuration file configuring the necessities for running *Kenning LLM Document Analysis* in all modes.

```{literalinclude} ../../scripts/configs/basic.toml
```

### Debug configuration

A TOML configuration file intended for debugging purposes.

```{literalinclude} ../../scripts/configs/debug.toml
```

### Website configuration

A TOML configuration file for running a webserver hosting the website:

```{literalinclude} ../../scripts/configs/website.toml
```


### Scrapper configuration

A TOML configuration file setting necessary options for creating a database (scrapping) with PDFs:

``` {literalinclude} ../../scripts/configs/pdf-scrapper.toml
```
