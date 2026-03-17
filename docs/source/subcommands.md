# Subcommands

The following {{project}} subcommands can be used:

(scrap)=
```{eval-rst}
.. autofunction:: llm_document_analysis.main.scrap
```
```{eval-rst}
.. autofunction:: llm_document_analysis.main.create_components_database
```
```{eval-rst}
.. autofunction:: llm_document_analysis.main.refresh
```
```{eval-rst}
.. autofunction:: llm_document_analysis.main.query
```
```{eval-rst}
.. autofunction:: llm_document_analysis.main.llm
```
```{eval-rst}
.. autofunction:: llm_document_analysis.main.chat
```
```{eval-rst}
.. autofunction:: llm_document_analysis.main.server
```

(create-config)=
```{eval-rst}
.. autofunction:: llm_document_analysis.main.create_config
```

```{eval-rst}
.. autofunction:: llm_document_analysis.main.show_document
```
```{eval-rst}
.. autofunction:: llm_document_analysis.main.feedback_report
```

## Define new subcommand

To define a new subcommand, add a function to the `llm_document_analysis.main` module decorated with `CLICommand`.

```{code-block} python
---
emphasize-lines: 1, 5
---
@CLICommand([PDFParser, Retriever, type(Logger)])
def scrap(
    sources_type: SourceTypes,
    sources: List[str],
    config: Annotated[Config, config_option] = "llm-analysis.toml",
):
    ...
```
Pass a list of classes based on `Configurable` to allow for overriding their configuration options. Options loaded from file and their overrides will be present in `config`.

Here is more detailed explanation of `CLICommand`:

```{eval-rst}
.. autoclass:: llm_document_analysis.cli.CLICommand
   :class-doc-from: init
```
