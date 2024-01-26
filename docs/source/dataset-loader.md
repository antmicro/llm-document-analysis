# Dataset loader

Class `DatasetLoader` (located under `llm_document_analysis.utils.dataset.loader`) is the class intended to load datasets for tests.
Configuration of behaviour is done with YAML configuration file.
Exact usage is describe in the [Example section](#example).

## Methods

**Available methods**:

```{eval-rst}
.. autoclass:: llm_document_analysis.utils.dataset.loader.DatasetLoader
  :members: __init__, add_source, parse
```

## Example

Example script showcasing usage of the class:

```python
from pathlib import Path
from llm_document_analysis.utils.dataset.loader import DatasetLoader
from llm_document_analysis.utils.dataset.strategies import SourceRegex

# Basepath in current directory.
loader = DatasetLoader(basepath=Path('.'))

# Location of source relative to basepath.
loader.add_source(Path('test_configuration.yaml'))

# Dataset name from YAML file.
loader.current_dataset = 'test_dataset'

# Iterator is returned from `parse()` method.
# DatasetEntry may have multiple sources.
for entry in loader.parse(SourceRegex()):
    print(entry.question)
    print(entry.answer)
    for document in entry.sources:

        # Paragraphs are yielded in order given in the YAML file.
        for paragraph in document.entries:
            print(paragraph.headings[0])
            print(paragraph.format())
    print('-----')
```

# Dataset configuration format

Example configuration in YAML:

```yaml
test_dataset:
  - question: Is this example question?
    answer: Yes, it is.
    sources:
      - document:
          path: path/to/complex_example.md
          paragraphs:
          - Paragraph title
          - Subparagraph title
      - document:
          path: another_example.md
          paragraphs:
          - Paragraph title 1
          - Paragraph title 2
          - Paragraph title 3
          - Paragraph title 4
```

The configuration file above defines one dataset `test_dataset`.
In it, there is a question with an answer, with two sources.
From each document (source) a few paragraphs are chosen.
Choosing a paragraph means providing its title (exact matching is performed).

## Remarks about format

* In a single YAML file, more than one dataset may appear. Line with `---` splits datasets.
* In a single dataset, more than one item (question, answer and sources) may appear.
* On a list of sources, more than one document may appear.
* On a list of paragraphs, more than one paragraph title may appear.

Listing paragraphs means choosing them for loading.
This order matters, and is preserved during yielding with `parse()`.

* Each field has to be present but may be left blank (also, either `null` or `~` may be used to make value omitted).
* Paths to documents (inside YAML configuration file, `path` of `document` ) are **not** relative to `basepath`, path to the YAML configuration files (called also *source files*) are.
