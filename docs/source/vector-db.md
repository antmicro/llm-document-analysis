# Vector Database

To create a vector database with embeddings or to insert new ones extracted from files, the following command can be used.

```{typer} llm_document_analysis.main:group:scrap
---
prog: llm-analysis scrap
width: 110
preferred: text
---
```

## Extract data

{{project}} can extract data from files with following types: {{supported_parser_types}}.
The data are automatically divided into paragraphs, which are later on tokenized and grouped into sentences.
The results are stored in `Document` objects:


```{eval-rst}
.. autoclass:: llm_document_analysis.extract.formats.Document
```

### Define new parser

To define a new parser, create a class based on `llm_document_analysis.extract.parsers.Parser`:
```{eval-rst}
.. autoclass:: llm_document_analysis.extract.parsers.base.Parser
   :members: _prepare_content, _scrap
```

For example, a simple line-splitting parser can be implemented as shown below:

```{code-block} python
---
emphasize-lines: 1
---
class RawParser(Parser, source_type="raw"):
    def __init__(self) -> None:
        super().__init__()

    def _prepare_content(self, raw: io.BufferedReader) -> Any:
        return raw.read().decode()

    def _scrap(self, content: Any) -> Iterator[ParserResult]:
        for p in content.splitlines():
            if p := p.strip():
                yield ParserResult(raw=p)
```

Additionally, it should be added to `llm_document_analysis.extract.parsers.__init__`.

## Calculate embeddings

To increase accuracy of retrieved paragraphs, {{project}} calculates two types of embeddings: dense (representing the meaning of the sentace) and sparese (focusing on keywords similarity).
Both are generated at the same time by the [BGE-M3 model](https://huggingface.co/BAAI/bge-m3) for each sentence.

### Define new encoder

The new encoder should extend the `Encoder` class:

```{eval-rst}
.. autoclass:: llm_document_analysis.retrieval.encoders.base.Encoder
  :members: encode
```

## Database

As the database, [Qdrant](https://github.com/qdrant/qdrant) is used.
It is SQL-based vector database with support for vector similarity search for both dense and sparse embeddings.

The database is divided into a few tables representing:
* _documents_ - containing path to the source file and grouping paragraphs,
* _paragraphs_ - grouping sentences and headers,
* _sentences_ - containing whole sentences,
* _headings_ - containing titles of paragraphs and sections,
* _entries_ - storing dense and sparse vectors.

```{mermaid}
:caption: Database schema
:alt: Database schema
erDiagram
    documents }|--|{ paragraphs : has
    paragraphs ||--|{ sentences : has
    paragraphs ||--|{ headings : has
    sentences ||--|| entries : vec
    documents {
        TEXT path PK
        TEXT client_id
        TEXT hash
        INTEGER context
    }
    paragraphs {
        INTEGER  id PK
        TEXT doc_hash FK
    }
    sentences {
        INTEGER uuid PK
        INTEGER par_id FK
        TEXT content
    }
    headings {
        INTEGER id PK
        INTEGER par_id FK
        TEXT content
    }
    entries {
        INTEGER sen_id FK
        VECTOR dense
        VECTOR sparse
    }
```

Documents with identical hash values share exactly the same paragraphs and, therefore, exactly the same embeddings.

When database is queried, the received text is encoded to find its dense and sparse embeddings.
Based on them, the most similar _entries_ are found and _paragraphs_ containing them are chosen.
These _paragraphs_ are reranked with another model ([MS Marco MiniLM](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L-12-v2) by default) and sorted.
Prepared data are returned and later on used as an context information in [LLM chat](chat-doc).

### Define new reranker

A reranker should be added by implementing a class extending the `Reranker`:

```{eval-rst}
.. autoclass:: llm_document_analysis.retrieval.rerankers.base.Reranker
  :members: score
```

