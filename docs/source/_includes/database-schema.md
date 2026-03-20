```{mermaid}
:caption: Database schema
:alt: Database schema
erDiagram
    documents ||--|{ paragraphs : has
    paragraphs ||--|{ sentences : has
    paragraphs ||--|{ headings : has
    sentences ||--|| entries : vec
    documents ||--|{ components : describes
    documents ||--|{ chatDocuments : is
    chats ||--|{ chatDocuments : has

    documents {
        INTEGER id PK
        TEXT path
        TEXT preamble
        TEXT type
        TEXT tag
        TEXT name
        TEXT hash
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
    chats {
        TEXT uuid PK
        TEXT creator_id
    }
    chatDocuments {
        INTEGER id PK
        INTEGER doc_id FK
        TEXT chat_id FK
        INTEGER context
    }
    components {
        INTEGER id PK
        TEXT name
        INTEGER doc_id FK
    }
```
