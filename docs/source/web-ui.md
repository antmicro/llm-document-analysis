# Web UI

To start the chat the script can be used:

```{typer} llm_document_analysis.main:group:server
---
prog: llm-analysis server
width: 110
preferred: text
---
```

It assumes that `JWT_SECRET` variable is set up - it is used for encoding and decoding the JSON Web Tokens.

For development, the server can be run with `reload` option, which restarts server when some changes were made:
```bash
uvicorn --host [HOST] --port [PORT] --reload llm_document_analysis.website.backend:app
```

## Frontend

The frontend supports the basic chat features - it can send messages and receive responses, as well as upload files with context information.
Moreover, the chat stores the conversation history with the additional logs.

### Main chat mechanism

![Chat window](img/main-chat.png)

To query the LLM, simply type in your question and press the `Send` button.
The chat history will be displayed above.

The bar at the top of the page displays the system usage of the machine running the server.
It is refreshed every 10 seconds.

Press `Upload` to add new documents to the database.

### Uploading files

![Uploading files](img/choose-files.png)

Press the `Choose` button to select files from your file system.
They will be listed in the table above.

```{note}
Remember to choose the correct file type. Currently supported formats are `html` and `sphinx-text`.
```

After the `Upload` button is pressed, the files are parsed and added to the database.

### Managing documents

![Managing documents](img/manage-files.png)

After pressing the `Manage` button, you will see a modal window with a list of documents uploaded to the database.
The color of the square indicates whether the document is included in the current context - only documents marked with a green square are considered by the LLM when it generates a response.

Select documents by clicking on the checkboxes and perform one of the following actions:

* **Load document** - add the document to context
* **Unload document** - remove the document from context
* **Refresh document** - recalculate vector embeddings associated with the document (unchanged files are skipped)
* **Remove file** - delete the document from the database

### Query parameters

URL parameters can be used to load the documents. Currently, the following parameters are supported:

* `pdfUrl` - fetches PDF document from the Internet by URL
* `sharedTag` - loads documents from the comma-separated shared tags. Those can be defined by passing `--name` parameter into [scrap subcommand](./subcommands.md#scrap)

For instance, URL `http://localhost:8888/?pdfUrl=https://abracon.com/Resonators/ABM10W.pdf&sharedTag=alkali,raviewer` will load:

* PDF document under `https://abracon.com/Resonators/ABM10W.pdf` URL
* documents under `alkali` and `raviewer` shared tags

### Sessions

The frontend supports the session mechanism, which is based on cookies (so the session should be shared between multiple browser tabs).
There is a few types:
* *{{SESSION_KEY}}* - contains the session ID,
* *{{TOKEN_KEY}}* - contains the JWT for the session,
* *{{REFRESH_KEY}}* - contains the JWT for the refresh session,

The new session request is automatically sent before the first request and the session is maintained by the script, which sends refresh request before the timeout.

## Backend

The backend is implemented using [FastAPI](https://github.com/tiangolo/fastapi), which follows the Asynchronous Server Gateway Interface (ASGI) convention.
It is run with [Uvicorn](https://github.com/encode/uvicorn) - one of the servers supporting the ASGI.

To ensure the asynchronous processing of the requests, the heavy computation was moved to the separate process (worker).
Communication between the server and the worker is done through Python Queues (pipes wrapped into object with a few semaphores/locks).
The whole structure can be represented by the diagram:

```{md-mermaid}
:caption: Server with worker schema
:alt: Server with worker schema
C4Context
  Person_Ext(user, User, "Chat user")
  Deployment_Node(s, "Server", "Uvicorn") {
    Deployment_Node(backend, "Backend", "FastAPI") {
      Container(endpoints, "Endpoints")
      Container(middleware, "Session validation")
      Container(s_endpoints, "Session endpoints")
      Deployment_Node(thread, "Worker communication", "Thread") {
        Container(wait, "Wait for response")
      }

    }

    Deployment_Node(worker, "Worker", "Process") {
      Container(inp_q, "Input queue")
      Container(llm, "LLM document analysis")
      Container(out_q, "Output queue")
    }
  }

  BiRel(user, endpoints, "HTTP request")
  UpdateRelStyle(user, endpoints, $lineColor="var(--md-code-hl-name-color)", $textColor="var(--md-code-hl-name-color)", $offsetX="7")
  BiRel(user, middleware, "HTTP request")
  UpdateRelStyle(user, middleware, $lineColor="var(--md-code-hl-name-color)", $textColor="var(--md-code-hl-name-color)", $offsetX="-10")
  Rel(middleware, s_endpoints, "Redirect")
  UpdateRelStyle(middleware, s_endpoints, $lineColor="var(--md-code-hl-name-color)", $textColor="var(--md-code-hl-name-color)", $offsetY="-20", $offsetX="-20")
  Rel(s_endpoints, inp_q, "Async request")
  UpdateRelStyle(s_endpoints, inp_q, $lineColor="var(--md-code-hl-name-color)", $textColor="var(--md-code-hl-name-color)", $offsetY="15", $offsetX="-30")
  Rel(inp_q, llm, "Process request")
  UpdateRelStyle(inp_q, llm, $lineColor="var(--md-code-hl-name-color)", $textColor="var(--md-code-hl-name-color)", $offsetX="7")
  Rel(llm, out_q, "Response")
  UpdateRelStyle(llm, out_q, $lineColor="var(--md-code-hl-name-color)", $textColor="var(--md-code-hl-name-color)", $offsetX="7")
  Rel(out_q, wait, "Return response")
  UpdateRelStyle(out_q, wait, $lineColor="var(--md-code-hl-name-color)", $textColor="var(--md-code-hl-name-color)", $offsetY="-20")
  Rel(wait, s_endpoints, "Async response")
  UpdateRelStyle(wait, s_endpoints, $lineColor="var(--md-code-hl-name-color)", $textColor="var(--md-code-hl-name-color)", $offsetY="-30", $offsetX="10")
  Rel(s_endpoints, user, "HTTP response")
  UpdateRelStyle(s_endpoints, user, $lineColor="var(--md-code-hl-name-color)", $textColor="var(--md-code-hl-name-color)", $offsetY="165", $offsetX="-55")

  UpdateLayoutConfig($c4ShapeInRow="4", $c4BoundaryInRow="2")
```

### Endpoints

List of currently supported endpoints:

{{endpoints}}

The requests to `/session/*` goes through the middleware which validates the session, comparing the decoded JWT with the one stored at the server-side.

