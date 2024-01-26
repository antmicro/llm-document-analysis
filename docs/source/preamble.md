# Preamble

Only uploading the content of a document is sometimes not self-explanatory.
A LLM is unaware of important information, e.g.: the type of a document – whether it is a specification, datasheet, or something else.
For this reason, a preamble mechanism has been introduced.

Preamble allows for attaching a short text message to an uploaded document.
This way, a LLM has more context and can answer questions more accurately.

## Steps

Using the preamble mechanism:
1. Send a preamble via [POST message](https://developer.mozilla.org/en-US/docs/Web/API/Window/postMessage) to the frontend of the *Kenning LLM Document Analysis*.
2. Upload a document.
3. Prompt a model.
   It should provide an answer, based on both the document and its preamble.

Below, each steps is described in greater detail.

### Sending a POST message

[POST message](https://developer.mozilla.org/en-US/docs/Web/API/Window/postMessage) is a mechanism for communication between iframe and the original source.
The original page – embedding *the Kenning LLM Document Analysis* – may send preambles with the POST messages.

The structure of a the message is following:

```json
{
    "content": "The content of a preambles go here..."
}
```

As shown above, the frontend expects a JSON format with a single attribute `content`.
The `content` field store a preamble.

What is also important, the frontend accepts messages from only a set of predefined origins (pages).
This security measure prevents an arbitrary website from injecting a message.

The list of allowed origins:
* https://localhost
* http://localhost

Additional origins may be added in `llm_document_analysis/website/frontend/postMessages.js`, by modifying `allowed_origins` array.

### Uploading a document

The next step is a simple document upload.
The step does not differ in any way from a preamble-less document upload.

### Prompting a model

After completing the previous steps, the model has both the document and its preamble.
Thus, a response to a prompt should take into account the provided preamble.

## General remarks

The general remarks about the preamble mechanism:
- Preambles – before being attached to uploaded files – are stored in a list (FIFO).
- Preambles – after being attached to uploaded files – are stored in a database along with their corresponding documents.
- Sending a few preambles – with several consecutive `postMessage(...)` calls – without any file upload is possible.
  The preamble will wait for a file to get attached to it.
  However, the "single preamble, single file upload" method is recommended.
- Messages absent from the list of allowed origins will be rejected by a browser.
  The frontend will not receive them at all.

## Implementation details

In this sub-chapter, the preamble mechanism is described from a developer's point of view.

Initially, a preamble is send from an embedding website to a iframe, which contains *the Kenning LLM Document Analysis*'s frontend.
The message is passed on with [postMessage(...)](https://developer.mozilla.org/en-US/docs/Web/API/Window/postMessage) call.

An example of such call is available below:

```js
const data = { content: "The content of a preambles go here..." };
const jsonData = JSON.stringify(data);
window.postMessage(jsonData, window.origin);
```

The frontend performs pre-validation and sends the preamble to the `/session/preamble` endpoint.
The endpoint expects a `POST` request with the following body:

```json
{
    "content": "A preamble goes here..."
}
```

Then, the backend validates the preamble and adds it to a list.

When a user uploads a file, the preamble is attached to it.
Consequently, the preamble is saved along the document in the SQL database.
The `preamble` attribute of the `Document` entity stores its value.
This way, a retriever and re-ranker can see the preamble.

Finally, a user sends a prompt and a model responds, based on the provided context.
The context, which contains the preamble of the document.

## Graphical depiction

The diagram below depicts the process in a simplified way:

![Preamble mechanism diagram](img/preamble-mechanism.png)
