/*
 * Copyright (c) 2026 Antmicro <www.antmicro.com>
 *
 * SPDX-License-Identifier: Apache-2.0
 */


/**
 * The response from the server.
 * @typedef {Object} ServerResponse
 * @property {string} type
 * @property {string} message
 */

/**
 * Represents current session.
 * @class
 * @property {str} id - session ID
 */

class Session {
  /**
   * Represents current session.
   * @constructor
   * @param {string} id - session ID in UUID format
   */
  constructor(id, chatId) {
    this.id = id;
    this.chatId = chatId;
    this.streaming = false;
  }

  /**
   * Wraps fetch with additional refresh session mechanism and error handling.
   * @async
   * @param {...any} args - Arguments for fetch function.
   * @returns {Promise<ServerResponse>}
   */
  async fetch(...args) {
    try {
      const response = await fetch(...args);
      const contentType = response.headers.get("Content-Type");
      if(contentType.includes("application/json")) {
        const data = await response.json();
        return data;
      } else {
        return await response;
      }
    } catch (error) {
      return { type: "error", message: error };
    }
  }

  /**
   * Create new instance of the session.
   * @static
   * @returns {Promise<Session>} Created session.
   */
  static async newSession() {
    try {
      const jwt_data = await (await fetch("/new_session", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify({ id: "placeholder" }),
      })).json();
      const chatId = (await (await fetch("/session/new_chat")).json()).id;
      const session = new Session(jwt_data.id, chatId);

      const capabilities = await session.fetch("/session/capabilities", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify({ id: session.chatId }),
      });
      session.streaming = capabilities.streaming;

      return session;
    } catch (error) {
      reportException(error, "New session cannot be created due to");
      return Promise.reject(error);
    }
  }

  /** @type Session */
  static _instance = undefined;
  /**
   * Session - singleton.
   * @static
   * @returns {Promise<Session>} Current session instance.
   */
  static async instance() {
    if (Session._instance === undefined) {
      Session._instance = await Session.newSession();
    }
    return Session._instance;
  }
}

/**
 * The response from the server.
 * @typedef {Object} ServerResponse
 * @property {string} type
 * @property {string} message
 */

/**
 * Sets up job which will refresh system usage data.
 */
function setupSystemState() {
  setInterval(refreshSystemState, 1000);
}

/**
 * Refreshes information about CPU, GPU and memory usage.
 */
async function refreshSystemState() {
  let response = null;
  try {
    response = await (await fetch("/system_state")).json();
  } catch (error) {
    reportException(error, "System state cannot be refresh due to");
    return Promise.reject(error);
  }
  const systemState = SystemState.fromJSON(response);
  const table = document.getElementById("system-state");
  table.deleteRow(0);
  const newRow = table.insertRow();
  systemState.fillRow(newRow);
}

/**
 * Scrolls element to the bottom.
 * @param {HTMLElement} element - scrollable element.
 */
function scrollToBottom(element) {
  element.scrollTop = element.scrollHeight;
}

/**
 * Blocks or unblock input to the text area.
 * @param {boolean} block - whether to block or unblock input.
 */
function textAreaInput(block) {
  const inputArea = document.getElementById("input-area");
  const inputText = document.getElementById("input-text");
  const buttons = [];
  buttons.push(
    ...document.getElementById("choose-files-buttons").querySelectorAll("button")
  );
  buttons.push(
    ...document.getElementById("manage-buttons").querySelectorAll("button")
  );

  inputText.readOnly = block;
  inputText.disabled = block;
  if (block) {
    inputArea.classList.add(["waiting"]);
    buttons.forEach((button) => {
      button.classList.add(["waiting"]);
      button.classList.remove("hovered");
    });
  } else {
    inputArea.classList.remove(["waiting"]);
    buttons.forEach((button) => {
      button.classList.remove(["waiting"]);
      button.classList.add("hovered");
    });
  }
}

function showWaiting() {
  const history = document.getElementById("history");
  const emptyMessage = new HistoryEntryBot("").message();
  history.appendChild(renderMarkdown(emptyMessage));
  scrollToBottom(history);
  const bubble = history.lastChild;
  bubble.innerHTML = `<span class="placeholder" style="width: 30vw;"></span><span class="placeholder" style="width: 24vw;"></span><span class="placeholder" style="width: 26vw;"></span>`
}

/**
 * Sends request with received prompt to the backend.
 * @async
 * @param {string} text - received input.
 * @returns {Promise<HistoryEntryBot>}
 */
async function sendPrompt(text) {
  const session = await Session.instance();
  const response = await session.fetch("/session/prompt", {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
    },
    body: JSON.stringify({ prompt: text, chat_id: session.chatId }),
  });
  try {
    return HistoryEntryMessage.fromJSON(JSON.parse(response));
  } catch {
    /**/
  }

  if (response.type === "agent") return HistoryEntryBot.fromJSON(response);
  else {
    return HistoryEntryMessage.fromJSON(response);
  }
}

/**
 * Sends request with received prompt to the backend and displays response chunks.
 * @async
 * @param {string} text - received input.
 */
async function streamResponse(text) {
  const session = await Session.instance();
  session.fetch("/session/streaming", {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
    },
    body: JSON.stringify({ prompt: text, chat_id: session.chatId }),
  }).then(res => {
    const history = document.getElementById("history");
    const bubble = history.lastChild;

    const reader = res.body.getReader();
    const decoder = new TextDecoder();

    const converter = new showdown.Converter({
      smartIndentationFix: false,
      simpleLineBreaks: true,
      literalMidWordUnderscores: true,
      tables: true,
      tasklists: true,
      underline: true,
      strikethrough: true,
      requireSpaceBeforeHeadingText: true,
    });

    function read(text) {
      reader.read().then(({ done, value }) => {
        if (done) return;
        const chunk = decoder.decode(value, { stream: true });
        if (chunk.includes(`{"context"`)) {
          console.log(JSON.parse(chunk));
        } else {
          text += chunk;
          bubble.innerHTML = converter.makeHtml(text);
          read(text);
        }
      });
    }

    read("");
  });
}

/**
 * Sends request with filename to the backend.
 * @async
 * @param {string} path - path to the requested file.
 */
async function requestFile(path) {
  window.open(`/request_file/${path}`, "_blank");
}

/**
 * Renders Markdown to HTML with a Markdown parser/compiler.
 * @param {element} markdown input in Markdown
 * @returns {element} parsed HTML
 */
function renderMarkdown(markdown) {
  const converter = new showdown.Converter({
    smartIndentationFix: false,
    simpleLineBreaks: true,
    literalMidWordUnderscores: true,
    tables: true,
    tasklists: true,
    underline: true,
    strikethrough: true,
    requireSpaceBeforeHeadingText: true,
  });
  const markdownText = markdown.innerText;
  let htmlText = converter.makeHtml(markdownText);
  htmlText = `<div class="__markdown-content" >
  <span v-html="desc" class="node_description">${htmlText}</span>
  </div>`;
  markdown.innerHTML = htmlText;
  return markdown;
}

/**
 * Appends new entry to the chat history based on received response.
 * @param {HistoryEntry} response - message received from the server.
 */
function appendHistory(response) {
  if (response.isEmpty()) return;
  const history = document.getElementById("history");
  const markdownMessage = response.message();
  history.appendChild(renderMarkdown(markdownMessage));
  scrollToBottom(history);
}

/**
 * Get input from text area, send prompt request, block further input,
 * creates chat entries, scrolls chat to bottom and unblock input.
 * @summary Implementation of SEND button behavior.
 * @async
 */
async function sendButton() {
  const inputText = document.getElementById("input-text");
  if (!inputText.value) return;
  const prompt = inputText.value;
  textAreaInput(true);

  const session = await Session.instance();

  appendHistory(new HistoryEntryUser(prompt));
  inputText.value = "";
  showWaiting();

  if (session.streaming && prompt[0] !== "!" ) {
    streamResponse(prompt);
  } else {
    const historyEntry = await sendPrompt(prompt);
    const history = document.getElementById("history");
    const markdownMessage = historyEntry.message();
    const placeholder = history.lastChild;
    const message = renderMarkdown(markdownMessage);
    history.replaceChild(message, placeholder);
  }
  textAreaInput(false);
}

/**
 * Compose an element for querying a user for files.
 * @returns {Promise<Object>} A promise for creating a window for file selection.
 */
function selectFiles() {
  return new Promise((resolve) => {
    const input = document.createElement("input");
    input.type = "file";
    input.multiple = true;

    input.onchange = (_) => {
      resolve(input.files);
    };

    input.click();
  });
}

/**
 * Display a loader onto a screen.
 */
function showLoader() {
  const spinner = document.querySelector(".spinner-wrapper");
  spinner.style.visibility = "visible";
  spinner.querySelectorAll("*").forEach((child) => {
    child.style.visibility = "visible";
  });

  const overlay = document.querySelector(".overlay");
  overlay.style.display = "block";
}

/**
 * Hide a loader from a screen.
 */
function hideLoader() {
  const spinner = document.querySelector(".spinner-wrapper");
  spinner.style.visibility = "hidden";
  spinner.querySelectorAll("*").forEach((child) => {
    child.style.visibility = "hidden";
  });

  const overlay = document.querySelector(".overlay");
  overlay.style.display = "none";
}

/**
 * Uploads files to the server. Run when files are selected.
 * @async
 * @param {FileItem[]} files - An array file items.
 */
async function postFiles(fileItems) {
  // Init form
  const formData = new FormData();

  // For each file create corresponding entries
  Array.from(fileItems).forEach((fileItem) => {
    formData.append("files", fileItem.file);
    formData.append("tags", fileItem.tag);
    formData.append("file_types", fileItem.type);

    // Show uploaded image as a chat message
    if(fileItem.type == "png") {
      const reader = new FileReader();
      reader.onload = function(e) {
        const img = document.createElement("img");
        img.src = e.target.result;

        const history = document.getElementById("history");
        img.classList.add("history-user");
        history.appendChild(img);
        scrollToBottom(history);
      }
      reader.readAsDataURL(fileItem.file);
    }
  });

  await postFormData(formData);
}

/**
 * Send document URLs to server.
 * @async
 * @param {FileItem[]} files - An array file items.
 */
async function postUrls(fileItems) {
  // Init form
  const formData = new FormData();

  // For each file create corresponding entries
  Array.from(fileItems).forEach((fileItem) => {
    formData.append("urls", fileItem.url);
    formData.append("tags", fileItem.tag);
    formData.append("file_types", fileItem.type);
  });

  await postFormData(formData);
}

async function postFormData(formData) {
  const session = await Session.instance();
  formData.set("chat_id", session.chatId);

  textAreaInput(true);
  showLoader();
  const response = await session.fetch("/session/add_user_docs", { method: "POST", body: formData });

  let historyEntry;
  if (response.type === "file_action")
    historyEntry = HistoryEntryFileAction.fromJSON(response)
  else
    historyEntry = HistoryEntryMessage.fromJSON(response)
  hideLoader();
  appendHistory(historyEntry);
  textAreaInput(false);
}

/**
 * Updates highlighting of new filenames in the upload table.
 */
function updateUploadHighlight() {
  const table = globalThis.localUploadTable;
  const rows = table.rows().data().toArray();

  let sameFilenameFlag = false;

  rows.map((_rowIdx, i) => {
    const tag = table.cell(i, table.custom.tagColumn).node().innerText;
    const filename = table.cell(i, table.custom.newNameColumn).node().innerText;
    const field = table.cell(i, table.custom.newNameColumn).node()
      .childNodes[0];

    // Clear
    field.classList.remove("new-filename");
    field.classList.remove("same-filename");

    // Handle new filename
    const oldFilename = table
      .cell(i, table.custom.oldNameColumn)
      .node().innerText;
    if (filename !== oldFilename) {
      field.classList.add("new-filename");
    }

    rows.forEach((_rowIdx, otherI) => {
      if (i == otherI) return;
      const otherTag = table
        .cell(otherI, table.custom.tagColumn)
        .node().innerText;
      const otherFilename = table
        .cell(otherI, table.custom.newNameColumn)
        .node().innerText;
      if (filename == otherFilename && tag == otherTag) {
        sameFilenameFlag = true;
        field.classList.remove("new-filename");
        field.classList.add("same-filename");
      }
    });
  });

  document.getElementById("send-files-button").disabled = sameFilenameFlag;

  return sameFilenameFlag;
}

/**
 * Collects the information from the `localUploadTable`, calls `postFiles`,
 * closes the modal for uploading.
 */
function sendFiles() {
  const table = globalThis.localUploadTable;
  const rows = table.rows().data().toArray();

  // For each row, get information and file
  const collected = Array.from(
    rows.map((_rowIdx, i) => {
      let file = table.custom.files[i + 1];
      const name = table.cell(i, table.custom.newNameColumn).node().innerText;
      const tag = table.cell(i, table.custom.tagColumn).node().innerText;
      const type = table.cell(i, table.custom.typeColumn).node().innerText;

      // Rename file
      file = new File([file], name, {
        type: file.type,
        lastModified: file.lastModified,
      });

      return new FileItem(file, tag, type);
    })
  );

  const sameFilenameFlag = updateUploadHighlight();
  if (sameFilenameFlag) {
    return;
  }

  postFiles(collected);
  closeLocalUpload();
}

/**
 * Collects the information from the `urlUploadTable`, calls `postUrls`,
 * closes the modal for uploading.
 */
function sendUrls() {
  const table = globalThis.urlUploadTable;
  const rows = table.rows().data().toArray();

  // For each row, get information and file
  const collected = Array.from(
    rows.map((_rowIdx, i) => {
      let url = table.custom.urls[i + 1];
      const tag = table.cell(i, table.custom.tagColumn).node().innerText;
      const type = table.cell(i, table.custom.typeColumn).node().innerText;


      const fileItem = new FileItem();
      fileItem.url = url;
      fileItem.tag = tag;
      fileItem.type = type;

      return fileItem;
    })
  );

  postUrls(collected);
  closeUrlUpload();
}

/**
 * Opens modal for choosing the options for uploading:
 * it populates options to all of the files being uploaded.
 * @param {SelectizeOptions} typeOptions - Types supported.
 * @param {SelectizeOptions} tagOptions - Tags that were used by a client before.
 * @returns {Object} Contains tag, type, and buttons (submit and cancel) for adding listeners.
 */
function openInitialOptions(typeOptions, tagOptions) {
  const modal = document.getElementById("init-modal");
  if (modal.style.display === "flex") {
    closeInitialOptions();
  }
  modal.style.display = "flex";
  const initOptions = document.getElementById("init-options");

  const textType = document.createElement("p");
  const textTag = document.createElement("p");
  const selectType = document.createElement("select");
  const selectTag = document.createElement("select");

  textType.appendChild(document.createTextNode("Type:"));
  textTag.appendChild(document.createTextNode("Document:"));

  textType.classList.add("init-item");
  textTag.classList.add("init-item");
  selectType.classList.add("init-item");
  selectType.classList.add("no-backspace");
  selectTag.classList.add("init-item");

  initOptions.appendChild(textType);
  initOptions.appendChild(selectType);
  initOptions.appendChild(textTag);
  initOptions.appendChild(selectTag);

  $(selectTag).selectize({
    create: true,
    options: tagOptions.options,
    items: tagOptions.defaultOption ? [tagOptions.defaultOption.value] : null,
  });

  $(selectType).selectize({
    create: false,
    options: typeOptions.options,
    items: typeOptions.defaultOption ? [typeOptions.defaultOption.value] : null,
  });

  const button_submit = document.getElementById("init-submit");
  const button_cancel = document.getElementById("init-cancel");

  return {
    tag: selectTag,
    type: selectType,
    button_submit: button_submit,
    button_cancel: button_cancel,
  };
}

/**
 * Closes modal for choosing initial options.
 */
function closeInitialOptions() {
  const modal = document.getElementById("init-modal");
  const options = document.getElementById("init-options");
  modal.style.display = "none";
  options.textContent = "";
}

/**
 * Gets the initial options provided by the user from
 * the modal.
 * @param {SelectizeOptions} typeOptions - Types supported.
 * @param {SelectizeOptions} tagOptions - Tags that were used by a client before.
 * @returns {Promise<Object>} Object with tag and type.
 */
function setInitialOptions(typeOptions, tagOptions) {
  return new Promise((resolve, reject) => {
    const initialOptions = openInitialOptions(typeOptions, tagOptions);
    initialOptions.button_submit.addEventListener("click", function (_) {
      const tagValue = $(initialOptions.tag)[0].selectize.getValue();
      const typeValue = $(initialOptions.type)[0].selectize.getValue();

      if (tagValue)
        tagOptions.defaultOption = new SelectizeOption(tagValue, tagValue);
      if (typeValue)
        typeOptions.defaultOption = new SelectizeOption(typeValue, typeValue);

      resolve();
      closeInitialOptions();
    });
    initialOptions.button_cancel.addEventListener("click", function (_) {
      closeInitialOptions();
      reject("Initial modal was closed");
    });
  });
}

/**
 * Opens modal for entering component name.
 */
async function openComponent() {
  const modal = document.getElementById("component-modal");
  if (modal.style.display === "flex") {
    closeComponent();
  }
  modal.style.display = "flex";

  const button_submit = document.getElementById("component-submit");
  const button_cancel = document.getElementById("component-cancel");

  button_submit.addEventListener("click", sendComponent);
  button_cancel.addEventListener("click", closeComponent);
}

/**
 * Adds document associated with the component to context.
 */
async function sendComponent() {
  textAreaInput(true);
  showLoader();

  const session = await Session.instance();
  const name = document.getElementById("component-name");
  const response = await session.fetch("/session/add_component", {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
    },
    body: JSON.stringify({ prompt: name.value, chat_id: session.chatId }),
  });

  let historyEntry;
  if (response.type === "file_action")
    historyEntry = HistoryEntryFileAction.fromJSON(response)
  else
    historyEntry = HistoryEntryMessage.fromJSON(response)

  hideLoader();
  appendHistory(historyEntry);
  textAreaInput(false);
  closeComponent();
}

/**
 * Closes modal for choosing component.
 */
function closeComponent() {
  const modal = document.getElementById("component-modal");
  const name = document.getElementById("component-name");
  modal.style.display = "none";
  name.value = "";

  const button_submit = document.getElementById("component-submit");
  const button_cancel = document.getElementById("component-cancel");
  button_submit.removeEventListener("click", sendComponent);
  button_cancel.removeEventListener("click", closeComponent);
}

/**
 * Show an exception with the message provided.
 * the modal.
 * @param {Exception | string} error - An exception or exception message.
 * @param {string} context - A description what has happened to provide a context to a user.
 */
function reportException(error, context) {
  if (String(error).includes("JSON.parse")) {
    error = "JSON parsing error. Server returned a non-JSON response."
  }
  currentMessage = `${context} ${error}`;
  const history = document.querySelector("#history");
  if (history.children.length >= 1) {
    const lastIndex = history.children.length - 1;
    const history = document.querySelector("#history");
    const prevMessage = history.children[lastIndex].innerText;

    // Prevent duplicates.
    if (prevMessage === currentMessage) {
      return
    }
  }
  appendHistory(
    new HistoryEntryMessage(
      "error",
      currentMessage
    )
  );
}

/**
 * Gets the files from the user, asks for default options, saves the files
 * and prints corresponding information.
 * @async
 */
async function chooseFiles() {
  const table = globalThis.localUploadTable;

  const newFiles = Array.from(await selectFiles());

  let typeOptions = TypeOptions.getInstance();
  if (typeOptions === undefined) typeOptions = await fetchTypeOptions();
  table.custom.tagOptions = await fetchTagOptions();

  let initialOptions = {};
  try {
    await setInitialOptions(
      typeOptions.selectizeOptions,
      table.custom.tagOptions
    );
  } catch (_) {
    return;
  }

  newFiles.forEach((file) => {
    // Update table
    const id = table.custom.uniqueId + 1;
    table.custom.uniqueId = id;
    table.custom.files[id] = file;
    const newRow = table.row
      .add(
        $(`<tr id="${id}">
           <td><pre spellcheck="false">${file.name}</pre></td>
           <td><pre id="new-name" contenteditable="true" spellcheck="false">${file.name}</pre></td>
           <td><select class='tag-dropdown'></select></td>
           <td><select class='tag-dropdown no-backspace'></select></td>
           <td><span class="row-remove-span">&times;</span>
         </tr>`)[0]
      )
      .draw()
      .node();

    // Handle input of new filename
    const newFilename = $(newRow).find("pre").eq(table.custom.newNameColumn);
    const oldName = $(newRow).find("pre").eq(table.custom.oldNameColumn);
    const resetSameFilename = () => {
      // If current had the same filename => remove all other "same-filename"
      // and add "new-filename" if needed
      if (newFilename[0].classList.contains("same-filename")) {
        document.getElementById("send-files-button").disabled = false;
        globalThis.localUploadTable.rows().every((rowIdx) => {
          const otherNewFilename = table
            .cell(rowIdx, table.custom.newNameColumn)
            .node().childNodes[0];
          const otherOldFilename = table
            .cell(rowIdx, table.custom.oldNameColumn)
            .node().childNodes[0];

          otherNewFilename.classList.remove("same-filename");
          if (otherNewFilename.innerText !== otherOldFilename.innerText)
            otherNewFilename.classList.add("new-filename");
        });
      }

      // Highlight if not equal to the initial filename
      if (newFilename[0].innerText !== oldName[0].innerText) {
        newFilename[0].classList.add("new-filename");
      } else {
        newFilename[0].classList.remove("new-filename");
      }
    };

    newFilename.on("keyup keypress keydown", (event) => {
      resetSameFilename();

      // Disable enter
      const keyCode = event.keyCode ? event.keyCode : event.which;
      if (keyCode === 13 && !event.shiftKey) {
        event.preventDefault();
        newFilename[0].blur();
      }
    });

    // "Remove" button for each row
    const closeButton = $(newRow).find("span.row-remove-span").eq(0);
    closeButton.on("click", function () {
      const id = $(newRow)[0].id;
      delete table.custom.files[id];
      table.row(newRow).remove().draw(false);
      updateUploadHighlight();
    });

    // Create dropdowns
    createTagDropdown(
      $(newRow).find("td").eq(table.custom.tagColumn),
      table.custom.tagOptions,
      resetSameFilename
    );
    createTypeDropdown(
      $(newRow).find("td").eq(table.custom.typeColumn),
      typeOptions.selectizeOptions,
      typeOptions.resolveType(file.name)
    );
  });
  updateUploadHighlight();
}

/**
 * Gets information about files that client has uploaded to the server.
 * @async
 * @returns {Promise<FileServerInfo[]>} A promise with a list of objects,
 * each entry describes a file.
 */
async function fetchFilesInfo() {
  const session = await Session.instance();
  try {
    const data = await session.fetch(
      "/session/files_info",
      {
        method: "POST",
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({
          id: session.chatId,
        }),
      }
    );
    if (data?.type === "error") {
      appendHistory(new HistoryEntryMessage(
        "error",
        `Could not refresh while fetching files information: ${data.message}`
      ));
      Session._instance = await Session.newSession();
      return null;
    }
    return FileServerInfo.arrayFromJSON(data);
  } catch (error) {
    const errorObject = await error;
    const errorMessage = errorObject.message;
    appendHistory(
      new HistoryEntryMessage(
        "error",
        `Could not refresh while fetching files information: ${errorMessage}`
      )
    );
    Session._instance = await Session.newSession();
    return null;
  }
}

/**
 * Gets previously uploaded tags of documents.
 * @async
 * @returns {Promise<SelectizeOptions>} A promise with a list of options.
 */
async function fetchTagOptions() {
  const session = await Session.instance();
  try {
    const data = await session.fetch(
      "/session/tag_options",
      {
        method: "POST",
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({
          id: session.chatId,
        }),
      }
    );
    return SelectizeOptions.fromJSON(data);
  } catch (error) {
    const errorObject = await error;
    const errorMessage = errorObject.message;
    appendHistory(
      new HistoryEntryMessage(
        "error",
        `Could not refresh while fetching tag options: ${errorMessage}`
      )
    );
    Session._instance = await Session.newSession();
    return null;
  }
}

/**
 * Gets supported types for the files.
 * @async
 * @returns {Promise<TypeOptions>} A promise with a list of options.
 */
async function fetchTypeOptions() {
  const session = await Session.instance();
  try {
    const data = await session.fetch("/type_options");
    return TypeOptions.fromJSON(data);
  } catch (error) {
    const errorObject = await error;
    const errorMessage = errorObject.message;
    appendHistory(
      new HistoryEntryMessage(
        "error",
        `Could not refresh while fetching supported types: ${errorMessage}`
      )
    );
    Session._instance = await Session.newSession();
    return null;
  }
}

/**
 * Creates dropdown for a document(tag) of the file in `localUploadTable`. Updates
 * all the dropdowns when user enters new tag.
 * @param {HTMLElement|jQuery} cell - jQuery cell of the table.
 * @param {SelectizeOptions} tagOptions - An array of options with value and text.
 * @param {SelectizeOption} [initialTag=null] - An initial option.
 * @param {function(): void} [callback=null] - Callback on change.
 */
function createTagDropdown(cell, tagOptions, callback = null) {
  // Create Selectize object
  $(cell).html("<select class='tag-dropdown'></select>");
  const $select = $(cell)
    .find(".tag-dropdown")
    .selectize({
      options: tagOptions.options,
      create: true,
      onChange: callback,
      onItemAdd: function (value, _$item) {
        addGlobalTagOption(value);
      },
    });

  // Include initial tag
  if (tagOptions.defaultOption) {
    const selectize = $select[0].selectize;
    selectize.addOption(tagOptions.defaultOption);
    selectize.addItem(tagOptions.defaultOption.value);
  }
}

/**
 * Creates dropdown for a type of the file.
 * @param {HTMLElement|jQuery} cell - jQuery cell of the table.
 * @param {SelectizeOptions} tagOptions - An array of options with value and text.
 * @param {SelectizeOption} initialType - Initial option.
 */
function createTypeDropdown(cell, typeOptions, initialType = null) {
  // Create Selectize object with predefined types
  $(cell).html("<select class='tag-dropdown no-backspace'></select>");
  $(cell)
    .find(".tag-dropdown")
    .selectize({
      options: typeOptions.options,
      create: false,
      items: initialType ? [initialType.value] : null,
    });
}

/**
 * Callback for updating all Selectize dropdowns of tag of the currently opened upload table.
 * when new tag is entered.
 * @param {string} tag - Text of the new option.
 */
function addGlobalTagOption(tag) {
  // Determine which table is currently being displayed.
  let table = null;
  const url_upload_menu = document.getElementById("url-upload-menu");
  const local_upload_menu = document.getElementById("local-upload-menu");

  if (url_upload_menu.style.display === "flex") {
    table = globalThis.urlUploadTable;
  }

  if (local_upload_menu.style.display === "flex") {
    table = globalThis.localUploadTable;
  }

  if (table === null) {
    return;
  }

  if (!table.custom.tagOptions.options.some((option) => option.value === tag)) {
    const newOption = new SelectizeOption(tag, tag);
    table.custom.tagOptions.options.push(newOption);
    updateAllDropdowns(newOption);
  }
}

/**
 * Adds a new option for all Selectize dropdowns of tag of the currently opened upload table.
 * @param {SelectizeOption} tag - Tag with value and text.
 */
function updateAllDropdowns(newOption) {
  // Determine which table is currently being displayed.
  let table = null;
  const url_upload_menu = document.getElementById("url-upload-menu");
  const local_upload_menu = document.getElementById("local-upload-menu");

  if (url_upload_menu.style.display === "flex") {
    table = globalThis.urlUploadTable;
  }

  if (local_upload_menu.style.display === "flex") {
    table = globalThis.localUploadTable;
  }

  if (table === null) {
    return;
  }

  table.rows().every(function (rowIdx) {
    const cell = table.cell(rowIdx, table.custom.tagColumn).node();
    const $select = $(cell).find(".tag-dropdown")[0].selectize;
    $select.addOption(newOption);
  });
}

/**
 * Fetches the information about client files and inserts corresponding
 * rows into `manageTable`.
 * @async
 */
async function updateManageTable() {
  const table = globalThis.manageTable;
  const emptySpan = "<span class='empty'>&mdash;</span>";
  // For each file create entry in table
  const files = await fetchFilesInfo();
  // Save selected
  const rowIds = [];
  const previouslySelected = getSelectedFileServerInfos();
  // Redraw table
  table.clear().draw();
  files.forEach((file) => {
    const tag = file.tag === "" ? emptySpan : file.tag;
    const filename = file.name === "" ? emptySpan : file.filename;
    const rowId = table.rows().count();
    const checked = file.context ? 'checked=""' : "";

    table.row.add(
      $(`<tr id="${rowId}" docId="${file.id}">
           <td><input type="checkbox" class="manage-checkbox select-row" data-table="manage-table" row-id="${rowId}"></input></td>
           <td><pre spellcheck="false">${emptySpan}</pre></td>
           <td><pre spellcheck="false">${tag}</pre></td>
           <td><pre spellcheck="false">${filename}</pre></td>
           <td><input type="checkbox" class="manage-checkbox" ${checked} disabled=""</input></td>
         </tr>`)[0]
      )
      .draw()
      .node();

    // If previously selected => store
    const isSelected = previouslySelected.some((fileInfo) => {
      return fileInfo.filename == file.filename && fileInfo.tag == file.tag;
    });
    if (isSelected) {
      rowIds.push(rowId);
    }
  });

  // Checkbox for a row
  $(".select-row").click(function () {
    const table = $(this).data("table");

    // If one of rows is not selected => deselect "select-all"
    if (!this.checked) {
      $("input.select-all[data-table='" + table + "']").prop("checked", false);
    }

    // If all rows are selected => select "select-all"
    const rowsCount = $(
      "input.select-row[data-table='" + table + "']:checked"
    ).length;
    const selectCount = $(
      "input.select-row[data-table='" + table + "']"
    ).length;
    if (rowsCount == selectCount) {
      $("input.select-all[data-table='" + table + "']").prop("checked", true);
    }
  });

  // Unselect global checkbox
  $("input.select-all[data-table='manage-table']").prop("checked", false);

  // Reselect
  rowIds.forEach(function (rowId) {
    $(
      "input.select-row[data-table='manage-table'][row-id='" + rowId + "']"
    ).prop("checked", true);
  });
  const rowsCount = $(
    "input.select-row[data-table='manage-table']:checked"
  ).length;
  const selectCount = $("input.select-row[data-table='manage-table']").length;
  if (rowsCount == 0) {
    $("input.select-all[data-table='manage-table']").prop("checked", false);
  } else if (rowsCount == selectCount) {
    $("input.select-all[data-table='manage-table']").prop("checked", true);
  }
}

/**
 * Check whether there are selected files
 */
function checkButtonState() {
  const rowsCount = $(
    "input.select-row[data-table='manage-table']:checked"
  ).length;
  if (rowsCount != 0) {
    enableButtons();
  } else {
    disableButtons();
  }
}

/**
 * Enable buttons when there are selected files
 */
function enableButtons() {
  globalThis.manageButtons.forEach(function (button) {
    button.disabled = false;
  });
}

/**
 * Disable buttons when there are no selected files
 */
function disableButtons() {
  globalThis.manageButtons.forEach(function (button) {
    button.disabled = true;
  });
}

/*
 * Go through rows of `manageTable` and extract all.
 * selected files information.
 * @returns {FileServerInfo[]} selected files.
 */
function getSelectedFileServerInfos() {
  const table = globalThis.manageTable;
  const selectedFiles = [];

  // Iterate through each row in the table
  table.rows().every(function (i) {
    const row = this.node();
    const checkbox = $(row).find(".select-row");

    if (!checkbox.is(":checked")) {
      return;
    }

    const id = row.getAttribute("docId");
    const tag = table.cell(i, 2).node().innerText;
    const filename = table.cell(i, 3).node().innerText;
    const context = table.cell(i, 4).node().children[0].checked;

    selectedFiles.push(new FileServerInfo(
      id,
      filename,
      tag == "—" ? "" : tag,
      context,
    ));
  });

  return selectedFiles;
}

/**
 * Executes managing request and appends result to the history.
 * @async
 * @param {string} endpoint - The name of the endpoint to use.
 * @returns {Promise<void>}
 * @throws {Error} Raised when the passed endpoint is not supported.
 */
async function manageRequest(endpoint) {
  let processingAnnotation = null;
  switch(endpoint) {
    case "/session/load_chat_docs":
      processingAnnotation = "Loading...";
      break;
    case "/session/unload_chat_docs":
      processingAnnotation = "Unloading...";
      break;
    case "/session/refresh_user_docs":
      processingAnnotation = "Refreshing...";
      break;
    case "/session/remove_chat_docs":
      processingAnnotation = "Removing...";
      break;
    default:
      throw new Error("Endpoint not supported");
  }

  const fileServerInfos = getSelectedFileServerInfos();
  const session = await Session.instance();

  textAreaInput(true);
  const annotatedFileDescriptions = fileServerInfos
    .map((fileServerInfo) => fileServerInfo.toFileDescription())
    .map((fileDescription) => {
      return new FileDescriptionAnnotated(fileDescription, "processing", processingAnnotation)
    });

  annotateTable(annotatedFileDescriptions, globalThis.manageTable);
  const body = {
    document_ids: fileServerInfos.map((item) => item.id),
  }
  if (endpoint !== "")
    body.chat_id = session.chatId;

  const response = await session.fetch(endpoint, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
    },
    body: JSON.stringify(body),
  });

  try {
    if (response.type === "file_action") {
      const historyEntry = HistoryEntryFileAction.fromJSON(response)
      appendHistory(historyEntry);
      await updateManageTable();
      annotateTable(historyEntry.getAnnotated(), globalThis.manageTable);
    } else {
      const historyEntry = HistoryEntryMessage.fromJSON(response);
      appendHistory(historyEntry);
      closeManage();
    }
  } catch (e) {
    console.error("#1", e);
  }

  textAreaInput(false);
}

/**
 * Loads selected documents to the context.
 */
function loadDocuments() {
  manageRequest("/session/load_chat_docs");
}

/**
 * Unloads selected documents from the context.
 */
function unloadDocuments() {
  manageRequest("/session/unload_chat_docs");
}

/**
 * Refreshes selected documents.
 */
function refreshDocuments() {
  manageRequest("/session/refresh_user_docs");
}

/**
 * Removes selected files from server.
 */
function removeFiles() {
  manageRequest("/session/remove_chat_docs");
}

/**
 * Universal method for closing modals.
 * @param {string} id - Id of the modal
 */
function closeModal(id) {
  if (id === "local-upload-menu") {
    closeLocalUpload();
  } else if (id === "manage-menu") {
    closeManage();
  }
}

globalThis.onclick = function (event) {
  if (event.target.classList.contains("modal")) {
    closeModal(event.target.id);
  } else if (event.target.id !== "status" && event.target.id !== "status-dot") {
    document.getElementById("status-details").classList.add("hidden");
  }
};


/**
 * Opens modal for picking source from which files will be uploaded.
 */
function openUploadSource() {
  const modal = document.getElementById("upload-source-modal");

  // Open modal
  modal.style.display = "flex";

  const button_local = document.getElementById("upload-source-local");
  const button_url = document.getElementById("upload-source-url");

  button_local.addEventListener("click", uploadLocal);
  button_url.addEventListener("click", uploadUrl);
}

async function uploadLocal() {
  closeUploadSource();
  openLocalUpload();

}

async function uploadUrl() {
  closeUploadSource();
  openUrlUpload();
}

/**
 * Closes modal for picking upload source.
 */
function closeUploadSource() {
  const modal = document.getElementById("upload-source-modal");

  // Close modal
  modal.style.display = "none";


  const button_local = document.getElementById("upload-source-local");
  const button_url = document.getElementById("upload-source-url");
  button_local.removeEventListener("click", uploadLocal);
  button_url.removeEventListener("click", uploadUrl);
}

/**
 * Opens modal for uploading files with a table.
 */
function openLocalUpload() {
  const table = globalThis.localUploadTable;
  const modal = document.getElementById("local-upload-menu");

  // Open modal
  modal.style.display = "flex";
  table.custom.files = {};
  table.custom.uniqueId = 0;
  table.custom.tagOptions = [];
}

/**
 * Closes modal for uploading and cleans up the data.
 */
function closeLocalUpload() {
  const table = globalThis.localUploadTable;
  const modal = document.getElementById("local-upload-menu");

  // Close modal
  modal.style.display = "none";
  table.clear().draw();
  table.custom.files = {};
  table.custom.uniqueId = 0;
  table.custom.tagOptions = null;
}

/**
 * Compose an element for querying a user for url.
 * @returns {Promise<?string>} A promise that resolves to url or null if user cancels.
 */
function selectUrl() {
  const modal = document.getElementById("select-url-modal");
  const url_address = document.getElementById("url-address");
  modal.style.display = "flex";
  url_address.value = "";

  const button_submit = document.getElementById("select-url-submit");
  const button_cancel = document.getElementById("select-url-cancel");

  return new Promise((resolve) => {
    button_submit.addEventListener("click", () => {
      modal.style.display = "none";
      resolve(url_address.value);
    }, { once: true });
    button_cancel.addEventListener("click", () => {
      modal.style.display = "none";
      resolve(null);
    }, { once: true });
  });
}

/**
 * Opens menu for uploading URLs with a table.
 */
function openUrlUpload() {
  const table = globalThis.urlUploadTable;
  const modal = document.getElementById("url-upload-menu");

  // Open modal
  modal.style.display = "flex";
  table.custom.urls = {};
  table.custom.uniqueId = 0;
  table.custom.tagOptions = [];
}

/**
 * Closes modal for uploading URLs and cleans up the data.
 */
function closeUrlUpload() {
  const table = globalThis.urlUploadTable;
  const modal = document.getElementById("url-upload-menu");

  // Close modal
  modal.style.display = "none";
  table.clear().draw();
  table.custom.urls = {};
  table.custom.uniqueId = 0;
  table.custom.tagOptions = null;
}

async function chooseUrl() {
  const table = globalThis.urlUploadTable;

  const url = await selectUrl();
  if (url == null) {
    return;
  }

  let typeOptions = TypeOptions.getInstance();
  if (typeOptions === undefined) typeOptions = await fetchTypeOptions();
  table.custom.tagOptions = await fetchTagOptions();

  const pdfTypeOption = typeOptions
    .selectizeOptions
    .options
    .find((option) => option.value === "pdf");

  if (pdfTypeOption === undefined) {
    appendHistory(new HistoryEntryBot("*You cannot upload PDF from URL as your model doesn't support that filetype!*"))
    return;
  }

  let pdfTypeOptions = new SelectizeOptions(
    Array.of(pdfTypeOption),
    pdfTypeOption
  );


  let initialOptions = {};
  try {
    await setInitialOptions(
      pdfTypeOptions,
      table.custom.tagOptions
    )
  } catch (_) {
    return;
  }

  const id = table.custom.uniqueId + 1;
  table.custom.uniqueId = id;
  table.custom.urls[id] = url;

  const newRow = table.row.add(
        $(`<tr id="${id}">
           <td><pre spellcheck="false">${url}</pre></td>
           <td><select class='tag-dropdown'></select></td>
           <td><select class='tag-dropdown no-backspace'></select></td>
           <td><span class="row-remove-span">&times;</span></td>
         </tr>`)[0]
    ).draw().node();

  const closeButton = $(newRow).find("span.row-remove-span").eq(0);
  closeButton.on("click", function () {
    const id = $(newRow)[0].id;
    delete table.custom.urls[id];
    table.row(newRow).remove().draw(false);
  });

  // Create dropdowns
  createTagDropdown(
    $(newRow).find("td").eq(table.custom.tagColumn),
    table.custom.tagOptions,
    null
  );

  createTypeDropdown(
    $(newRow).find("td").eq(table.custom.typeColumn),
    pdfTypeOptions,
    pdfTypeOption
  );


}

/**
 * Opens modal for managing files.
 */
async function openManage() {
  disableButtons();
  const modal = document.getElementById("manage-menu");

  // Open modal
  modal.style.display = "flex";
  updateManageTable();
}

/**
 * Closes modal for managing files and cleans up the data.
 */
function closeManage() {
  const table = globalThis.manageTable;
  const modal = document.getElementById("manage-menu");

  // Close modal
  modal.style.display = "none";
  table.clear().draw();
}

/**
 * Upvote the current chat.
 */
async function upvote() {
  saveFeedback(true);
}

/**
 * Downvote the current chat.
 */
async function downvote() {
  saveFeedback(false);
}

/**
 * Save chat feedback.
 */
async function saveFeedback(feedback) {
  const session = await Session.instance();
  const response = await session.fetch("/session/feedback", {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
    },
    body: JSON.stringify({ id: session.chatId, feedback: feedback }),
  });
  appendHistory(new HistoryEntryBot("Saved feedback"));
}

/**
 * Open/close details of the status.
 */
function toggleStatusDetails() {
  const div = document.getElementById("status-details");
  if (div.classList.contains("hidden")) {
    div.classList.remove("hidden");
  } else {
    div.classList.add("hidden");
  }
}

/**
 * Handle parameters of the URL.
 */
function handleSearchParams() {
  const searchParams = new URL(window.location.href).searchParams;

  // PDF
  const pdfUrl = searchParams.get("pdfUrl");
  if (pdfUrl) {
    postUrls([
      {
        url: pdfUrl,
        tag: "from_url",
        type: "pdf",
      },
    ]);
  }

  // Preload by name
  const tags = searchParams.get("sharedTag");
  if (tags) {
    const formData = new FormData();
    tags.split(",").forEach((tag) => formData.append("tags", tag));
    postFormData(formData);
  }
}

function getPdfUrlFromQuery() {
  const url = new URL(window.location.href);
  return url.searchParams.get("pdfUrl");
}

/**
 * Sets status of the connection.
 * @param {string} text - Status of the connection.
 * @param {string|null} [statusDotStyle=null] - style of the status dot.
 */
function setStatusText(text, statusDotStyle = null) {
  const statusDot = document.getElementById("status-dot");
  const statusDetails = document.getElementById("status-details");

  if (statusDotStyle !== null) statusDot.classList = [statusDotStyle];

  statusDetails.innerText = text;
}

/**
 * Sets status  of the connection by the status code returned from the backend.
 * @param {number} code - Status code.
 */
function setStatusByCode(code) {
  entries = [
    [1000, "Preparing the model...", "status-preparing"],
    [1001, "Connected", "status-connected"],
    [1002, "Reloading the model...", "status-preparing"],
    [2000, "New session in queue", "status-queue"],
    [2001, "Uploading documents in queue", "status-queue"],
    [2002, "Loading documents in queue", "status-queue"],
    [2003, "Unloading documents in queue", "status-queue"],
    [2004, "Refreshing documents in queue", "status-queue"],
    [2005, "Removing documents in queue", "status-queue"],
    [2006, "Prompt in queue", "status-queue"],
    [3000, "Creating new session", "status-processing"],
    [3001, "Uploading documents", "status-processing"],
    [3002, "Loading documents...", "status-processing"],
    [3003, "Unloading documents...", "status-processing"],
    [3004, "Refreshing documents...", "status-processing"],
    [3005, "Removing documents...", "status-processing"],
    [3006, "Generating answer...", "status-processing"],
  ];
  let statusNotSet = true;
  for (let i = 0; i < entries.length; i++) {
    const [currentCode, text, statusDotStyle] = entries[i];
    if (currentCode === code) {
      setStatusText(text, statusDotStyle);
      statusNotSet = false;
    }
  }

  if (statusNotSet) setStatusText(`Could not recognize code: ${code}`);
}

// Run when DOM is loaded
document.addEventListener("DOMContentLoaded", () => {
  // Session.setupWebsocket(5, 5);
  Session.instance();
  setupSystemState();

  if (!("ontouchstart" in document.documentElement)) {
    const statusButton = document.getElementById("status");
    const details = document.getElementById("status-details");
    statusButton.disabled = true;
    statusButton.addEventListener("mouseenter", () => {
      details.classList.remove("hidden");
    });
    statusButton.addEventListener("mouseleave", () => {
      details.classList.add("hidden");
    });
  }

  const textArea = document.getElementById("input-text");
  // Send prompt on CTRL+ENTER
  textArea.onkeydown = (event) => {
    if (event.ctrlKey && event.key == "Enter") {
      sendButton();
      return;
    }
  };

  // Table for uploading
  const localUploadTable = $("#local-upload-table").DataTable({
    paging: false,
    info: false,
    searching: false,
    ordering: true,
    autoWidth: false,
    lengthChange: false,
    columnDefs: [
      {
        targets: [2, 3, 4],
        orderable: false,
      },
    ],
    language: {
      emptyTable: "No files selected",
    },
  });

  globalThis.localUploadTable = localUploadTable;

  localUploadTable.custom = {
    files: {},
    uniqueId: 0,
    tagOptions: null,
    oldNameColumn: 0,
    newNameColumn: 1,
    tagColumn: 2,
    typeColumn: 3,
  };

  localUploadTable.on("draw", function () {
    const button = document.getElementById("send-files-button");
    if (localUploadTable.rows().count() == 0) {
      button.disabled = true;
    } else {
      button.disabled = false;
    }
  });

  // Table for urls uploading
  const urlUploadTable = $("#url-upload-table").DataTable({
    paging: false,
    info: false,
    searching: false,
    ordering: true,
    autoWidth: false,
    lengthChange: false,
    columnDefs: [
      {
        targets: [1, 2, 3],
        orderable: false,
      },
    ],
    language: {
      emptyTable: "No URLs entered",
    },
  });

  globalThis.urlUploadTable = urlUploadTable;

  urlUploadTable.custom = {
    urls: {},
    uniqueId: 0,
    tagOptions: null,
    tagColumn: 1,
    typeColumn: 2,
  };

  urlUploadTable.on("draw", function () {
    const button = document.getElementById("send-urls-button");
    if (urlUploadTable.rows().count() == 0) {
      button.disabled = true;
    } else {
      button.disabled = false;
    }
  });

  // Custom sorting function for the checkbox column
  $.fn.dataTable.ext.order["dom-checkbox"] = function (_settings, col) {
    return this.api()
      .column(col, { order: "index" })
      .nodes()
      .map(function (td, _i) {
        return $("input", td).prop("checked") ? "1" : "0";
      });
  };

  // Table for managing files
  const manageTable = $("#manage-table").DataTable({
    paging: false,
    info: false,
    searching: false,
    ordering: true,
    autoWidth: false,
    lengthChange: false,
    language: {
      emptyTable: "No files uploaded",
    },
    columnDefs: [
      {
        // Disable sorting for checkbox
        targets: [0],
        orderable: false,
      },
      {
        targets: [-1],
        orderDataType: "dom-checkbox",
      },
    ],
    // Switch default sorting column on filename
    order: [[3, "asc"]],
  });

  // Add "select-all" checkbox
  $(".select-all").click(function () {
    const table = $(this).data("table");
    $("input.select-row[data-table='" + table + "']").prop(
      "checked",
      this.checked
    );
  });

  // Add event listeners for checkboxes
  $(".select-all").on("click", checkButtonState);
  manageTable.on("change", ".select-row", function () {
    checkButtonState();
  });

  globalThis.manageTable = manageTable;

  const manageButtons = [
    document.getElementById("ctx-add-button"),
    document.getElementById("ctx-remove-button"),
    document.getElementById("refresh-button"),
    document.getElementById("remove-button"),
  ];
  globalThis.manageButtons = manageButtons;

  // Disable removing Selectize option on backspace
  const originalKeyDown = Selectize.prototype.onKeyDown;
  Selectize.prototype.onKeyDown = function (e) {
    if (e.keyCode === 8 && $(this.$input).hasClass("no-backspace")) {
      e.preventDefault();
      return;
    }
    originalKeyDown.apply(this, arguments);
  };

  handleSearchParams();
  pdfUrl = getPdfUrlFromQuery();
  if (pdfUrl) {
    postUrls([
      {
        url: pdfUrl,
        tag: "from_url",
        type: "pdf",
      },
    ]);
  }
});

function download(filename, text) {
  const element = document.createElement("a");
  element.setAttribute("href", "data:text/plain;charset=utf-8," + encodeURIComponent(text));
  element.setAttribute('download', filename);
  element.style.display = 'none';
  document.body.appendChild(element);
  element.click();
  document.body.removeChild(element);
}

async function exportChatHistory() {
  const session = await Session.instance();
  const history = await session.fetch("/session/export_chat_history", {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
    },
    body: JSON.stringify({ id: session.chatId }),
  });
  download("history.json", JSON.stringify(history));
}
