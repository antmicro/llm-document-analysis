/*
 * Copyright (c) 2026 Antmicro <www.antmicro.com>
 *
 * SPDX-License-Identifier: Apache-2.0
 */


/**
 * Represents information about a single device of a system.
 * @class
 * @property {number} util - Device utilization rate.
 * @property {number} ram - Device memory utilization.
 * @property {number} used - Used device memory in GB.
 * @property {number} total - Total device memory in GB.
 */
class DeviceInfo {
  /**
   * Represents information about a single device of a system.
   * @constructor
   * @param {number} util - Device utilization rate.
   * @param {number} ram - Device memory utilization.
   * @param {number} used - Used device memory in GB.
   * @param {number} total - Total device memory in GB.
   */
  constructor(util, ram, used, total) {
    this.util = util;
    this.ram = ram;
    this.used = used;
    this.total = total;
  }

  /**
   * Creates instance from JSON object.
   * @static
   * @param {Object} json - JSON object.
   * @returns {DeviceInfo} New instance.
   */
  static fromJSON(json) {
    return new DeviceInfo(json.util, json.ram, json.used, json.total);
  }
}

/**
 * Represents state of the system.
 * @class
 * @property {DeviceInfo} cpuInfo - Information about CPU.
 * @property {DeviceInfo[]} gpuInfos - Information about GPUs.
 */
class SystemState {
  /**
   * Represents state of the system.
   * @constructor
   * @param {DeviceInfo} cpuInfo - Information about CPU.
   * @param {DeviceInfo[]} gpuInfos - Information about GPUs.
   */
  constructor(cpuInfo, gpuInfos) {
    this.cpuInfo = cpuInfo;
    this.gpuInfos = gpuInfos;
  }

  /**
   * Appends device information into the row.
   * @param {HTMLTableRowElement} row - Table row.
   * @param {DeviceInfo} deviceInfo - Device information.
   * @param {string} deviceTitle - Device title.
   * @param {string} memoryTitle - Memory title.
   */
  fillDevice(row, deviceInfo, deviceTitle, memoryTitle) {
    const setColor = (cell, value) => {
      if(value < 33.33) cell.classList.add('green')
      else if(value < 66.67) cell.classList.add('yellow')
      else cell.classList.add('red')
    }

    row.insertCell(-1).innerHTML = deviceTitle;
    row.insertCell(-1).innerHTML = deviceInfo.util + "%";
    setColor(row.cells[row.cells.length-1], deviceInfo.util)
    row.insertCell(-1).innerHTML = memoryTitle;
    row.insertCell(-1).innerHTML = deviceInfo.ram + "% ";
    setColor(row.cells[row.cells.length-1], deviceInfo.ram)
    row.insertCell(-1).innerHTML = "(" + deviceInfo.used + "/" + deviceInfo.total + " GB)";
  }

  /**
   * Inserts the system information into the table row.
   * @param {HTMLTableRowElement} row - Table row.
   */
  fillRow(row) {
    this.fillDevice(row, this.cpuInfo, "CPU: ", "| RAM: ");
    this.gpuInfos.forEach((gpuInfo, i) => {
      const gpuTitle = " | GPU" + String(i) + " util: ";
      const vramTitle = "| GPU" + String(i) + " VRAM: ";
      this.fillDevice(row, gpuInfo, gpuTitle, vramTitle);
    })
  }

  /**
   * Creates instance from JSON object.
   * @static
   * @param {Object} json - JSON object.
   * @returns {SystemState} New instance.
   */
  static fromJSON(json) {
    const infos = json.data;
    return new SystemState(
      DeviceInfo.fromJSON(infos[0]), infos.slice(1).map((info) => DeviceInfo.fromJSON(info))
    );
  }
}

/*
 * Represents an option for Selectize dropdown.
 * @class
 * @property {string} value - Value of the option.
 * @property {string} text - Text to be printed.
 */
class SelectizeOption {
  /**
   * Represents an option for Selectize dropdown.
   * @constructor
   * @param {string} value - Value of the option.
   * @param {string} text - Text to be printed.
   */
  constructor(value, text) {
    this.value = value;
    this.text = text;
  }
}

/**
 * Collection wrapper for `SelectizeOption`.
 * @class
 * @property {SelectizeOption[]} options - Dropdown options.
 * @property {SelectizeOption} defaultOption - default option
 */
class SelectizeOptions {
  /**
   * Collection wrapper for `SelectizeOption`.
   * @constructor
   * @param {SelectizeOption[]} options - Dropdown options.
   * @param {SelectizeOption} defaultOption - default option
   */
  constructor(options, defaultOption) {
    this.options = options;
    this.defaultOption = defaultOption;
  }

  /**
   * Creates an instance from JSON object.
   * @static
   * @param {Object} json - JSON object.
   * @returns {SelectizeOptions} New instances.
   */
  static fromJSON(json) {
    const options = json.options.map((name) => new SelectizeOption(name, name));
    const defaultOption = json.default ? new SelectizeOption(json.default, json.default) : null;
    return new SelectizeOptions(options, defaultOption);
  }
}

/**
 * Filename to type converter.
 * Identification is based on file extension.
 * @class
 * @property {Object} - fileExtensionToType - Mapping from file extension to type.
 */
class FilenameToType {
  /**
   * Filename to type converter.
   * Identification is based on file extension.
   * @constructor
   * @param {Object} - fileExtensionToType - Mapping from file extension to type.
   */
  constructor(fileExtensionToType) {
    this.fileExtensionToType = fileExtensionToType;
  }

  /**
   * Detects a source type by the file extension.
   * @param {string} filename - Name of the file.
   * @returns {SelectizeOption|null} - Dropdown option if the extension is supported.
   */
  get(filename) {
    const byDots = filename.split(".");
    const fileExtension = byDots.length > 1 ? byDots.pop() : "";
    const types = this.fileExtensionToType[fileExtension];
    if (types === undefined || types.length === 0)
      return null;
    return new SelectizeOption(types[0], types[0]);
  }
}

/**
 * Wrapper for `SelectizeOptions` caching and storing document
 * type autodetection object.
 * @class
 * @property {SelectizeOptions} selectizeOptions - Dropdown options.
 * @property {FilenameToType} filenameToType - Document type autodetection object.
 */
class TypeOptions {
  static _instance = undefined;
  static autodetectSignature = "auto";

  /**
   * Wrapper for `SelectizeOptions` caching and storing document
   * type autodetection object.
   * @constructor
   * @param {SelectizeOptions} selectizeOptions - Dropdown options.
   * @param {FilenameToType} filenameToType - Document type autodetection object.
   */
  constructor(selectizeOptions, filenameToType) {
    this.selectizeOptions = selectizeOptions;
    this.filenameToType = filenameToType;
  }

  /**
   * Identifies and returns document type if the default option holds autodetection signature.
   * Otherwise, returns unchanged default option.
   * @param {string} filename = Name of the file.
   */
  resolveType(filename) {
    if (this.selectizeOptions.defaultOption.value === TypeOptions.autodetectSignature) {
      const option = this.filenameToType.get(filename);
      if (option !== null) {
        return option;
      }
    }
    return this.selectizeOptions.defaultOption;
  }

  /**
   * Creates and saves an instance from JSON object.
   * @static
   * @param {Object} json - JSON object.
   * @returns {TypeOptions} New instances.
   */
  static fromJSON(json) {
    TypeOptions._instance = new TypeOptions(
      SelectizeOptions.fromJSON(json),
      new FilenameToType(json.file_extension_mapping),
    );
    return TypeOptions._instance;
  }

  /**
   * Returns saved instance if it was saved before.
   * @static
   * @returns {TypeOptions} New instances.
   */
  static getInstance() {
    return TypeOptions._instance;
  }
}

/**
 * Wrapper for uploaded file with its information.
 * @class
 * @property {File} file - uploaded file.
 * @property {string} tag - Tag/document of the file.
 * @property {string} type - Type of the file.
 */
class FileItem {
  /**
   * Wrapper for uploaded file with its information.
   * @constructor
   * @param {File} file - uploaded file.
   * @param {string} tag - Tag/document of the file.
   * @param {string} type - Type of the file.
   */
  constructor(file, tag, type) {
    this.file = file;
    this.tag = tag;
    this.type = type;
  }
}


/**
 * Description of a file.
 * @class
 * @property {string} filename - Name of the file.
 * @property {string} tag - Tag/document of the file.
 */
class FileDescription {
  /**
   * Description of a file for sending to server.
   * @constructor
   * @param {string} filename - Name of the file.
   * @param {string} tag - Tag/document of the file.
   */
  constructor(filename, tag) {
    this.filename = filename;
    this.tag = tag;
  }

  /**
   * Creates instance from JSON object.
   * @static
   * @param {Object} json - JSON object.
   * @returns {FileDescription} New instance.
   */
  static fromJSON(json) {
    return new FileDescription(json.filename, json.tag);
  }

  /**
   * Converts the instance of the class to a string.
   * @returns {string} Created string.
   */
  toString() {
    return `${this.tag}/${this.filename}`;
  }
}


/**
 * Represents a response from server after processing a file.
 * @class
 * @property {string} filename - Name of the file.
 * @property {string} tag - Tag/document of the file.
 * @property {number} code - Response code.
 */
class FileActionResponse extends FileDescription {
  /**
   * Represents a response from server after processing a file.
   * @constructor
   * @param {string} filename - Name of the file.
   * @param {string} tag - Tag/document of the file.
   * @param {number} code - Response code.
   */
  constructor(filename, tag, code) {
    super(filename, tag);
    this.code = code;
  }

  /**
   * Creates instance from JSON object.
   * @static
   * @param {Object} json - JSON object.
   * @returns {FileActionResponse} New instance.
   */
  static fromJSON(json) {
    return new FileActionResponse(json.name, json.tag, json.code);
  }

  /**
   * Returns a message from the response code.
   * @static
   * @param {number} code - Response code.
   * @param {boolean} long - Whether message should be long.
   * @returns {string} Message.
   */
  static getMessage(code, long = true) {
    switch (code) {
      case 1000:
        return "Uploaded";
      case 1001:
        return "Overwritten";
      case 1002:
        return "Loaded";
      case 1003:
        return "Unloaded";
      case 1004:
        return "Refreshed";
      case 1005:
        return "Removed";
      case 2000:
        return long ? "Already in context" : "Was loaded";
      case 2001:
        return long ? "Already not in context" : "Was unloaded";
      case 2002:
        return long ? "No such document" : "Not found";
      case 3000:
        return "Bad type";
      case 3001:
        return long ? "Failed to add to context" : "Failed context";
      case 3002:
        return long ? "Failed to add to database" : "Failed database";
      case 3003:
        return "Failed to parse"
    }
    return "Other";
  }

  /**
   * Returns a style from a response code.
   * @static
   * @param {number} code - Response code.
   * @returns {string} Style.
   */
  static getStyle(code) {
    if (code >= 1000 && code < 2000)
      return "done"
    else if (code >= 2000 && code < 3000)
      return "warning"
    else if (code >= 3000 && code < 4000)
      return "error"
    else
      return ""
  }
}

/**
 * File description with a status.
 * @class
 * @property {string} type - CSS style.
 * @property {string} label - Status label.
 */
class FileDescriptionAnnotated extends FileDescription {
  /**
   * File description with a status.
   * @constructor
   * @param {FileDescription} fileDescription - File description to annotate.
   * @param {string} type - CSS style.
   * @param {string} label - Status label.
   */
  constructor(fileDescription, type, label) {
    super(fileDescription.filename, fileDescription.tag);
    this.type = type;
    this.label = label;
  }
}

/**
 * Represents file information fetched from server.
 * @class
 * @property {boolean} context - Flag that represents whether the file is in context.
 */
class FileServerInfo extends FileDescription {
  /**
   * Represents file information fetched from server.
   * @constructor
   * @param {string} filename - Name of the file.
   * @param {string} tag - Tag/document of the file.
   * @param {boolean} context - Flag that represents whether the file is in context.
   */
  constructor(id, filename, tag, context) {
    super(filename, tag);
    this.id = id;
    this.context = context;
  }

  /**
   * Converts the instance of the class to FileDescription.
   * @returns {FileDescription} Description of the file.
   */
  toFileDescription() {
    return new FileDescription(this.filename, this.tag);
  }

  /**
   * Creates instance from JSON object.
   * @static
   * @param {Object} json - JSON object.
   * @returns {FileServerInfo} New instance.
   */
  static fromJSON(json) {
    return new FileServerInfo(json.doc_id, json.name, json.tag, json.context);
  }

  /**
   * Creates an array of instances from JSON object.
   * @static
   * @param {Object} json - JSON oobject.
   * @returns {FileServerInfo[]} New instances.
   */
  static arrayFromJSON(json) {
    return Array.from(json.map((info) => FileServerInfo.fromJSON(info)));
  }
}

/**
 * Represents document paragraph.
 * @class
 * @property {string} source - path to the document.
 * @property {string} filename - name of the document.
 * @property {string[]} headings - headings of the paragraph.
 * @property {string[]} sentences - sentences of the paragraph.
 * @property {number|null} queryScore - normalized score of relevance of the query to paragraph.
 * @property {number|null} responseScore - normalized score of relevance of the response to paragraph.
 */
class Paragraph {
  /**
   * Represents document paragraph.
   * @constructor
   * @param {string} source - path to the document.
   * @param {string} filename - name of the document.
   * @param {string[]} headings - headings of the paragraph.
   * @param {string[]} sentences - sentences of the paragraph.
   * @param {number|null} queryScore - normalized score of relevance of the query to paragraph.
   * @param {number|null} responseScore - normalized score of relevance of the response to paragraph.
   */
  constructor(source, filename, headings, sentences, queryScore, responseScore) {
    this.source = source;
    this.filename = filename;
    this.headings = headings;
    this.sentences = sentences;
    this.queryScore = queryScore;
    this.responseScore = responseScore;
  }

  /**
   * Creates instance from JSON object.
   * @static
   * @param {Object} json - JSON object.
   * @returns {Paragraph} New instance.
   */
  static fromJSON(json) {
    return new Paragraph(
      json.source,
      json.filename,
      json.headings,
      json.sentences,
      json.query_score ? json.query_score : null,
      json.response_score ? json.response_score : null,
    )
  }
}


/*
 * Represents history entry.
 * @abstract
 */
class HistoryEntry {
  /**
   * Format history entry for output.
   * @abstract
   * @throws {Error} Raised when not implemented by a subclass.
   */
  message() {
    throw new Error("Method 'message' is not implemented");
  }

  /**
   * Verifies whether the history entry is empty.
   * @abstract
   * @throws {Error} Raised when not implemented by a subclass.
   */
  isEmpty() {
    throw new Error("Method 'isEmpty' is not implemented");
  }
}

/**
 * Represents answer of the bot.
 * @class
 * @property {string} msg - TODO: Legacy message
 * @property {string} response - Response of the model.
 * @property {string} prompt - Prompt of the client.
 * @property {string[]} context - Formatted context for the model.
 * @property {Paragraph[]} paragraphs - Constructed paragraphs.
 */
class HistoryEntryBot extends HistoryEntry {
  /**
   * Represents history entry
   * @constructor
   * @param {string} message - TODO: Legacy message
   * @param {string} response - Response of the model.
   * @param {string|null} prompt - Prompt of the client.
   * @param {string[]|null} context - Formatted context for the model.
   * @param {Paragraph[]|null} paragraphs - Constructed paragraphs.
   */
  constructor(message, response, prompt, context, paragraphs) {
    super();
    this.msg = message;
    this.response = response;
    this.prompt =  prompt;
    this.context = context;
    this.paragraphs = paragraphs;
  }

  /**
   * Creates instance from JSON object.
   * @static
   * @param {Object} json - JSON object.
   * @returns {HistoryEntryBot} New instance.
   */
  static fromJSON(json) {
    let newParagraphs = null;
    if (json.paragraphs) {
      newParagraphs = Array.from(json
        .paragraphs
        .map((p) => Paragraph.fromJSON(p)));
    }
    return new HistoryEntryBot(
      json.message,
      json.response,
      json.prompt,
      json.context,
      newParagraphs,
    );
  }

  /**
   * Formats the answer of the model.
   * @override
   * @returns {HTMLParagraphElement} Paragraph with answer.
   */
  message() {
    const entry = document.createElement("p");
    entry.textContent = this.msg;
    entry.classList.add("history-bot")
    return entry;
  }

  /**
   * Verifies whether the history entry is empty.
   * @override
   * @returns {boolean} True when not empty. Otherwise, false.
   */
  isEmpty() {
    return this.message == "" && this.response == "";
  }
}

/**
 * Represents message of the user.
 * @class
 * @property {string} text - Text of the user.
 */
class HistoryEntryUser extends HistoryEntry {
  /**
   * Represents message of the user.
   * @constructor
   * @param {string} text - Text of the user.
   */
  constructor(text) {
    super();
    this.text = text;
  }

  /**
   * Returns text of the user.
   * @override
   * @returns {HTMLParagraphElement} Paragraph with input.
   */
  message() {
    const entry = document.createElement("p");
    entry.textContent = this.text;
    entry.classList.add("history-user")
    return entry;
  }

  /**
   * Verifies whether the history entry is empty.
   * @override
   * @returns {boolean} True when not empty. Otherwise, false.
   */
  isEmpty() {
    return this.text == "";
  }
}

/**
 * Represents message from the server.
 * @class
 * @property {string} type - Type of the message.
 * @property {string} message
 */
class HistoryEntryMessage extends HistoryEntry {
  /**
   * Represents message from the server.
   * @constructor
   * @param {string} type - Type of the message.
   * @param {string} message - Content of the message.age
   */
  constructor(type, text) {
    super();
    this.type = type;
    this.text = text;
  }

  /**
   * Returns contents of the message.
   * @override
   * @returns {HTMLParagraphElement|HTMLDivElement} Paragraph with message.
   */
  message() {
    let entry;
    if (this.type === "command") {
      entry = document.createElement("div");
      const pre = document.createElement("pre");
      pre.textContent = this.text;
      entry.appendChild(pre);
    } else {
      entry = document.createElement("p")
      entry.textContent = this.text;
      entry.classList.add(this.type);
    }

    entry.classList.add("history-bot");
    return entry;
  }

  /**
   * Verifies whether the history entry is empty.
   * @override
   * @returns {boolean} True when not empty. Otherwise, false.
   */
  isEmpty() {
    return this.text == "";
  }

  /**
   * Creates instance from JSON object.
   * @static
   * @param {Object} json - JSON object.
   * @returns {HistoryEntryMessage} New instance.
   */
  static fromJSON(json) {
    return new HistoryEntryMessage(json.type, json.message);
  }
}

/**
 * Represents information about processed files by a server.
 * @class
 * @property {FileActionResponse[]} fileActionResponses - Information from server.
 * @property {string} text - Additional message sent along with action codes.
 */
class HistoryEntryFileAction extends HistoryEntry {
  /**
   * Represents information about processed files by a server.
   * @constructor
   * @param {FileActionResponse[]} fileActionResponses - Information from server.
   * @param {string} text - Additional message sent along with action codes.
   */
  constructor(fileActionResponses, text) {
    super();
    this.fileActionResponses = fileActionResponses;
    this.text = text;
  }

  /**
   * Returns Div element with a paragrap for each received response code.
   * @override
   * @returns {HTMLDivElement} - Div with paragraphs.
   */
  message() {
    const codes = [
      ...new Set(this.fileActionResponses.map((response) => response.code))
    ].sort((a, b) => a - b);

    const entry = document.createElement("div");
    const msgs = [];
    codes.forEach((code) => {
      const title = FileActionResponse.getMessage(code);
      msgs.push(`### ${title}\n` + this.fileActionResponses
        .filter((response) => response.code == code)
        .map((item) => String(item))
        .join(", "));
    });
    entry.textContent = msgs.join("\n\n");

    if(this.text !== "") {
      entry.textContent += "\n\n";
      entry.textContent += this.text;
    }

    entry.classList.add("history-bot");
    return entry;
  }

  /**
   * Verifies whether the history entry is empty.
   * @override
   * @returns {boolean} True when not empty. Otherwise, false.
   */
  isEmpty() {
    return this.fileActionResponses.length === 0 && this.text === "";
  }

  /**
   * Creates file descriptions with annotations.
   * @returns {FileDescriptionAnnotated[]} Annotated descriptions.
   */
  getAnnotated() {
    return this.fileActionResponses
      .map((response) => [new FileDescription(response.filename, response.tag), response.code])
      .map(([fileDescription, code]) => new FileDescriptionAnnotated(
          fileDescription, FileActionResponse.getStyle(code), FileActionResponse.getMessage(code, false)
      ));
  }

  /**
   * Creates instance from JSON object.
   * @static
   * @param {Object} json - JSON object.
   * @returns {HistoryEntryFileAction} New instance.
   */
  static fromJSON(json) {
    return new HistoryEntryFileAction(
      json.file_actions.map((json) => new FileActionResponse(json.name, json.tag, json.code)), json.message
    );
  }
}
