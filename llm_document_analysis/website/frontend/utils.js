/*
 * Copyright (c) 2026 Antmicro <www.antmicro.com>
 *
 * SPDX-License-Identifier: Apache-2.0
 */


/**
 * Creates paragraph for the array of file action responses.
 * @param {FileActionResponse[]} fileDescriptions - An array of file descriptions.
 * @param {string} prefix - Prefix for the message.
 * @param {string} type - Type of the message.
 * @returns {HTMLParagraphElement} True when not empty. Otherwise, false.
 */
function createParagraph(fileActionResponses, prefix, type) {
  const paragraph = document.createElement("p");
  const msg = fileActionResponses.map((item) => String(item)).join(", ");
  paragraph.textContent = `### ${prefix}\n${msg}`;
  paragraph.classList.add(type);
  return paragraph;
}

/**
 * Annotates the jQuery table entries and updates status column.
 * @static
 * @param {FileDescriptionAnnotated[]} fileDescriptions - Files to update.
 * @param {jQuery} table - Managing table.
 */
function annotateTable(fileDescriptions, table) {
  table.rows().every(function(i) {
    const filename = table.cell(i, 3).node().innerText;
    const rawTag = table.cell(i, 2).node().innerText;
    const tag = rawTag == "—" ? "" : rawTag;
    const statusNode = table.cell(i, 1).node();

    let wasAnnotated = false;
    fileDescriptions.forEach((file) => {
      console.log(file)
      if (file.filename == filename && file.tag == tag) {
        statusNode.innerHTML = `<span class="${file.type}">${file.label}</span>`;
        wasAnnotated = true;
      }
    });
    if (!wasAnnotated) {
        statusNode.innerHTML = "<span class='empty'>&mdash;</span>";
    }
    table.cell(i, 1).draw();
  });
}
