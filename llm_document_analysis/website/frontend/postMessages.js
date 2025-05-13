/**
 * Determine whether a message should be handled or immediately rejected.
 * @param {string} origin - The URL from which the message originated.
 * @param {boolean} allowAll - Indicates whether all origins are allowed or only whitelisted ones.
 * @returns {boolean} A decision on whether the message should be handled.
 */
function is_message_allowed(origin, allow_all = false) {
  if (allow_all) {
    return true;
  }

  const allowed_origins = [
    "http://localhost",
    "https://localhost",
  ];
  return allowed_origins.includes(origin);
}

window.addEventListener("message", async (event) => {
  if (!is_message_allowed(event.origin)) {
    console.log(
      `A POST message from an untrusted source (${event.origin}) was rejected.`
    );
    return;
  }

  let messageData;
  try {
    messageData = JSON.parse(event.data);
  } catch (error) {
    console.error("Failed to parse message data:", error);
    return;
  }

  if (!messageData.content) {
    console.error("`content` is required in any preamble.");
    return;
  }

  const session = await Session.instance();
  const response = await session.fetch("/session/preamble", {
    method: "post",
    headers: {
      "Content-Type": "application/json",
    },
    body: JSON.stringify({ content: messageData.content, tag: messageData.tag }),
  });

  if (!response) {
    console.error("Response:", response);
    return;
  }
});
