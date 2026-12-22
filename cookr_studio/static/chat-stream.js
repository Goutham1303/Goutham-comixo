async function readChatStream(response, onProgress, makeError) {
  if (!response.body) throw Error("The chat connection closed. Please retry.");
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  let pending = "";
  try {
    while (true) {
      const {done, value} = await reader.read();
      if (done) throw Error("The chat connection closed. Please retry.");
      const lines = (pending + value).split("\n");
      pending = lines.pop();
      for (const line of lines) {
        if (!line) continue;
        const event = JSON.parse(line);
        if (event.type === "progress") onProgress(event.message);
        if (event.type === "answer") return event.data;
        if (event.type === "error") throw makeError(event.data, event.status);
      }
    }
  } finally {
    await reader.cancel().catch(() => {});
    reader.releaseLock();
  }
}
