const form = document.getElementById("chatForm");
const messageEl = document.getElementById("message");
const chatEl = document.getElementById("chat");
const showReasoningEl = document.getElementById("showReasoning");

/** @type {{ role: string, content: string }[]} */
const conversationHistory = [];

function addMessage(role, text, summary) {
  const wrapper = document.createElement("div");
  wrapper.className = `msg ${role}`;
  wrapper.textContent = text;

  if (summary) {
    const summaryEl = document.createElement("pre");
    summaryEl.className = "summary";
    summaryEl.textContent = JSON.stringify(summary, null, 2);
    wrapper.appendChild(summaryEl);
  }

  chatEl.appendChild(wrapper);
  chatEl.scrollTop = chatEl.scrollHeight;
  return wrapper;
}

messageEl.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    form.requestSubmit();
  }
});

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const message = messageEl.value.trim();
  if (!message) return;

  addMessage("user", message);
  messageEl.value = "";
  const pending = addMessage(
    "assistant",
    "Thinking… 0:00 — strict loops may take several minutes on first request"
  );
  const started = Date.now();
  const ticker = setInterval(() => {
    const secs = Math.floor((Date.now() - started) / 1000);
    const mins = Math.floor(secs / 60);
    const rem = String(secs % 60).padStart(2, "0");
    pending.textContent = `Thinking… ${mins}:${rem} — still working (Ollama + verify loops)`;
  }, 10000);

  try {
    const response = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        message,
        history: conversationHistory,
        show_reasoning_summary: showReasoningEl.checked,
      }),
    });

    let data;
    try {
      data = await response.json();
    } catch {
      throw new Error(`Server error (${response.status})`);
    }
    chatEl.removeChild(pending);
    clearInterval(ticker);
    if (!response.ok) {
      const detail = typeof data.detail === "string" ? data.detail : JSON.stringify(data.detail);
      throw new Error(detail || "Request failed");
    }

    addMessage("assistant", data.answer, data.reasoning_summary || null);
    conversationHistory.push({ role: "user", content: message });
    conversationHistory.push({ role: "assistant", content: data.answer });
    while (conversationHistory.length > 24) {
      conversationHistory.shift();
    }
  } catch (error) {
    if (pending.parentNode) chatEl.removeChild(pending);
    clearInterval(ticker);
    addMessage("assistant", `Error: ${error.message}`);
  }
});
