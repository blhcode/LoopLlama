const form = document.getElementById("chatForm");
const messageEl = document.getElementById("message");
const chatEl = document.getElementById("chat");
const showReasoningEl = document.getElementById("showReasoning");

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

  try {
    const response = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        message,
        show_reasoning_summary: showReasoningEl.checked,
      }),
    });

    const data = await response.json();
    if (!response.ok) {
      throw new Error(data.detail || "Request failed");
    }

    addMessage("assistant", data.answer, data.reasoning_summary || null);
  } catch (error) {
    addMessage("assistant", `Error: ${error.message}`);
  }
});
