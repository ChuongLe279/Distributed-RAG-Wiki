const form = document.querySelector("#search");
const question = document.querySelector("#question");
const button = form.querySelector("button");
const statusLine = document.querySelector("#status");
const result = document.querySelector("#result");
const askUrl = ["http://localhost:3000", "http://127.0.0.1:3000"].includes(location.origin)
  ? "http://127.0.0.1:8000/ask"
  : "/ask";

question.addEventListener("keydown", (event) => {
  if (event.ctrlKey && event.key === "Enter" && !event.isComposing && !button.disabled) {
    event.preventDefault();
    form.requestSubmit();
  }
});

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (button.disabled) return;
  const text = question.value.trim();
  if (!text) {
    statusLine.textContent = "Vui lòng nhập câu hỏi.";
    question.focus();
    return;
  }
  button.disabled = true;
  question.readOnly = true;
  result.hidden = true;
  statusLine.textContent = "Đang tra cứu và soạn câu trả lời…";
  try {
    const response = await fetch(askUrl, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question: text }),
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error);
    document.querySelector("#answer").textContent = data.answer;
    result.hidden = false;
    statusLine.textContent = "Đã có câu trả lời.";
  } catch (error) {
    statusLine.textContent = error instanceof TypeError ? "Không kết nối được với máy chủ." : error.message;
  } finally {
    question.readOnly = false;
    button.disabled = false;
  }
});
