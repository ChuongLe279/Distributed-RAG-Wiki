const form = document.querySelector("#search");
const question = document.querySelector("#question");
const button = form.querySelector("button");
const statusLine = document.querySelector("#status");
const result = document.querySelector("#result");
const askUrl = ["http://localhost:3000", "http://127.0.0.1:3000"].includes(location.origin)
  ? "http://127.0.0.1:8000/ask"
  : "/ask";

function renderList(id, countId, entries, buildItem, emptyMessage) {
  document.querySelector(countId).textContent = entries.length;
  const list = document.querySelector(id);
  list.replaceChildren(...entries.map(buildItem));
  if (!entries.length) {
    const item = document.createElement("li");
    item.textContent = emptyMessage;
    list.append(item);
  }
}

function chunkItem(chunk, selected = false) {
  const item = document.createElement("li");
  const details = document.createElement("details");
  const summary = document.createElement("summary");
  summary.textContent = `Bài ${chunk.article_id} · Chunk ${chunk.chunk_index}`;
  const origin = document.createElement("span");
  origin.className = "chunk-meta";
  origin.textContent = chunk.methods.join(" / ");
  summary.append(origin);
  details.append(summary);
  if (selected) {
    const date = chunk.created_at
      ? new Date(chunk.created_at).toLocaleDateString("vi-VN", {timeZone: "UTC"})
      : "Chưa có trong Delta";
    const creation = document.createElement("p");
    creation.className = "chunk-meta";
    creation.textContent = `Ngày tạo: ${date}`;
    details.append(creation);
  }
  const revision = document.createElement("p");
  revision.className = "chunk-meta";
  revision.textContent = `Phiên bản ${chunk.revision_id}`;
  details.append(revision);
  const excerpt = document.createElement("blockquote");
  excerpt.textContent = chunk.excerpt;
  details.append(excerpt);
  if (chunk.first_revision_id) {
    const link = document.createElement("a");
    link.href = `https://en.wikipedia.org/w/index.php?oldid=${chunk.first_revision_id}`;
    link.textContent = "Xem bản sửa đổi đầu tiên";
    details.append(link);
  }
  item.append(details);
  return item;
}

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
    renderList("#expanded-queries", "#query-count", data.expanded_queries ?? [], (query) => {
      const item = document.createElement("li");
      item.textContent = query;
      return item;
    }, "Không có câu hỏi mở rộng.");
    renderList("#candidates", "#candidate-count", data.candidates ?? [],
      (chunk) => chunkItem(chunk), "Không tìm được chunk phù hợp.");
    renderList("#sources", "#source-count", data.sources,
      (chunk) => chunkItem(chunk, true), "Không có chunk được chọn.");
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
