const el = (id) => document.getElementById(id);
const base = location.port === "3000" ? "http://127.0.0.1:8000" : "";
const isUpdate = document.body.dataset.eventType === "UPDATED";
const receiveButtons = [el("receive"), el("retained")].filter(Boolean);
let article;

async function post(path, body) {
  const response = await fetch(base + path, {
    method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body),
  });
  const data = await response.json();
  if (!response.ok) throw new Error(data.error);
  return data;
}

async function receive(retained) {
  receiveButtons.forEach((button) => { button.disabled = true; });
  el("article").hidden = el("ask").hidden = el("result").hidden = true;
  el("status").textContent = retained ? "Đang đọc bài Wikipedia đã có trong Kafka và ghi vào Milvus…" : "Đang chờ bài mới trực tiếp và ghi vào Milvus…";
  if (isUpdate) el("status").textContent = "Đang chờ một bản cập nhật mới từ Kafka…";
  try {
    const data = await post("/new/receive", {retained, event_type: isUpdate ? "UPDATED" : "NEW"});
    if (data.waiting) {
      el("status").textContent = `Chưa gặp bài phù hợp trong 90 giây. Đã bỏ qua ${data.skipped} sự kiện. ` +
        (isUpdate ? "Bấm chờ để thử lại." : "Bạn có thể chờ tiếp hoặc lấy bài đã có trong Kafka.");
      return;
    }
    article = data;
    el("title").textContent = article.title;
    el("metadata").textContent = `Bài ${article.article_id} · Phiên bản ${article.revision_id} · ${new Date(article.event_time).toLocaleString("vi-VN")}`;
    el("content").textContent = article.raw_wikitext;
    el("status").textContent = `Đã ghi ${article.chunks} chunk vào Milvus. Bỏ qua ${article.skipped} sự kiện.`;
    el("question").value = "";
    el("article").hidden = el("ask").hidden = false;
  } catch (error) {
    el("status").textContent = error.message;
  } finally {
    receiveButtons.forEach((button) => { button.disabled = false; });
  }
}
el("receive").onclick = () => receive(false);
if (el("retained")) el("retained").onclick = () => receive(true);

el("ask").onsubmit = async (event) => {
  event.preventDefault();
  const submit = el("ask").querySelector("button");
  submit.disabled = true;
  receiveButtons.forEach((button) => { button.disabled = true; });
  el("result").hidden = true;
  el("status").textContent = "Đang tìm chunk trong bài vừa nhận…";
  try {
    const data = await post("/new/ask", {question: el("question").value,
      article_id: article.article_id, revision_id: article.revision_id});
    el("answer").textContent = data.answer;
    el("sources").replaceChildren(...data.sources.map((source) => {
      const quote = document.createElement("blockquote");
      quote.textContent = `${source.chunk_id}\n${source.content}`;
      return quote;
    }));
    el("result").hidden = false;
    el("status").textContent = `Đã truy xuất ${data.sources.length} chunk từ Milvus.`;
  } catch (error) {
    el("status").textContent = error.message;
  } finally {
    submit.disabled = false;
    receiveButtons.forEach((button) => { button.disabled = false; });
  }
};
