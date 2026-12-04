async function loadCounts() {
  const status = document.querySelector("#status");
  const preview = ["http://localhost:3000", "http://127.0.0.1:3000"].includes(location.origin);
  try {
    const response = await fetch(preview ? "http://127.0.0.1:8000/stats" : "/stats", {cache: "no-store"});
    const counts = await response.json();
    if (!response.ok) throw new Error(counts.error);
    const format = new Intl.NumberFormat("vi-VN");
    for (const name of ["articles", "chunks"]) {
      document.getElementById(name).textContent = format.format(counts[name]);
    }
    status.textContent = "";
  } catch (error) {
    status.textContent = error instanceof TypeError ? "Không kết nối được với máy chủ." : error.message;
  }
}

loadCounts();
