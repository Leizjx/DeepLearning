"use strict";
const $ = (id) => document.getElementById(id);
const classes = [
  {code: "D00", name: "Nứt dọc", color: "#38bdf8"},
  {code: "D10", name: "Nứt ngang", color: "#a78bfa"},
  {code: "D20", name: "Nứt mạng lưới", color: "#fbbf24"},
  {code: "D40", name: "Ổ gà", color: "#fb7185"},
];
const imageExtensions = new Set(["jpg", "jpeg", "png", "webp"]);
const videoExtensions = new Set(["mp4", "mov", "avi", "mkv", "webm"]);
let selectedFile = null, objectUrl = null, modelReady = false, busy = false, currentJob = null, currentResult = null;

function notice(message, error = false) {
  $("notice").hidden = !message;
  $("notice").classList.toggle("error", error);
  $("notice").textContent = message || "";
}
function updateButton() { $("analyze").disabled = !selectedFile || !modelReady || busy; }
function setBusy(value) {
  busy = value;
  for (const id of ["choose-file", "change-file", "file-input", "confidence", "iou", "delete-result"]) $(id).disabled = value;
  $("analyze").textContent = value ? "Đang phân tích…" : "Phân tích mặt đường";
  updateButton();
}
async function api(url, options) {
  const response = await fetch(url, options);
  if (!response.ok) {
    let message = `Lỗi máy chủ (${response.status}).`;
    try { const body = await response.json(); if (typeof body.detail === "string") message = body.detail; } catch {}
    throw new Error(message);
  }
  return response.status === 204 ? null : response.json();
}
async function checkModel() {
  $("refresh-model").disabled = true;
  try {
    const health = await api("/api/health");
    modelReady = health.model_ready;
    $("model-status").textContent = modelReady ? "Mô hình đã sẵn sàng" : "Chờ mô hình đã huấn luyện";
    $("model-status").classList.toggle("ready", modelReady);
    $("model-message").textContent = modelReady ? `${health.model} · ${health.device.toUpperCase()} · 4 lớp hư hỏng` : health.message;
  } catch {
    modelReady = false;
    $("model-status").textContent = "Chưa kết nối được máy chủ";
    $("model-status").classList.remove("ready");
    $("model-message").textContent = "Hãy kiểm tra máy chủ Python đang chạy rồi chọn Kiểm tra lại.";
  } finally { $("refresh-model").disabled = false; updateButton(); }
}
function mediaElement(url, kind, poster) {
  const element = document.createElement(kind === "video" ? "video" : "img");
  element.src = url;
  if (kind === "video") { element.controls = true; element.preload = "metadata"; element.playsInline = true; if (poster) element.poster = poster; }
  else element.alt = "Ảnh mặt đường";
  return element;
}
function resetResults() {
  currentResult = null; currentJob = null;
  $("result-content").hidden = true; $("empty-result").hidden = false;
  $("result-badge").textContent = "Chưa có kết quả";
  $("result-media").replaceChildren();
}
function selectFile(file) {
  if (!file || busy) return;
  const extension = file.name.split(".").pop().toLowerCase();
  const isImage = imageExtensions.has(extension);
  if (!isImage && !videoExtensions.has(extension)) return notice("Định dạng không hỗ trợ. Hãy chọn ảnh JPG, PNG, WebP hoặc video MP4, MOV, AVI, MKV, WebM.", true);
  const limit = (isImage ? 20 : 100) * 1024 * 1024;
  if (!file.size || file.size > limit) return notice(`Tệp rỗng hoặc vượt giới hạn ${isImage ? 20 : 100} MB.`, true);
  if (objectUrl) URL.revokeObjectURL(objectUrl);
  selectedFile = file; objectUrl = URL.createObjectURL(file);
  resetResults(); notice("");
  $("file-name").textContent = file.name;
  $("file-size").textContent = `${(file.size / 1024 / 1024).toFixed(2)} MB · ${isImage ? "Hình ảnh" : "Video"}`;
  $("dropzone").hidden = true; $("selected-file").hidden = false; $("input-preview").hidden = false;
  $("input-preview").replaceChildren(mediaElement(objectUrl, isImage ? "image" : "video"));
  updateButton();
}
function showMedia(original = false) {
  if (!currentResult) return;
  const result = currentResult;
  $("view-result").classList.toggle("active", !original);
  $("view-original").classList.toggle("active", original);
  $("view-result").setAttribute("aria-pressed", String(!original));
  $("view-original").setAttribute("aria-pressed", String(original));
  if (original) $("result-media").replaceChildren(mediaElement(result.original_url || objectUrl, result.kind));
  else if (result.kind === "video" && !result.preview_playable) $("result-media").replaceChildren(mediaElement(result.poster_url, "image"));
  else $("result-media").replaceChildren(mediaElement(result.result_url, result.kind, result.poster_url));
}
function renderResult(job) {
  const result = job.result; currentJob = job.id; currentResult = result;
  $("empty-result").hidden = true; $("result-content").hidden = false;
  $("result-badge").textContent = "Đã hoàn tất";
  $("result-counts").replaceChildren(...classes.map((item) => {
    const card = document.createElement("div"); card.className = "count-item";
    const name = document.createElement("span"), dot = document.createElement("i"), number = document.createElement("strong"), code = document.createElement("span");
    dot.style.background = item.color; name.append(dot, item.name);
    number.textContent = (result.counts[item.code] || 0).toLocaleString("vi-VN"); code.textContent = item.code;
    card.append(name, number, code); return card;
  }));
  $("result-timing").textContent = `${result.width} × ${result.height} · ${result.elapsed_seconds.toFixed(2)} s`;
  $("counting-note").textContent = result.counting_note + (result.warning ? ` ${result.warning}` : "");
  $("downloads").replaceChildren(...[
    [result.result_url, result.kind === "image" ? "Tải ảnh kết quả" : "Tải video kết quả"],
    [result.csv_url, "Tải CSV"], [result.json_url, "Tải JSON"],
  ].map(([url, label]) => { const a = document.createElement("a"); a.href = url; a.download = ""; a.textContent = label; return a; }));
  $("detection-rows").replaceChildren(...result.detections.map((item) => {
    const row = document.createElement("tr");
    for (const text of [`${item.code} · ${item.name}`, `${(item.confidence * 100).toFixed(1)}%`, item.bbox_xyxy.map(Math.round).join(", "), result.kind === "image" ? "—" : `${item.timestamp_seconds.toFixed(2)} s`]) {
      const cell = document.createElement("td"); cell.textContent = text; row.append(cell);
    }
    return row;
  }));
  $("detail-count").textContent = `(${result.total_detections.toLocaleString("vi-VN")})`;
  $("table-note").textContent = result.total_detections > 200 ? "Hiển thị 200 lượt đầu tiên. Tải CSV/JSON để xem toàn bộ." : result.total_detections === 0 ? "Không có phát hiện vượt ngưỡng đã chọn. Điều này không xác nhận mặt đường không có hư hỏng." : "Tọa độ tính theo pixel trên ảnh/video đầu ra; chỉ số khung hình trong CSV bắt đầu từ 0.";
  showMedia();
}
const delay = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
async function runAnalysis() {
  if (!selectedFile || !modelReady || busy) return;
  resetResults(); setBusy(true); notice("");
  $("progress-area").hidden = false; $("progress").removeAttribute("value");
  $("progress-label").textContent = "Đang tải tệp lên…"; $("progress-text").textContent = "";
  try {
    const form = new FormData(); form.append("file", selectedFile);
    form.append("confidence", Number($("confidence").value) / 100); form.append("iou", Number($("iou").value) / 100);
    const task = await api("/api/jobs", {method: "POST", body: form});
    currentJob = task.id;
    let failures = 0;
    for (;;) {
      let job;
      try { job = await api(task.status_url); failures = 0; }
      catch (error) { if (++failures >= 4) throw new Error(`Mất kết nối khi chờ kết quả. Mã tác vụ: ${task.id}. Máy chủ có thể vẫn đang xử lý.`); await delay(1500); continue; }
      if (job.status === "failed") throw new Error(job.error);
      if (job.status === "completed") { renderResult(job); break; }
      $("progress-label").textContent = job.status === "queued" ? "Đang chờ đến lượt…" : "Đang phát hiện hư hỏng…";
      if (job.total_frames > 0) {
        $("progress").value = Math.min(99, job.frames_processed / job.total_frames * 100);
        $("progress-text").textContent = `${job.frames_processed} / ${job.total_frames} khung hình`;
        if (job.frames_processed === job.total_frames && job.kind === "video") $("progress-label").textContent = "Đang xuất video và báo cáo…";
      }
      await delay(800);
    }
  } catch (error) { notice(error.message || "Chưa kết nối được máy chủ.", true); }
  finally { setBusy(false); $("progress-area").hidden = true; }
}
$("choose-file").addEventListener("click", () => $("file-input").click());
$("change-file").addEventListener("click", () => $("file-input").click());
$("file-input").addEventListener("change", (event) => { selectFile(event.target.files[0]); event.target.value = ""; });
for (const eventName of ["dragenter", "dragover"]) $("dropzone").addEventListener(eventName, (event) => { event.preventDefault(); if (!busy) $("dropzone").classList.add("dragging"); });
for (const eventName of ["dragleave", "drop"]) $("dropzone").addEventListener(eventName, (event) => { event.preventDefault(); $("dropzone").classList.remove("dragging"); });
$("dropzone").addEventListener("drop", (event) => selectFile(event.dataTransfer.files[0]));
// Prevent the browser navigating away when files are dropped outside the upload area.
window.addEventListener("dragover", (event) => event.preventDefault());
window.addEventListener("drop", (event) => event.preventDefault());
$("confidence").addEventListener("input", () => { $("confidence-value").value = `${$("confidence").value}%`; });
$("iou").addEventListener("input", () => { $("iou-value").value = (Number($("iou").value) / 100).toFixed(2); });
$("refresh-model").addEventListener("click", checkModel);
$("analyze").addEventListener("click", runAnalysis);
$("view-result").addEventListener("click", () => showMedia(false));
$("view-original").addEventListener("click", () => showMedia(true));
$("delete-result").addEventListener("click", async () => {
  if (!currentJob || busy) return;
  $("delete-result").disabled = true;
  try { await api(`/api/jobs/${currentJob}`, {method: "DELETE"}); resetResults(); notice("Đã xóa kết quả khỏi máy chủ."); }
  catch (error) { notice(error.message, true); }
  finally { $("delete-result").disabled = false; }
});
window.addEventListener("beforeunload", (event) => { if (busy) { event.preventDefault(); event.returnValue = ""; } });
checkModel();
