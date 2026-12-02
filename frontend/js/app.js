import { backend, request } from './api.js';

const ui = Object.fromEntries([...document.querySelectorAll('[id]')].map(el => [el.id, el]));
ui.url.value = window.location.origin.startsWith('http') ? window.location.origin : 'http://localhost:8000';

let clip = null;
let previewUrl = null;
let camStream = null;
let camTimer = null;
let camBuffer = [];
let camFrameTimes = [];
let camBusy = false;
let camSequence = [];
let camSessionId = null;
let camReplayUrl = null;

function stopWebcam() {
  if (camSessionId) {
    const sessionId = camSessionId;
    camSessionId = null;
    request(backend(ui.url.value), 'webcam/stream/reset', { session_id: sessionId }, null, true)
      .catch(error => console.warn('Could not reset webcam session:', error));
  }
  if (camTimer) {
    clearInterval(camTimer.captureId);
    clearInterval(camTimer.inferId);
    camTimer = null;
  }
  if (camStream) {
    for (const track of camStream.getTracks()) track.stop();
    camStream = null;
  }
  if (camReplayUrl) {
    URL.revokeObjectURL(camReplayUrl);
    camReplayUrl = null;
  }
  ui.camVideo.pause();
  ui.camVideo.removeAttribute('src');
  ui.camVideo.load();
  ui.camVideo.srcObject = null;
  ui.camStart.disabled = false;
  ui.camStreamBtn.disabled = true;
  ui.camStreamBtn.hidden = false;
  ui.camStopBtn.hidden = true;
  ui.camStatus.textContent = 'Đã dừng webcam.';
}

// Tabs
function switchTab(active) {
  if (active !== 'cam' && (camStream || camReplayUrl || camTimer)) stopWebcam();
  const map = { v2t: [ui.tabV2T, ui.panelV2T], t2v: [ui.tabT2V, ui.panelT2V], cam: [ui.tabCam, ui.panelCam] };
  for (const [k, [btn, panel]] of Object.entries(map)) {
    const on = k === active;
    btn.setAttribute('aria-pressed', String(on));
    panel.hidden = !on;
  }
}
ui.tabV2T.onclick = () => switchTab('v2t');
ui.tabT2V.onclick = () => switchTab('t2v');
ui.tabCam.onclick = () => switchTab('cam');

// Health & Labels
async function loadMeta() {
  const base = backend(ui.url.value);
  try {
    const h = await request(base, 'health');
    ui.connection.textContent = `Kết nối OK · ${h.gpu_name} (${h.device}) · Models: ${h.loaded_models.join(', ')} · T2V glosses: ${h.t2v_gloss_count}`;
    ui.healthBadge.textContent = `${h.num_classes} Glosses · ${h.gpu_name}`;
    const lbl = await request(base, 'labels');
    ui.labels.textContent = `${lbl.count} ký hiệu: ` + lbl.labels.join(' · ');
  } catch (e) {
    ui.connection.textContent = e.message;
  }
}
ui.health.onclick = loadMeta;
loadMeta();

// Panel 1: Video-to-Text
function loadFile(file) {
  if (!file || !file.size) return;
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  clip = file;
  previewUrl = URL.createObjectURL(file);
  ui.player.src = previewUrl;
  ui.player.controls = true;
  ui.player.hidden = false;
  ui.empty.hidden = true;
  ui.info.textContent = `${file.name} (${(file.size / 1024).toFixed(1)} KB)`;
  ui.submit.disabled = false;
}
ui.choose.onclick = () => ui.file.click();
ui.file.onchange = () => loadFile(ui.file.files[0]);
ui.stage.ondragover = e => { e.preventDefault(); ui.stage.classList.add('drag'); };
ui.stage.ondragleave = () => ui.stage.classList.remove('drag');
ui.stage.ondrop = e => { e.preventDefault(); ui.stage.classList.remove('drag'); loadFile(e.dataTransfer.files[0]); };

ui.submit.onclick = async () => {
  if (!clip) return;
  const base = backend(ui.url.value);
  ui.submit.disabled = true;
  ui.submit.textContent = 'Đang nhận diện...';
  ui.output.innerHTML = '<p class="muted">Đang xử lý video trên GPU...</p>';
  try {
    const mode = ui.mode.value;
    const model = ui.v2tModel.value;
    const path = mode === 'sequence' ? 'decode-stream' : `recognize-clip?model=${encodeURIComponent(model)}`;
    const data = await request(base, path, clip);
    if (mode === 'sequence') {
      ui.output.innerHTML = `
        <h3>Chuỗi ký hiệu</h3>
        <p class="answer">${data.decoded_gloss_sequence.join(' → ')}</p>
        <p><strong>Tiếng Việt:</strong> ${data.vietnamese}</p>
        <p class="muted">Latency: ${data.latency_ms} ms</p>
      `;
    } else {
      const pct = (data.confidence * 100).toFixed(2);
      const list = data.top5.map(x => `<li>${x.gloss} · ${(x.confidence * 100).toFixed(2)}%</li>`).join('');
      ui.output.innerHTML = `
        ${data.status === 'uncertain' ? '<p class="warn">Độ tin cậy thấp (dưới ngưỡng 30%), hiển thị dự đoán gần nhất.</p>' : ''}
        <h3>Ký hiệu dự đoán</h3>
        <p class="answer">${data.gloss}</p>
        <div class="bar-wrap"><div class="bar-fill" style="width:${Math.min(100, data.confidence * 100)}%"></div></div>
        <p><strong>Độ tin cậy:</strong> ${pct}% · <strong>Model:</strong> ${data.model_used} · <strong>Latency:</strong> ${data.latency_ms} ms</p>
        <p><strong>Câu tiếng Việt:</strong> ${data.vietnamese}</p>
        <h3>Top-5 dự đoán</h3>
        <ol>${list}</ol>
      `;
    }
  } catch (e) {
    ui.output.innerHTML = `<p class="warn">${e.message}</p>`;
  } finally {
    ui.submit.disabled = false;
    ui.submit.textContent = 'Nhận diện video';
  }
};

// Panel 2: Text-to-Video / AI Avatar
document.querySelectorAll('.chip').forEach(btn => {
  btn.onclick = () => { ui.t2vText.value = btn.dataset.text; };
});

ui.t2vBtn.onclick = async () => {
  const text = ui.t2vText.value.trim();
  if (!text) return;
  const base = backend(ui.url.value);
  ui.t2vBtn.disabled = true;
  ui.t2vStatus.textContent = 'Đang tìm gloss và tạo video...';
  ui.t2vPlayer.hidden = true;
  try {
    const data = await request(base, 'text-to-sign', { text, mode: ui.t2vMode.value }, null, true);
    let html = `<p><strong>Gloss khớp dữ liệu:</strong> ${data.matched_glosses.length ? data.matched_glosses.join(' → ') : 'Không có'}</p>`;
    if (data.unmatched_tokens?.length) {
      html += `<p class="warn">${data.limitation_note}</p>`;
    }
    ui.t2vResult.innerHTML = html;
    if (data.video_url) {
      ui.t2vPlayer.src = base + data.video_url + '?t=' + Date.now();
      ui.t2vPlayer.hidden = false;
      ui.t2vPlayer.play().catch(() => {});
      ui.t2vStatus.textContent = 'Hoàn tất.';
    } else {
      ui.t2vStatus.textContent = 'Không tìm thấy clip khớp trong dataset.';
    }
  } catch (e) {
    ui.t2vResult.innerHTML = `<p class="warn">${e.message}</p>`;
    ui.t2vStatus.textContent = '';
  } finally {
    ui.t2vBtn.disabled = false;
  }
};

// Panel 3: Real-time Webcam
ui.camStart.onclick = async () => {
  if (camStream || camReplayUrl) return;
  try {
    camStream = await navigator.mediaDevices.getUserMedia({ video: { width: 480, height: 360 }, audio: false });
    ui.camVideo.srcObject = camStream;
    ui.camStart.disabled = true;
    ui.camStreamBtn.disabled = false;
    ui.camStatus.textContent = 'Webcam đã sẵn sàng. Bấm "Bắt đầu nhận diện Real-time".';
  } catch (e) {
    ui.camStatus.textContent = 'Không mở được webcam trình duyệt: ' + e.message;
  }
};

ui.camReplayChoose.onclick = () => ui.camReplayFile.click();
ui.camReplayFile.onchange = () => {
  const file = ui.camReplayFile.files[0];
  if (!file || !file.size) return;
  if (camStream || camReplayUrl || camTimer) stopWebcam();
  camReplayUrl = URL.createObjectURL(file);
  ui.camVideo.src = camReplayUrl;
  ui.camVideo.loop = false;
  ui.camVideo.muted = true;
  ui.camVideo.onloadedmetadata = () => {
    ui.camStart.disabled = true;
    ui.camStreamBtn.disabled = false;
    ui.camStatus.textContent = `Video replay đã sẵn sàng: ${file.name}. Bấm "Bắt đầu nhận diện Real-time".`;
  };
  ui.camVideo.onended = () => {
    if (camTimer) stopWebcam();
  };
  ui.camVideo.play().catch(() => {});
};

ui.camStreamBtn.onclick = () => {
  if (!camStream && !camReplayUrl) return;
  ui.camVideo.play().catch(() => {});
  const ctx = ui.camCanvas.getContext('2d');
  camBuffer = [];
  camFrameTimes = [];
  camSequence = [];
  ui.camStreamBtn.hidden = true;
  ui.camStopBtn.hidden = false;
  ui.camStatus.textContent = `${camReplayUrl ? 'Đang replay video' : 'Đang đọc webcam'} với cửa sổ trượt 32 frame; cần vài giây để khởi động...`;
  const captureWidth = ui.camVideo.videoWidth || 480;
  const captureHeight = ui.camVideo.videoHeight || 360;
  ui.camCanvas.width = captureWidth;
  ui.camCanvas.height = captureHeight;
  const sessionId = globalThis.crypto?.randomUUID
    ? globalThis.crypto.randomUUID()
    : `${Date.now()}-${Math.random().toString(36).slice(2)}`;
  camSessionId = sessionId;

  const captureId = setInterval(() => {
    ctx.drawImage(ui.camVideo, 0, 0, captureWidth, captureHeight);
    camBuffer.push(ui.camCanvas.toDataURL('image/jpeg', 0.9));
    camFrameTimes.push(performance.now());
    if (camBuffer.length > 32) {
      camBuffer.shift();
      camFrameTimes.shift();
    }
  }, 100);

  const inferId = setInterval(async () => {
    if (camBusy || camBuffer.length < 32) return;
    camBusy = true;
    try {
      const base = backend(ui.url.value);
      const requestStarted = performance.now();
      const newestFrameCapturedAt = camFrameTimes[camFrameTimes.length - 1];
      const data = await request(base, 'webcam/stream', {
        frames: [...camBuffer],
        model: ui.camModel.value,
        session_id: sessionId,
      }, null, true);
      const displayedAt = performance.now();
      const roundTripMs = Math.round(displayedAt - requestStarted);
      const newestFrameToTextMs = Math.round(displayedAt - newestFrameCapturedAt);
      if (data.emitted_gloss) {
        camSequence.push(data.emitted_gloss);
        if (camSequence.length > 20) camSequence.shift();
      }
      const currentGloss = data.stable_gloss;
      const top3 = data.top3.map(x => `<li>${x.gloss} · ${(x.confidence * 100).toFixed(1)}%</li>`).join('');
      ui.camOutput.innerHTML = `
        <h3>Ký hiệu hiện tại</h3>
        <p class="answer">${currentGloss || (data.status === 'uncertain' ? 'Chưa đủ tin cậy' : 'Đang xác nhận...')}</p>
        <div class="bar-wrap"><div class="bar-fill" style="width:${Math.min(100, data.confidence * 100)}%"></div></div>
        <p><strong>Trạng thái:</strong> ${data.status === 'uncertain' ? 'Chưa xác nhận' : (currentGloss ? 'Ổn định' : 'Đang xác nhận')} · <strong>Độ tin cậy:</strong> ${(data.confidence * 100).toFixed(1)}% · <strong>Server:</strong> ${data.latency_ms} ms · <strong>Pose mới:</strong> ${data.pose_frames_processed} frames / ${data.pose_extraction_latency_ms} ms · <strong>Yêu cầu→phản hồi:</strong> ${roundTripMs} ms · <strong>Frame mới nhất→text:</strong> ${newestFrameToTextMs} ms (${data.frames_received} frames)</p>
        <p><strong>Chuỗi tạm thời:</strong> ${camSequence.length ? camSequence.join(' → ') : '—'}</p>
        <p class="muted">Ứng viên hiện tại: ${data.candidate_gloss || '—'} · phiếu ổn định: ${data.stability_votes}</p>
        <ol>${top3}</ol>
      `;
    } catch (e) {
      ui.camOutput.innerHTML = `<p class="warn">${e.message}</p>`;
    } finally {
      camBusy = false;
    }
  }, 200);

  camTimer = { captureId, inferId };
};

ui.camStopBtn.onclick = stopWebcam;
window.addEventListener('beforeunload', stopWebcam);
