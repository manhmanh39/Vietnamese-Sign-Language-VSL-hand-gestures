import { backend, request } from './api.js';

const ui = Object.fromEntries([...document.querySelectorAll('[id]')].map(el => [el.id, el]));
ui.url.value = window.location.origin.startsWith('http') ? window.location.origin : 'http://localhost:8000';

function escapeHtml(value) {
  return String(value).replace(/[&<>"']/g, character => ({
    '&': '&amp;',
    '<': '&lt;',
    '>': '&gt;',
    '"': '&quot;',
    "'": '&#39;',
  })[character]);
}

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
let camSegmentRecording = false;
let camSegmentBusy = false;
let camSegmentFrames = [];
let camSentence = [];
let camTranslationRequest = 0;
let camCaptureFps = 20;
let camPoseFrameStride = 4;
let camSegmentMaxFrames = 240;
let camAutoLoop = false;
let camHandsAutoActive = false;

function getAllowedGlosses() {
  if (!ui.camFilterEnabled?.checked) return null;
  const raw = (ui.camFilterList?.value || '').split(',').map(s => s.trim().toLowerCase()).filter(Boolean);
  return raw.length ? raw : null;
}

function renderCamSentence() {
  ui.camSentence.textContent = camSentence.length
    ? camSentence.map(item => item.gloss).join(' → ')
    : 'Chưa có gloss';
  ui.camSentenceUndo.disabled = camSentence.length === 0;
  ui.camSentenceClear.disabled = camSentence.length === 0;
}

function renderCamContext() {
  if (ui.camContextGlosses) {
    ui.camContextGlosses.textContent = camSequence.length
      ? camSequence.join(' → ')
      : 'Chưa có gloss';
  }
  if (ui.camContextClear) ui.camContextClear.disabled = camSequence.length === 0;
}

function appendCamContextGloss(gloss) {
  camSequence.push(gloss);
  renderCamContext();
  updateCamContextTranslation();
  ui.camSegmentStatus.textContent = `Đã thêm “${gloss}” vào câu. Chọn dấu tiếp theo hoặc xóa lịch sử khi muốn bắt đầu câu mới.`;
}

async function updateCamContextTranslation() {
  const requestId = ++camTranslationRequest;
  const glosses = [...camSequence];
  if (!glosses.length) {
    ui.camContextVietnamese.textContent = 'Chưa có câu';
    ui.camContextRules.textContent = '';
    return;
  }

  ui.camContextVietnamese.textContent = 'Đang cập nhật câu...';
  try {
    const data = await request(
      backend(ui.url.value),
      'translate-gloss-sequence',
      { glosses },
      null,
      true,
    );
    if (requestId !== camTranslationRequest) return;
    ui.camContextVietnamese.textContent = data.vietnamese || 'Chưa đủ gloss để tạo câu.';
    ui.camContextRules.textContent = (data.applied_rules || [])
      .map(rule => rule.description)
      .join(' · ');
  } catch (error) {
    if (requestId !== camTranslationRequest) return;
    ui.camContextVietnamese.textContent = `Chưa dịch được chuỗi gloss: ${error.message}`;
    ui.camContextRules.textContent = '';
  }
}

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
  camSegmentRecording = false;
  camSegmentBusy = false;
  camAutoLoop = false;
  camHandsAutoActive = false;
  camSegmentFrames = [];
  ui.camSegmentStart.disabled = true;
  if (ui.camSegmentQuick) ui.camSegmentQuick.disabled = true;
  if (ui.camAutoBtn) {
    ui.camAutoBtn.disabled = true;
    ui.camAutoBtn.textContent = 'Rảnh tay (Tự động)';
  }
  ui.camSegmentFinish.disabled = true;
  ui.camSegmentChoices.replaceChildren();
  ui.camStatus.textContent = 'Đã dừng webcam.';
  ui.camSegmentStatus.textContent = 'Mở camera hoặc replay để bắt đầu.';
}

let currentTab = 'v2t';
let recognitionLabels = [];
let t2vLabels = [];

function renderLabels() {
  if (!ui.labels) return;
  const q = (ui.labelSearch?.value || '').trim().toLowerCase();
  const isT2V = currentTab === 't2v';
  const source = isT2V ? t2vLabels : recognitionLabels;
  if (ui.labelsSummary) {
    ui.labelsSummary.textContent = isT2V
      ? `Hướng dẫn & ${t2vLabels.length} ký hiệu có Video / Avatar (Tab 2 · bấm từ để điền)`
      : `Hướng dẫn & ${recognitionLabels.length} ký hiệu nhận diện (Tab ${currentTab === 'v2t' ? '1' : '3'})`;
  }
  const filtered = q ? source.filter(w => w.toLowerCase().includes(q)) : source;
  if (!source.length) {
    ui.labels.textContent = isT2V ? 'Chưa có dữ liệu Text-to-Video.' : 'Đang tải danh sách nhãn...';
    return;
  }
  if (!filtered.length) {
    ui.labels.textContent = `Không tìm thấy ký hiệu khớp "${q}".`;
    return;
  }
  if (isT2V) {
    ui.labels.replaceChildren();
    const wrap = document.createElement('div');
    wrap.className = 'row';
    wrap.style.marginTop = '4px';
    for (const word of filtered) {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'chip';
      btn.textContent = word;
      btn.onclick = () => {
        ui.t2vText.value = word;
        ui.t2vText.focus();
      };
      wrap.append(btn);
    }
    ui.labels.append(wrap);
  } else {
    ui.labels.textContent = `${filtered.length}/${source.length} ký hiệu: ` + filtered.join(' · ');
  }
}

// Tabs
function switchTab(active) {
  currentTab = active;
  if (active !== 'cam' && (camStream || camReplayUrl || camTimer)) stopWebcam();
  const map = { v2t: [ui.tabV2T, ui.panelV2T], t2v: [ui.tabT2V, ui.panelT2V], cam: [ui.tabCam, ui.panelCam] };
  for (const [k, [btn, panel]] of Object.entries(map)) {
    const on = k === active;
    btn.setAttribute('aria-pressed', String(on));
    panel.hidden = !on;
  }
  renderLabels();
}
ui.tabV2T.onclick = () => switchTab('v2t');
ui.tabT2V.onclick = () => switchTab('t2v');
ui.tabCam.onclick = () => switchTab('cam');
if (ui.labelSearch) ui.labelSearch.oninput = renderLabels;

// Health & Labels
async function loadMeta() {
  const base = backend(ui.url.value);
  try {
    const h = await request(base, 'health');
    ui.connection.textContent = `Kết nối OK · ${h.gpu_name} (${h.device}) · Models: ${h.loaded_models.join(', ')} · T2V glosses: ${h.t2v_gloss_count}`;
    ui.healthBadge.textContent = `${h.num_classes} Glosses · ${h.gpu_name}`;
    const lbl = await request(base, 'labels');
    recognitionLabels = Array.isArray(lbl.labels) ? lbl.labels : [];
    t2vLabels = Array.isArray(lbl.t2v_labels) ? lbl.t2v_labels : [];
    renderLabels();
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

// Panel 2: Text-to-Sign / 2D Avatar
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
    const matched = (data.matched_glosses || []).map(escapeHtml).join(' → ') || 'Không có';
    let html = `<p><strong>Gloss khớp dữ liệu:</strong> ${matched}</p>`;
    if (data.gloss_sequence?.length) {
      html += `<p><strong>Chuỗi gloss sau luật:</strong> ${data.gloss_sequence.map(escapeHtml).join(' → ')}</p>`;
    }
    if (data.rendered_glosses?.length) {
      html += `<p><strong>Đã render:</strong> ${data.rendered_glosses.map(escapeHtml).join(' → ')}</p>`;
    }
    if (data.applied_rules?.length) {
      html += `<p><strong>Luật đã áp dụng:</strong> ${data.applied_rules.map(rule => escapeHtml(rule.description)).join(' · ')}</p>`;
    }
    if (data.unrecognized_tokens?.length) {
      html += `<p class="warn"><strong>Từ chưa có trong từ điển:</strong> ${data.unrecognized_tokens.map(escapeHtml).join(', ')}</p>`;
    }
    if (data.aliases_applied?.length) {
      const aliases = data.aliases_applied
        .map(item => `${escapeHtml(item.input)} → ${escapeHtml(item.gloss)}`)
        .join(' · ');
      html += `<p><strong>Ánh xạ gần đúng:</strong> ${aliases}</p>`;
    }
    if (data.limitation_note) {
      const noticeClass = data.status === 'partial' || data.status === 'no_match' ? 'warn' : 'muted';
      html += `<p class="${noticeClass}">${escapeHtml(data.limitation_note)}</p>`;
    }
    ui.t2vResult.innerHTML = html;
    if (data.video_url) {
      ui.t2vPlayer.src = base + data.video_url + '?t=' + Date.now();
      ui.t2vPlayer.hidden = false;
      ui.t2vPlayer.play().catch(() => { });
      ui.t2vStatus.textContent = data.status === 'partial'
        ? 'Đã tạo đầu ra một phần; xem các gloss chưa được hỗ trợ ở trên.'
        : 'Hoàn tất.';
    } else {
      ui.t2vStatus.textContent = data.limitation_note || 'Không tìm thấy dữ liệu khớp.';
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
    camStream = await navigator.mediaDevices.getUserMedia({
      video: {
        width: { ideal: 640 },
        height: { ideal: 480 },
        frameRate: { ideal: 20 },
      },
      audio: false,
    });
    ui.camVideo.srcObject = camStream;
    ui.camStart.disabled = true;
    ui.camStreamBtn.disabled = false;
    const settings = camStream.getVideoTracks()[0].getSettings();
    camCaptureFps = Math.min(20, Math.max(1, Number(settings.frameRate) || 20));
    camPoseFrameStride = Math.max(1, Math.round(camCaptureFps / 5));
    camSegmentMaxFrames = Math.round(camCaptureFps * 12);
    const dimensions = settings.width && settings.height
      ? `${settings.width}×${settings.height}`
      : 'độ phân giải camera';
    ui.camStatus.textContent = `Webcam ${dimensions} · ${camCaptureFps.toFixed(0)} fps đã sẵn sàng.`;
    ui.camStreamBtn.click();
  } catch (e) {
    ui.camStatus.textContent = 'Không mở được webcam trình duyệt: ' + e.message;
  }
};

ui.camMirror.onchange = () => {
  ui.camVideo.classList.toggle('mirrored', ui.camMirror.checked);
};

ui.camReplayChoose.onclick = () => ui.camReplayFile.click();
ui.camReplayFile.onchange = () => {
  const file = ui.camReplayFile.files[0];
  if (!file || !file.size) return;
  if (camStream || camReplayUrl || camTimer) stopWebcam();
  camCaptureFps = 20;
  camPoseFrameStride = 4;
  camSegmentMaxFrames = 240;
  camReplayUrl = URL.createObjectURL(file);
  ui.camVideo.src = camReplayUrl;
  ui.camVideo.loop = false;
  ui.camVideo.muted = true;
  ui.camVideo.onloadedmetadata = () => {
    ui.camStart.disabled = true;
    ui.camStreamBtn.disabled = false;
    ui.camStatus.textContent = `Video replay: ${file.name}.`;
    ui.camStreamBtn.click();
  };
  ui.camVideo.onended = () => {
    if (camTimer) stopWebcam();
  };
  ui.camVideo.play().catch(() => { });
};

ui.camStreamBtn.onclick = () => {
  if (!camStream && !camReplayUrl) return;
  ui.camVideo.play().catch(() => { });
  const ctx = ui.camCanvas.getContext('2d');
  camBuffer = [];
  camFrameTimes = [];
  renderCamContext();
  ui.camStreamBtn.hidden = true;
  ui.camStopBtn.hidden = false;
  ui.camSegmentStart.disabled = false;
  if (ui.camSegmentQuick) ui.camSegmentQuick.disabled = false;
  if (ui.camAutoBtn) ui.camAutoBtn.disabled = false;
  ui.camSegmentFinish.disabled = true;
  ui.camSegmentStatus.textContent = 'Sẵn sàng! Bấm "Rảnh tay (Tự động)" hoặc "Quay 1 ký hiệu (2.5s)".';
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
    ctx.save();
    if (ui.camMirror.checked) {
      ctx.translate(captureWidth, 0);
      ctx.scale(-1, 1);
    }
    ctx.drawImage(ui.camVideo, 0, 0, captureWidth, captureHeight);
    ctx.restore();
    const frame = ui.camCanvas.toDataURL('image/jpeg', 0.75);
    camBuffer.push(frame);
    if (camSegmentRecording) {
      if (camSegmentFrames.length < camSegmentMaxFrames) {
        camSegmentFrames.push(frame);
        if (camSegmentFrames.length === camSegmentMaxFrames) {
          ui.camSegmentStatus.textContent = 'Đã đạt giới hạn ghi 12 giây; hãy chấm điểm đoạn này.';
        }
      }
    }
    camFrameTimes.push(performance.now());
    if (camBuffer.length > 36) {
      camBuffer.shift();
      camFrameTimes.shift();
    }
  }, Math.round(1000 / camCaptureFps));

  const inferId = setInterval(async () => {
    if (camBusy || camSegmentBusy || camBuffer.length < 20) return;
    if (camSegmentRecording && !camHandsAutoActive) return;
    camBusy = true;
    try {
      const base = backend(ui.url.value);
      const requestStarted = performance.now();
      const newestFrameCapturedAt = camFrameTimes[camFrameTimes.length - 1];
      const allowedGlosses = getAllowedGlosses();
      const data = await request(base, 'webcam/stream', {
        frames: [...camBuffer],
        model: ui.camModel.value,
        session_id: sessionId,
        pose_frame_stride: camPoseFrameStride,
        ...(allowedGlosses ? { allowed_glosses: allowedGlosses } : {}),
      }, null, true);
      if (ui.camAutoHands?.checked && data.detected_hands) {
        const anyHand = Boolean(data.detected_hands.left || data.detected_hands.right);
        if (anyHand && !camSegmentRecording && !camHandsAutoActive) {
          camHandsAutoActive = true;
          camSegmentFrames = [...camBuffer.slice(-10)];
          camSegmentRecording = true;
          ui.camSegmentStatus.textContent = '● Phát hiện giơ tay — đang tự động ghi ký hiệu...';
        } else if (!anyHand && camHandsAutoActive && camSegmentRecording) {
          camHandsAutoActive = false;
          if (camSegmentFrames.length >= 10) {
            ui.camSegmentStatus.textContent = 'Đã hạ tay — đang chấm điểm đoạn vừa ký...';
            setTimeout(() => { if (camSegmentRecording && !camSegmentBusy) ui.camSegmentFinish.onclick(); }, 0);
          } else {
            camSegmentRecording = false;
            camSegmentFrames = [];
          }
        }
      }
      const displayedAt = performance.now();
      const roundTripMs = Math.round(displayedAt - requestStarted);
      const newestFrameToTextMs = Math.round(displayedAt - newestFrameCapturedAt);
      if (data.emitted_gloss) {
        camSequence.push(data.emitted_gloss);
        renderCamContext();
        updateCamContextTranslation();
      }
      const currentGloss = data.stable_gloss;
      const top3 = data.top3.map(x => `<li>${x.gloss} · ${(x.confidence * 100).toFixed(1)}%</li>`).join('');
      const detectedHands = data.detected_hands
        ? [data.detected_hands.left && 'trái', data.detected_hands.right && 'phải']
          .filter(Boolean).join(', ') || 'không thấy'
        : 'chưa có dữ liệu';
      ui.camOutput.innerHTML = `
        <h3>Ký hiệu hiện tại</h3>
        <p class="answer">${currentGloss || (data.status === 'uncertain' ? 'Chưa đủ tin cậy' : 'Đang xác nhận...')}</p>
        <div class="bar-wrap"><div class="bar-fill" style="width:${Math.min(100, data.confidence * 100)}%"></div></div>
        <p><strong>Trạng thái:</strong> ${data.status === 'uncertain' ? 'Chưa xác nhận' : (currentGloss ? 'Ổn định' : 'Đang xác nhận')} · <strong>Tay MediaPipe:</strong> ${detectedHands} · <strong>Độ tin cậy:</strong> ${(data.confidence * 100).toFixed(1)}% · <strong>Server:</strong> ${data.latency_ms} ms · <strong>Pose mới:</strong> ${data.pose_frames_processed} frames / ${data.pose_extraction_latency_ms} ms · <strong>Yêu cầu→phản hồi:</strong> ${roundTripMs} ms · <strong>Frame mới nhất→text:</strong> ${newestFrameToTextMs} ms (${data.frames_received} frames)</p>
        <p class="muted">Ứng viên hiện tại: ${data.candidate_gloss || '—'} · phiếu ổn định: ${data.stability_votes}</p>
        <ol>${top3}</ol>
      `;
    } catch (e) {
      ui.camOutput.innerHTML = `<p class="warn">${e.message}</p>`;
    } finally {
      camBusy = false;
    }
  }, 500);

  camTimer = { captureId, inferId };
};

async function runOneQuickSegment() {
  if (!camTimer || camSegmentBusy) return;
  if (camHandsAutoActive) {
    camHandsAutoActive = false;
    camSegmentRecording = false;
    camSegmentFrames = [];
  }
  if (camSegmentRecording) return;
  ui.camSegmentQuick.disabled = true;
  ui.camSegmentStart.disabled = true;
  ui.camSegmentChoices.replaceChildren();
  try {
    for (const sec of [3, 2, 1]) {
      if (!camTimer) return;
      ui.camSegmentStatus.textContent = `Chuẩn bị vào khung hình... ${sec}`;
      await new Promise(r => setTimeout(r, 600));
    }
    if (!camTimer) return;
    camSegmentFrames = [];
    camSegmentRecording = true;
    ui.camSegmentFinish.disabled = false;
    ui.camSegmentStatus.textContent = '● ĐANG QUAY (2.5 giây) — thực hiện ký hiệu ngay!';
    await new Promise(r => setTimeout(r, 2500));
    if (camSegmentRecording && !camSegmentBusy) {
      await ui.camSegmentFinish.onclick();
    }
  } finally {
    if (!camSegmentRecording && !camSegmentBusy && ui.camSegmentQuick) {
      ui.camSegmentQuick.disabled = !camTimer;
    }
  }
}

if (ui.camSegmentQuick) {
  ui.camSegmentQuick.onclick = () => runOneQuickSegment();
}

if (ui.camAutoBtn) {
  ui.camAutoBtn.onclick = async () => {
    if (!camTimer) return;
    if (camAutoLoop) {
      camAutoLoop = false;
      ui.camAutoBtn.textContent = 'Rảnh tay (Tự động)';
      ui.camSegmentStatus.textContent = 'Đã tắt chế độ rảnh tay.';
      return;
    }
    camAutoLoop = true;
    ui.camAutoBtn.textContent = 'Tắt Rảnh tay';
    while (camAutoLoop && camTimer) {
      await runOneQuickSegment();
      if (!camAutoLoop || !camTimer) break;
      ui.camSegmentStatus.textContent += ' (Chuẩn bị ký hiệu tiếp theo...)';
      await new Promise(r => setTimeout(r, 1500));
    }
    camAutoLoop = false;
    if (ui.camAutoBtn) ui.camAutoBtn.textContent = 'Rảnh tay (Tự động)';
  };
}

ui.camSegmentStart.onclick = () => {
  if (!camTimer || camSegmentRecording || camSegmentBusy) return;
  camSegmentFrames = [];
  camSegmentRecording = true;
  ui.camSegmentStart.disabled = true;
  if (ui.camSegmentQuick) ui.camSegmentQuick.disabled = true;
  ui.camSegmentFinish.disabled = false;
  ui.camSegmentChoices.replaceChildren();
  ui.camSegmentStatus.textContent = 'Đang ghi một ký hiệu (tối đa 12 giây). Diễn xong rồi bấm “Chấm điểm đoạn”.';
};

ui.camSegmentFinish.onclick = async () => {
  if (!camSegmentRecording || camSegmentBusy) return;
  camSegmentRecording = false;
  camSegmentBusy = true;
  ui.camSegmentFinish.disabled = true;
  ui.camSegmentStatus.textContent = 'Đang phân loại đoạn ký hiệu...';

  try {
    while (camBusy) await new Promise(resolve => setTimeout(resolve, 40));
    if (camSegmentFrames.length < 3) {
      ui.camSegmentStatus.textContent = 'Đoạn quá ngắn; hãy ghi ít nhất 3 frame rồi thử lại.';
      return;
    }

    const sourceFrames = camSegmentFrames;
    const frames = sourceFrames.length <= 64
      ? sourceFrames
      : Array.from(
        { length: 64 },
        (_, index) => sourceFrames[Math.round(index * (sourceFrames.length - 1) / 63)],
      );
    const sampledPoseFrames = sourceFrames.filter(
      (_, index) => index % camPoseFrameStride === 0,
    );
    const poseFrames = sampledPoseFrames.length >= 3
      ? sampledPoseFrames
      : sourceFrames;
    const allowedGlosses = getAllowedGlosses();
    const data = await request(
      backend(ui.url.value),
      'webcam/predict-frames',
      {
        frames,
        pose_frames: poseFrames,
        model: ui.camModel.value,
        reset_pose_tracker: true,
        ...(allowedGlosses ? { allowed_glosses: allowedGlosses } : {}),
      },
      null,
      true,
    );

    ui.camSegmentChoices.replaceChildren();
    const candidates = Array.isArray(data.top5) ? data.top5 : [];
    if (!candidates.length) {
      ui.camSegmentStatus.textContent = data.status === 'no_match'
        ? 'Không thấy tay rõ trong đoạn này; thử chiếu sáng tốt hơn và ghi lại.'
        : 'Model không trả về ứng viên cho đoạn này.';
      return;
    }

    const top1 = candidates[0];
    ui.camSegmentStatus.textContent = data.status === 'uncertain'
      ? 'Độ tin cậy thấp, hiển thị Top-5 dự đoán gần nhất:'
      : 'Kết quả nhận diện đoạn vừa quay:';
    const prediction = document.createElement('p');
    prediction.className = 'answer';
    prediction.textContent = top1.gloss;
    const confidence = document.createElement('p');
    confidence.textContent = `Độ tin cậy: ${(top1.confidence * 100).toFixed(1)}% · Model: ${data.model_used || ui.camModel.value}`;
    const heading = document.createElement('h3');
    heading.textContent = 'Chọn gloss để thêm vào câu';
    const choices = document.createElement('div');
    choices.className = 'row';
    for (const candidate of candidates) {
      const button = document.createElement('button');
      button.type = 'button';
      button.className = 'chip';
      button.textContent = `${candidate.gloss} · ${(candidate.confidence * 100).toFixed(1)}%`;
      button.addEventListener('click', () => appendCamContextGloss(candidate.gloss));
      choices.append(button);
    }
    ui.camSegmentChoices.append(prediction, confidence, heading, choices);
  } catch (error) {
    ui.camSegmentStatus.textContent = `Lỗi khi phân loại đoạn: ${error.message}`;
  } finally {
    camSegmentBusy = false;
    camSegmentFrames = [];
    ui.camSegmentStart.disabled = !camTimer;
    if (ui.camSegmentQuick) ui.camSegmentQuick.disabled = !camTimer;
  }
};

ui.camSentenceUndo.onclick = () => {
  camSentence.pop();
  renderCamSentence();
};

ui.camSentenceClear.onclick = () => {
  camSentence = [];
  renderCamSentence();
};

if (ui.camContextClear) {
  ui.camContextClear.onclick = () => {
    camSequence = [];
    renderCamContext();
    updateCamContextTranslation();
  };
}

ui.camStopBtn.onclick = stopWebcam;
window.addEventListener('beforeunload', stopWebcam);
renderCamSentence();
renderCamContext();
