import {backend, request} from './api.js';
import {notice, render} from './results.js';

const ui = Object.fromEntries([...document.querySelectorAll('[id]')].map(el => [el.id, el]));
let source = 'upload';
let clip, preview, stream, recorder, pending;
let generation = 0;
let opening = false;
const initial = 'Kết quả sẽ xuất hiện sau khi bạn gửi video.';
ui.labels.textContent = 'Danh sách pilot · ' + ["bà","bánh mì","buổi sáng","chúc mừng","con chuột","con cọp","con muỗi","con nuôi","cửa hàng","dây điện","dầu ăn","em trai","giúp đỡ","h","hiểu","hoa","học giỏi","họp","hỏi","hối hận","kinh nghiệm","màn","màu trắng","mùa xuân","thường xuyên","tò mò","xem","yếu"].join(' · ');
function sync() {
  const cam = source === 'webcam';
  ui.upload.setAttribute('aria-pressed', String(!cam));
  ui.webcam.setAttribute('aria-pressed', String(cam));
  ui.choose.hidden = cam;
  ui.camera.hidden = !cam || !!stream;
  ui.camera.disabled = opening;
  ui.record.hidden = !stream || !!recorder;
  ui.stop.hidden = !recorder;
  ui.download.hidden = !cam || !clip;
  ui.download.disabled = !clip;
  ui.submit.disabled = !clip || !!pending;
  ui.submit.textContent = pending ? 'Đang nhận diện…' : 'Nhận diện video';
  ui.player.hidden = !clip && !stream;
  ui.empty.hidden = !ui.player.hidden;
  ui.prompt.textContent = cam ? 'Quay video ký hiệu' : 'Kéo thả video vào đây';
  ui.hint.textContent = cam ? 'Nhận diện sau khi dừng quay' : 'MP4 hoặc WebM';
}
function cancelPrediction() {
  pending?.abort();
  pending = null;
  notice(initial);
}
function release() {
  generation++;
  opening = false;
  if (recorder && recorder.state !== 'inactive') recorder.stop();
  recorder = null;
  stream?.getTracks().forEach(track => track.stop());
  stream = null;
  ui.player.pause();
  ui.player.srcObject = null;
  ui.player.removeAttribute('src');
  ui.player.load();
  if (preview) URL.revokeObjectURL(preview);
  clip = preview = null;
  ui.file.value = '';
  cancelPrediction();
}
function selectSource(next) {
  release();
  source = next;
  ui.info.textContent = '';
  sync();
}
function loadClip(blob, name) {
  release();
  clip = blob;
  preview = URL.createObjectURL(blob);
  ui.player.controls = true;
  ui.player.muted = false;
  ui.player.src = preview;
  ui.info.textContent = name;
  sync();
}
function upload(file) {
  if (!file) return;
  if (!file.size || !/\.(mp4|webm)$/i.test(file.name)) {
    selectSource('upload');
    ui.info.textContent = 'Hãy chọn tệp MP4 hoặc WebM có dữ liệu.';
    return;
  }
  loadClip(file, file.name);
}
ui.upload.onclick = () => selectSource('upload');
ui.webcam.onclick = () => selectSource('webcam');
ui.choose.onclick = () => ui.file.click();
ui.file.onchange = () => upload(ui.file.files[0]);
ui.stage.ondragover = e => { e.preventDefault(); if (source === 'upload') ui.stage.classList.add('drag'); };
ui.stage.ondragleave = () => ui.stage.classList.remove('drag');
ui.stage.ondrop = e => {
  e.preventDefault();
  ui.stage.classList.remove('drag');
  if (source === 'upload') upload(e.dataTransfer.files[0]);
};
ui.camera.onclick = async () => {
  release();
  const token = generation;
  opening = true;
  sync();
  ui.info.textContent = 'Đang yêu cầu quyền camera…';
  try {
    if (!navigator.mediaDevices?.getUserMedia || !window.MediaRecorder)
      throw new Error('Hãy dùng trình duyệt hỗ trợ quay video trên localhost hoặc HTTPS.');
    const media = await navigator.mediaDevices.getUserMedia({video:true, audio:false});
    if (token !== generation) { media.getTracks().forEach(t => t.stop()); return; }
    stream = media;
    ui.player.srcObject = media;
    ui.player.controls = false;
    ui.player.muted = true;
    await ui.player.play();
    if (token === generation) ui.info.textContent = 'Giữ hai tay trong khung hình rồi bấm bắt đầu quay.';
  } catch (e) {
    if (token !== generation) return;
    release();
    ui.info.textContent = e.name === 'NotAllowedError' ? 'Quyền camera bị từ chối. Hãy cấp quyền rồi mở lại camera.' : 'Không mở được camera. ' + e.message;
  } finally { if (token === generation) opening = false; sync(); }
};
ui.record.onclick = () => {
  const token = generation;
  const chunks = [];
  try {
    const mimeType = ['video/webm;codecs=vp8','video/webm','video/mp4'].find(t => MediaRecorder.isTypeSupported(t));
    if (!mimeType) throw new Error('Trình duyệt chưa hỗ trợ ghi MP4 hoặc WebM.');
    recorder = new MediaRecorder(stream, {mimeType});
    recorder.ondataavailable = e => { if (e.data.size) chunks.push(e.data); };
    recorder.onstop = () => {
      if (token !== generation) return;
      const blob = new Blob(chunks, {type:mimeType});
      if (blob.size) loadClip(blob, 'Đã quay xong. Xem lại clip rồi bấm nhận diện.');
      else { selectSource('webcam'); ui.info.textContent = 'Clip trống. Hãy mở camera và quay lại.'; }
    };
    recorder.onerror = () => { if (token === generation) { selectSource('webcam'); ui.info.textContent = 'Ghi hình thất bại. Hãy mở camera và quay lại.'; } };
    recorder.start();
    ui.info.textContent = '● Đang quay';
  } catch (e) { release(); ui.info.textContent = e.message; }
  sync();
};
ui.stop.onclick = () => { if (recorder?.state === 'recording') recorder.stop(); };
ui.download.onclick = () => {
  if (!clip || !preview) return;
  const ext = clip.type.includes('mp4') ? 'mp4' : 'webm';
  const stamp = new Date().toISOString().replace(/[:.]/g, '-').slice(0, 19);
  const link = document.createElement('a');
  link.href = preview;
  link.download = `vsl-webcam-${stamp}.${ext}`;
  document.body.append(link);
  link.click();
  link.remove();
};
ui.mode.onchange = () => { cancelPrediction(); sync(); };
let checkVersion = 0;
ui.url.oninput = () => { checkVersion++; cancelPrediction(); sync(); ui.connection.textContent = ''; };
ui.health.onclick = async () => {
  const version = ++checkVersion;
  ui.connection.textContent = 'Đang kiểm tra…';
  try {
    const base = backend(ui.url.value);
    const signal = AbortSignal.timeout(20000);
    const [health, labels] = await Promise.all([request(base,'health',undefined,signal), request(base,'labels',undefined,signal)]);
    if (version !== checkVersion) return;
    if (health.status !== 'healthy' || !Array.isArray(labels.labels)) throw new Error('Phản hồi kiểm tra chưa hợp lệ.');
    ui.connection.textContent = 'Đã kết nối · ' + health.device + ' · ' + labels.labels.length + ' ký hiệu';
    ui.labels.textContent = labels.labels.join(' · ');
  } catch (e) { if (version === checkVersion) ui.connection.textContent = e.message; }
};
ui.submit.onclick = async () => {
  if (!clip || pending) return;
  const job = new AbortController();
  pending = job;
  sync();
  notice('Backend đang xử lý video…');
  const timer = setTimeout(() => job.abort(), 180000);
  try {
    const mode = ui.mode.value;
    const path = mode === 'single' ? 'recognize-clip' : 'decode-stream';
    const data = await request(backend(ui.url.value), path, clip, job.signal);
    if (pending === job) render(data, mode, ui.player);
  } catch (e) {
    if (pending === job) notice(job.signal.aborted ? 'Hết thời gian chờ. Hãy thử clip ngắn hơn.' : e.message, 'warn');
  } finally {
    clearTimeout(timer);
    if (pending === job) pending = null;
    sync();
  }
};
window.addEventListener('pagehide', release);
window.addEventListener('pageshow', sync);
notice(initial);
sync();
