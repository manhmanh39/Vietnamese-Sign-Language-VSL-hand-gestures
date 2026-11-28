const output = document.querySelector('#output');
function add(tag, value, style = '') {
  const item = document.createElement(tag);
  item.textContent = value;
  item.className = style;
  output.append(item);
  return item;
}
export function notice(message, style = 'muted') {
  output.replaceChildren();
  add('p', message, style);
}
export function render(data, mode, player) {
  output.replaceChildren();
  if (mode === 'sequence' && data.status === 'success' && Array.isArray(data.gloss_sequence)) {
    if (!data.gloss_sequence.length) return notice('Chưa tìm thấy ký hiệu trong video. Hãy thử clip khác.');
    add('h3', 'Câu tiếng Việt gợi ý');
    add('p', data.vietnamese_translation || 'Chưa có bản dịch.', 'answer');
    add('h3', 'Chuỗi ký hiệu');
    add('p', data.gloss_sequence.join(' → '));
    for (const s of data.segments || []) {
      if (!Number.isFinite(s.start_sec) || !Number.isFinite(s.end_sec)) continue;
      const b = add('button', s.start_sec.toFixed(1) + '–' + s.end_sec.toFixed(1) + ' giây · ' + s.gloss);
      b.onclick = () => { player.currentTime = s.start_sec; player.play().catch(() => {}); };
    }
    return;
  }
  if (mode !== 'single' || !['recognized','uncertain'].includes(data.status) || !Array.isArray(data.top3))
    throw new Error('Phản hồi không khớp với chế độ đã chọn.');
  const uncertain = data.status === 'uncertain';
  if (uncertain) add('p', 'Chưa nhận diện chắc chắn. Hãy thử quay lại với hai tay trong khung hình.', 'warn');
  add('h3', uncertain ? 'Ký hiệu gợi ý' : 'Ký hiệu nhận diện');
  add('p', data.gloss, 'answer');
  if (!uncertain && data.vietnamese) add('p', data.vietnamese);
  add('h3', 'Ba dự đoán của mô hình');
  const list = add('ol', '');
  for (const item of data.top3) {
    const li = document.createElement('li');
    li.textContent = item.gloss + ' · ' + new Intl.NumberFormat('vi-VN',{style:'percent',maximumFractionDigits:2}).format(item.confidence);
    list.append(li);
  }
}
