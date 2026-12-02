export function backend(value) {
  const url = new URL(value);
  if (!['http:', 'https:'].includes(url.protocol)) throw new Error('Nhập địa chỉ HTTP hoặc HTTPS hợp lệ.');
  return url.origin;
}

export async function request(base, path, body, signal, isJson = false) {
  const headers = {};
  if (body && isJson) headers['Content-Type'] = 'application/json';
  else if (body) headers['Content-Type'] = body.type || 'application/octet-stream';

  let response;
  try {
    response = await fetch(base + '/api/v1/' + path, {
      method: body ? 'POST' : 'GET',
      body: body && isJson ? JSON.stringify(body) : body,
      signal,
      headers,
    });
  } catch (error) {
    if (signal?.aborted) throw error;
    throw new Error('Không kết nối được backend tại ' + base);
  }
  const data = await response.json().catch(() => {
    throw new Error('Backend trả dữ liệu không đúng định dạng JSON.');
  });
  if (!response.ok || data?.status === 'error') {
    throw new Error(data?.message || 'Lỗi HTTP ' + response.status);
  }
  return data;
}
