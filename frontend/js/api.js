export function backend(value) {
  const url = new URL(value);
  if (!['http:', 'https:'].includes(url.protocol)) throw new Error('Nhập địa chỉ HTTP hoặc HTTPS của backend.');
  return url.origin;
}

export async function request(base, path, body, signal) {
  let response;
  try {
    response = await fetch(base + '/api/v1/' + path, {
      method: body ? 'POST' : 'GET', body, signal,
      headers: body ? {'Content-Type': body.type || 'application/octet-stream'} : {}
    });
  } catch (error) {
    if (signal?.aborted) throw error;
    throw new Error('Không kết nối được backend. Kiểm tra địa chỉ, cổng và quyền truy cập từ trình duyệt.');
  }
  const data = await response.json().catch(() => { throw new Error('Backend trả dữ liệu không đúng định dạng JSON.'); });
  if (!response.ok || data?.status === 'error') throw new Error(data?.message || 'Backend báo lỗi HTTP ' + response.status);
  return data;
}
