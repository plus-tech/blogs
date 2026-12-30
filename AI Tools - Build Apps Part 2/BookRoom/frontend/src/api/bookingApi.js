const API_BASE = '/api';

async function handleResponse(res) {
  if (res.status === 204) {
    return null;
  }
  const text = await res.text();
  const data = text ? JSON.parse(text) : null;
  if (!res.ok) {
    const detail = data?.validationErrors
      ? Object.values(data.validationErrors).join(' / ')
      : data?.message;
    throw new Error(detail || `エラーが発生しました (${res.status})`);
  }
  return data;
}

export async function registerBooking(payload) {
  const res = await fetch(`${API_BASE}/bookings`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  return handleResponse(res);
}

export async function fetchDailySummary(startDate, endDate) {
  const params = new URLSearchParams();
  if (startDate) params.set('startDate', startDate);
  if (endDate) params.set('endDate', endDate);
  const query = params.toString() ? `?${params.toString()}` : '';
  const res = await fetch(`${API_BASE}/bookings/daily-summary${query}`);
  return handleResponse(res);
}

export async function fetchAllBookings() {
  const res = await fetch(`${API_BASE}/bookings`);
  return handleResponse(res);
}

export async function deleteBooking(id) {
  const res = await fetch(`${API_BASE}/bookings/${id}`, {
    method: 'DELETE',
  });
  return handleResponse(res);
}

export async function fetchSceneryImages() {
  const res = await fetch(`${API_BASE}/scenery/images`);
  return handleResponse(res);
}

export async function fetchCapacities(startDate, endDate) {
  const params = new URLSearchParams();
  if (startDate) params.set('startDate', startDate);
  if (endDate) params.set('endDate', endDate);
  const query = params.toString() ? `?${params.toString()}` : '';
  const res = await fetch(`${API_BASE}/capacities${query}`);
  return handleResponse(res);
}

export async function saveCapacity(payload) {
  const res = await fetch(`${API_BASE}/capacities`, {
    method: 'PUT',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  return handleResponse(res);
}

export async function resetCapacity(date) {
  const res = await fetch(`${API_BASE}/capacities/${date}`, {
    method: 'DELETE',
  });
  return handleResponse(res);
}
