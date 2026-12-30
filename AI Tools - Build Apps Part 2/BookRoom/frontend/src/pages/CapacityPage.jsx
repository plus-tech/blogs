import React, { useCallback, useEffect, useMemo, useState } from 'react';
import { fetchCapacities, resetCapacity, saveCapacity } from '../api/bookingApi';

function toDateStr(date) {
  const y = date.getFullYear();
  const m = String(date.getMonth() + 1).padStart(2, '0');
  const d = String(date.getDate()).padStart(2, '0');
  return `${y}-${m}-${d}`;
}

function addDays(date, days) {
  const copy = new Date(date);
  copy.setDate(copy.getDate() + days);
  return copy;
}

const WEEKDAYS = ['日', '月', '火', '水', '木', '金', '土'];

function formatDateWithWeekday(dateStr) {
  const d = new Date(`${dateStr}T00:00:00`);
  return `${dateStr} (${WEEKDAYS[d.getDay()]})`;
}

export default function CapacityPage() {
  const today = useMemo(() => new Date(), []);
  const [viewStart, setViewStart] = useState(toDateStr(today));
  const [viewEnd, setViewEnd] = useState(toDateStr(addDays(today, 13)));

  const [formStart, setFormStart] = useState(toDateStr(today));
  const [formEnd, setFormEnd] = useState(toDateStr(today));
  const [formMaxGuests, setFormMaxGuests] = useState('10');

  const [defaultMaxGuests, setDefaultMaxGuests] = useState(10);
  const [capacities, setCapacities] = useState([]);
  const [rowEdits, setRowEdits] = useState({});
  const [loading, setLoading] = useState(false);
  const [saving, setSaving] = useState(false);
  const [errorMsg, setErrorMsg] = useState('');
  const [successMsg, setSuccessMsg] = useState('');

  const loadCapacities = useCallback(async (start, end) => {
    setLoading(true);
    setErrorMsg('');
    try {
      const data = await fetchCapacities(start, end);
      setDefaultMaxGuests(data.defaultMaxGuests ?? 10);
      const list = data.capacities || [];
      setCapacities(list);
      const edits = {};
      list.forEach((item) => {
        edits[item.date] = String(item.maxGuests);
      });
      setRowEdits(edits);
    } catch (err) {
      setErrorMsg(err.message || '定員設定の取得に失敗しました。');
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    loadCapacities(viewStart, viewEnd);
  }, [loadCapacities, viewStart, viewEnd]);

  const handleBulkSubmit = async (e) => {
    e.preventDefault();
    setErrorMsg('');
    setSuccessMsg('');

    const maxVal = Number(formMaxGuests);
    if (!Number.isInteger(maxVal) || maxVal < 0 || maxVal > 999) {
      setErrorMsg('宿泊上限人数は 0〜999 の整数で入力してください。');
      return;
    }

    setSaving(true);
    try {
      await saveCapacity({
        startDate: formStart,
        endDate: formEnd || formStart,
        maxGuests: maxVal,
      });
      const rangeLabel = formEnd && formEnd !== formStart ? `${formStart} 〜 ${formEnd}` : formStart;
      setSuccessMsg(`${rangeLabel} の宿泊上限人数を ${maxVal}名 に設定しました。`);
      await loadCapacities(viewStart, viewEnd);
    } catch (err) {
      setErrorMsg(err.message || '定員設定の保存に失敗しました。');
    } finally {
      setSaving(false);
    }
  };

  const handleRowSave = async (dateStr) => {
    setErrorMsg('');
    setSuccessMsg('');
    const val = Number(rowEdits[dateStr]);
    if (!Number.isInteger(val) || val < 0 || val > 999) {
      setErrorMsg(`${dateStr} の上限人数は 0〜999 の整数で入力してください。`);
      return;
    }
    try {
      await saveCapacity({ startDate: dateStr, endDate: dateStr, maxGuests: val });
      setSuccessMsg(`${dateStr} の宿泊上限人数を ${val}名 に更新しました。`);
      await loadCapacities(viewStart, viewEnd);
    } catch (err) {
      setErrorMsg(err.message || '更新に失敗しました。');
    }
  };

  const handleRowReset = async (dateStr) => {
    setErrorMsg('');
    setSuccessMsg('');
    try {
      await resetCapacity(dateStr);
      setSuccessMsg(`${dateStr} の設定を基本定員（${defaultMaxGuests}名）に戻しました。`);
      await loadCapacities(viewStart, viewEnd);
    } catch (err) {
      setErrorMsg(err.message || 'リセットに失敗しました。');
    }
  };

  const applyPreset = (days) => {
    setViewStart(toDateStr(today));
    setViewEnd(toDateStr(addDays(today, days - 1)));
  };

  return (
    <section className="page-section">
      <div className="page-header">
        <h1>宿泊人数制限（定員設定）</h1>
        <p className="page-subtitle">
          日付ごとに宿泊可能な上限人数を設定できます（未設定日の基本定員: <strong>{defaultMaxGuests}名</strong>）。
        </p>
      </div>

      <div className="card form-card capacity-form-card">
        <h2>日付・期間指定で上限を設定</h2>
        {errorMsg && (
          <div className="alert alert-error" role="alert">
            {errorMsg}
          </div>
        )}
        {successMsg && (
          <div className="alert alert-success" role="status">
            {successMsg}
          </div>
        )}

        <form onSubmit={handleBulkSubmit} className="capacity-form">
          <div className="form-row">
            <div className="form-group">
              <label htmlFor="capStartDate">開始日</label>
              <input
                id="capStartDate"
                type="date"
                value={formStart}
                onChange={(e) => {
                  setFormStart(e.target.value);
                  if (formEnd < e.target.value) setFormEnd(e.target.value);
                }}
                required
              />
            </div>

            <div className="form-group">
              <label htmlFor="capEndDate">終了日（単日は開始日と同じ）</label>
              <input
                id="capEndDate"
                type="date"
                value={formEnd}
                min={formStart}
                onChange={(e) => setFormEnd(e.target.value)}
              />
            </div>
          </div>

          <div className="form-row capacity-submit-row">
            <div className="form-group">
              <label htmlFor="capMaxGuests">宿泊上限人数（0 = 受入停止）</label>
              <input
                id="capMaxGuests"
                type="number"
                min={0}
                max={999}
                value={formMaxGuests}
                onChange={(e) => setFormMaxGuests(e.target.value)}
                required
              />
            </div>
            <div className="form-group capacity-btn-wrap">
              <button type="submit" className="btn btn-primary" disabled={saving}>
                {saving ? '保存中...' : '上限人数を設定する'}
              </button>
            </div>
          </div>
        </form>
      </div>

      <div className="card filter-card">
        <div className="filter-row">
          <div className="filter-dates">
            <div className="filter-field">
              <label htmlFor="viewStart">表示開始日</label>
              <input
                id="viewStart"
                type="date"
                value={viewStart}
                onChange={(e) => setViewStart(e.target.value)}
              />
            </div>
            <span className="date-sep">〜</span>
            <div className="filter-field">
              <label htmlFor="viewEnd">表示終了日</label>
              <input
                id="viewEnd"
                type="date"
                value={viewEnd}
                min={viewStart}
                onChange={(e) => setViewEnd(e.target.value)}
              />
            </div>
          </div>

          <div className="preset-buttons">
            <button type="button" className="btn btn-sm" onClick={() => applyPreset(7)}>
              7日間
            </button>
            <button type="button" className="btn btn-sm" onClick={() => applyPreset(14)}>
              14日間
            </button>
            <button type="button" className="btn btn-sm" onClick={() => applyPreset(30)}>
              30日間
            </button>
          </div>
        </div>
      </div>

      {loading ? (
        <div className="card loading-box">読み込み中...</div>
      ) : (
        <div className="card table-card">
          <div className="table-wrap">
            <table className="capacity-table">
              <thead>
                <tr>
                  <th>日付</th>
                  <th>予約済人数</th>
                  <th>上限人数</th>
                  <th>残枠</th>
                  <th>区分</th>
                  <th>操作</th>
                </tr>
              </thead>
              <tbody>
                {capacities.map((item) => {
                  const overCapacity = item.bookedGuests > item.maxGuests;
                  return (
                    <tr key={item.date} className={item.full ? 'row-full' : ''}>
                      <td className="cap-date-cell">{formatDateWithWeekday(item.date)}</td>
                      <td>{item.bookedGuests} 名</td>
                      <td>
                        <input
                          type="number"
                          className="cap-inline-input"
                          min={0}
                          max={999}
                          aria-label={`${item.date} の上限人数`}
                          value={rowEdits[item.date] ?? String(item.maxGuests)}
                          onChange={(e) =>
                            setRowEdits((prev) => ({ ...prev, [item.date]: e.target.value }))
                          }
                        />
                        <span className="unit-label">名</span>
                      </td>
                      <td>
                        {item.maxGuests === 0 ? (
                          <span className="status-pill closed">受入停止</span>
                        ) : overCapacity ? (
                          <span className="status-pill full">上限超過</span>
                        ) : item.full ? (
                          <span className="status-pill full">満室 (0名)</span>
                        ) : (
                          <span className="status-pill open">残り {item.remainingGuests}名</span>
                        )}
                      </td>
                      <td>
                        <span className={`kind-badge ${item.customLimit ? 'custom' : ''}`}>
                          {item.customLimit ? '個別設定' : '基本'}
                        </span>
                      </td>
                      <td>
                        <div className="cap-row-actions">
                          <button
                            type="button"
                            className="btn btn-sm btn-save-inline"
                            onClick={() => handleRowSave(item.date)}
                          >
                            保存
                          </button>
                          {item.customLimit && (
                            <button
                              type="button"
                              className="btn-delete"
                              onClick={() => handleRowReset(item.date)}
                            >
                              基本に戻す
                            </button>
                          )}
                        </div>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </section>
  );
}
