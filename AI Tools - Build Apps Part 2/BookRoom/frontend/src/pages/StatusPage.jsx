import React, { useCallback, useEffect, useMemo, useState } from 'react';
import { deleteBooking, fetchDailySummary } from '../api/bookingApi';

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

export default function StatusPage() {
  const today = useMemo(() => new Date(), []);
  const [startDate, setStartDate] = useState(toDateStr(today));
  const [endDate, setEndDate] = useState(toDateStr(addDays(today, 13)));

  const [dailyList, setDailyList] = useState([]);
  const [expandedDate, setExpandedDate] = useState(null);
  const [loading, setLoading] = useState(false);
  const [errorMsg, setErrorMsg] = useState('');

  const loadSummary = useCallback(async (start, end) => {
    setLoading(true);
    setErrorMsg('');
    try {
      const data = await fetchDailySummary(start, end);
      setDailyList(data || []);
    } catch (err) {
      setErrorMsg(err.message || '宿泊状況の取得に失敗しました。');
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    loadSummary(startDate, endDate);
  }, [loadSummary, startDate, endDate]);

  const applyPreset = (days) => {
    const start = toDateStr(today);
    const end = toDateStr(addDays(today, days - 1));
    setStartDate(start);
    setEndDate(end);
  };

  const applyCurrentMonth = () => {
    const firstDay = new Date(today.getFullYear(), today.getMonth(), 1);
    const lastDay = new Date(today.getFullYear(), today.getMonth() + 1, 0);
    setStartDate(toDateStr(firstDay));
    setEndDate(toDateStr(lastDay));
  };

  const handleDelete = async (id, guestName) => {
    if (!window.confirm(`${guestName} 様の宿泊予約を削除しますか？`)) {
      return;
    }
    try {
      await deleteBooking(id);
      await loadSummary(startDate, endDate);
    } catch (err) {
      setErrorMsg(err.message || '削除に失敗しました。');
    }
  };

  const maxCapacityInPeriod = useMemo(() => {
    return dailyList.reduce((max, item) => Math.max(max, item.maxGuests || 0), 0);
  }, [dailyList]);

  const totalPersonNights = useMemo(() => {
    return dailyList.reduce((sum, item) => sum + item.guestCount, 0);
  }, [dailyList]);

  return (
    <section className="page-section">
      <div className="page-header">
        <h1>宿泊状況照会</h1>
        <p className="page-subtitle">日付ごとの宿泊客の人数と予約詳細を確認できます。</p>
      </div>

      <div className="card filter-card">
        <div className="filter-row">
          <div className="filter-dates">
            <div className="filter-field">
              <label htmlFor="startDate">開始日</label>
              <input
                id="startDate"
                type="date"
                value={startDate}
                onChange={(e) => setStartDate(e.target.value)}
              />
            </div>
            <span className="date-sep">〜</span>
            <div className="filter-field">
              <label htmlFor="endDate">終了日</label>
              <input
                id="endDate"
                type="date"
                value={endDate}
                min={startDate}
                onChange={(e) => setEndDate(e.target.value)}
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
            <button type="button" className="btn btn-sm" onClick={applyCurrentMonth}>
              今月
            </button>
          </div>
        </div>

        <div className="summary-meta">
          <span>表示日数: <strong>{dailyList.length}日</strong></span>
          <span>延べ宿泊人数: <strong>{totalPersonNights}名</strong></span>
        </div>
      </div>

      {errorMsg && (
        <div className="alert alert-error" role="alert">
          {errorMsg}
        </div>
      )}

      {loading ? (
        <div className="card loading-box">読み込み中...</div>
      ) : dailyList.length === 0 ? (
        <div className="card empty-box">表示対象の日付がありません。</div>
      ) : (
        <div className="daily-list">
          {dailyList.map((day) => {
            const isExpanded = expandedDate === day.date;
            const denom = day.maxGuests > 0 ? day.maxGuests : maxCapacityInPeriod;
            const barWidth = denom > 0 ? Math.min(100, Math.round((day.guestCount / denom) * 100)) : 0;
            const d = new Date(`${day.date}T00:00:00`);
            const isWeekend = d.getDay() === 0 || d.getDay() === 6;

            return (
              <div key={day.date} className={`card day-card ${day.guestCount > 0 ? 'has-guests' : ''} ${day.full ? 'is-full' : ''}`}>
                <button
                  type="button"
                  className="day-summary-btn"
                  onClick={() => setExpandedDate(isExpanded ? null : day.date)}
                  aria-expanded={isExpanded}
                >
                  <div className="day-date-col">
                    <span className={`day-date ${isWeekend ? 'weekend' : ''}`}>
                      {formatDateWithWeekday(day.date)}
                    </span>
                  </div>

                  <div className="day-bar-col" aria-hidden="true">
                    <div className="occupancy-track">
                      <div
                        className={`occupancy-fill ${day.full ? 'full' : ''}`}
                        style={{ width: `${barWidth}%` }}
                      />
                    </div>
                  </div>

                  <div className="day-count-col">
                    <span className={`guest-badge ${day.full ? 'full' : day.guestCount > 0 ? 'active' : ''}`}>
                      {day.guestCount} / {day.maxGuests} 名
                    </span>
                    {day.maxGuests === 0 ? (
                      <span className="status-pill closed">停止</span>
                    ) : day.full ? (
                      <span className="status-pill full">満室</span>
                    ) : null}
                    <span className="expand-hint">
                      {day.guests.length > 0 ? (isExpanded ? '▲' : '▼') : ''}
                    </span>
                  </div>
                </button>

                {isExpanded && (
                  <div className="day-detail">
                    {day.guests.length === 0 ? (
                      <p className="no-guests">この日の宿泊予定はありません。</p>
                    ) : (
                      <div className="table-wrap">
                        <table className="guest-table">
                          <thead>
                            <tr>
                              <th>宿泊客氏名</th>
                              <th>電話番号</th>
                              <th>宿泊期間</th>
                              <th>人数</th>
                              <th>操作</th>
                            </tr>
                          </thead>
                          <tbody>
                            {day.guests.map((g) => (
                              <tr key={g.id}>
                                <td>{g.guestName}</td>
                                <td>{g.phoneNumber}</td>
                                <td>{g.checkInDate} 〜 {g.checkOutDate} ({g.nights}泊)</td>
                                <td>{g.guestCount}名</td>
                                <td>
                                  <button
                                    type="button"
                                    className="btn-delete"
                                    onClick={() => handleDelete(g.id, g.guestName)}
                                  >
                                    削除
                                  </button>
                                </td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    )}
                  </div>
                )}
              </div>
            );
          })}
        </div>
      )}
    </section>
  );
}
