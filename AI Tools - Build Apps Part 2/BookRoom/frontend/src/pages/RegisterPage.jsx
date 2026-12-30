import React, { useCallback, useEffect, useMemo, useState } from 'react';
import { fetchDailySummary, registerBooking } from '../api/bookingApi';

function toDateInputValue(date) {
  const y = date.getFullYear();
  const m = String(date.getMonth() + 1).padStart(2, '0');
  const d = String(date.getDate()).padStart(2, '0');
  return `${y}-${m}-${d}`;
}

function minusOneDayStr(dateStr) {
  const d = new Date(`${dateStr}T00:00:00`);
  d.setDate(d.getDate() - 1);
  return toDateInputValue(d);
}

export default function RegisterPage({ onNavigate }) {
  const today = useMemo(() => new Date(), []);
  const tomorrow = useMemo(() => {
    const d = new Date();
    d.setDate(d.getDate() + 1);
    return d;
  }, []);

  const [guestLastName, setGuestLastName] = useState('');
  const [guestFirstName, setGuestFirstName] = useState('');
  const [phoneNumber, setPhoneNumber] = useState('');
  const [checkInDate, setCheckInDate] = useState(toDateInputValue(today));
  const [checkOutDate, setCheckOutDate] = useState(toDateInputValue(tomorrow));
  const [guestCount, setGuestCount] = useState(1);

  const [periodSummary, setPeriodSummary] = useState([]);
  const [checkingCapacity, setCheckingCapacity] = useState(false);

  const [submitting, setSubmitting] = useState(false);
  const [errorMsg, setErrorMsg] = useState('');
  const [createdBooking, setCreatedBooking] = useState(null);

  const nights = useMemo(() => {
    if (!checkInDate || !checkOutDate) return 0;
    const start = new Date(`${checkInDate}T00:00:00`);
    const end = new Date(`${checkOutDate}T00:00:00`);
    const diff = Math.round((end - start) / (1000 * 60 * 60 * 24));
    return diff > 0 ? diff : 0;
  }, [checkInDate, checkOutDate]);

  const loadPeriodAvailability = useCallback(async (inDate, outDate, nightCount) => {
    if (nightCount <= 0 || nightCount > 90) {
      setPeriodSummary([]);
      return;
    }
    setCheckingCapacity(true);
    try {
      const lastNight = minusOneDayStr(outDate);
      const data = await fetchDailySummary(inDate, lastNight);
      setPeriodSummary(data || []);
    } catch {
      setPeriodSummary([]);
    } finally {
      setCheckingCapacity(false);
    }
  }, []);

  useEffect(() => {
    loadPeriodAvailability(checkInDate, checkOutDate, nights);
  }, [checkInDate, checkOutDate, nights, loadPeriodAvailability]);

  const blockedDays = useMemo(() => {
    const reqCount = Number(guestCount) || 1;
    return periodSummary.filter((day) => day.guestCount + reqCount > day.maxGuests);
  }, [periodSummary, guestCount]);

  const minRemaining = useMemo(() => {
    if (periodSummary.length === 0) return null;
    return periodSummary.reduce((min, day) => Math.min(min, day.remainingGuests), Infinity);
  }, [periodSummary]);

  const handleSubmit = async (e) => {
    e.preventDefault();
    setErrorMsg('');
    setCreatedBooking(null);

    if (!guestLastName.trim()) {
      setErrorMsg('姓を入力してください。');
      return;
    }
    if (!guestFirstName.trim()) {
      setErrorMsg('名を入力してください。');
      return;
    }
    if (!phoneNumber.trim()) {
      setErrorMsg('電話番号を入力してください。');
      return;
    }
    if (nights <= 0) {
      setErrorMsg('チェックアウト日はチェックイン日より後の日付を指定してください。');
      return;
    }

    setSubmitting(true);
    try {
      const saved = await registerBooking({
        guestLastName: guestLastName.trim(),
        guestFirstName: guestFirstName.trim(),
        phoneNumber: phoneNumber.trim(),
        checkInDate,
        checkOutDate,
        guestCount: Number(guestCount) || 1,
      });
      setCreatedBooking(saved);
      setGuestLastName('');
      setGuestFirstName('');
      setPhoneNumber('');
      setGuestCount(1);
      await loadPeriodAvailability(checkInDate, checkOutDate, nights);
    } catch (err) {
      setErrorMsg(err.message || '登録に失敗しました。');
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <section className="page-section">
      <div className="page-header">
        <h1>宿泊登録</h1>
        <p className="page-subtitle">宿泊客の姓・名、電話番号、宿泊期間を入力して予約を登録します。</p>
      </div>

      <div className="card form-card">
        {errorMsg && (
          <div className="alert alert-error" role="alert">
            {errorMsg}
          </div>
        )}

        {createdBooking && (
          <div className="alert alert-success" role="status">
            <div>
              <strong>宿泊予約を登録しました</strong>（予約ID: {createdBooking.id} / {createdBooking.guestName} 様・{createdBooking.nights}泊・{createdBooking.guestCount}名）
            </div>
            <button
              type="button"
              className="link-btn"
              onClick={() => onNavigate('status', '/status')}
            >
              宿泊状況照会で確認する →
            </button>
          </div>
        )}

        <form onSubmit={handleSubmit} className="booking-form" noValidate>
          <div className="form-row">
            <div className="form-group">
              <label htmlFor="guestLastName">
                姓 <span className="required">*</span>
              </label>
              <input
                id="guestLastName"
                type="text"
                value={guestLastName}
                onChange={(e) => setGuestLastName(e.target.value)}
                placeholder="例: 山田"
                maxLength={50}
                required
              />
            </div>

            <div className="form-group">
              <label htmlFor="guestFirstName">
                名 <span className="required">*</span>
              </label>
              <input
                id="guestFirstName"
                type="text"
                value={guestFirstName}
                onChange={(e) => setGuestFirstName(e.target.value)}
                placeholder="例: 太郎"
                maxLength={50}
                required
              />
            </div>
          </div>

          <div className="form-group">
            <label htmlFor="phoneNumber">
              電話番号 <span className="required">*</span>
            </label>
            <input
              id="phoneNumber"
              type="tel"
              value={phoneNumber}
              onChange={(e) => setPhoneNumber(e.target.value)}
              placeholder="例: 090-1234-5678"
              maxLength={30}
              required
            />
          </div>

          <div className="form-row">
            <div className="form-group">
              <label htmlFor="checkInDate">
                宿泊開始日（チェックイン） <span className="required">*</span>
              </label>
              <input
                id="checkInDate"
                type="date"
                value={checkInDate}
                onChange={(e) => setCheckInDate(e.target.value)}
                required
              />
            </div>

            <div className="form-group">
              <label htmlFor="checkOutDate">
                宿泊終了日（チェックアウト） <span className="required">*</span>
              </label>
              <input
                id="checkOutDate"
                type="date"
                value={checkOutDate}
                min={checkInDate}
                onChange={(e) => setCheckOutDate(e.target.value)}
                required
              />
            </div>
          </div>

          <div className="form-row">
            <div className="form-group">
              <label htmlFor="guestCount">
                宿泊人数 <span className="required">*</span>
              </label>
              <input
                id="guestCount"
                type="number"
                min={1}
                max={50}
                value={guestCount}
                onChange={(e) => setGuestCount(e.target.value)}
                required
              />
            </div>

            <div className="form-group nights-box">
              <span className="nights-label">宿泊日数</span>
              <span className="nights-value">
                {nights > 0 ? `${nights} 泊` : '期間を確認してください'}
              </span>
            </div>
          </div>

          {nights > 0 && !checkingCapacity && periodSummary.length > 0 && (
            <div className={`availability-box ${blockedDays.length > 0 ? 'blocked' : 'ok'}`}>
              {blockedDays.length > 0 ? (
                <div>
                  <strong>定員上限のため予約できません：</strong>
                  {blockedDays.map((d) => (
                    <div key={d.date}>
                      {d.date}（予約済: {d.guestCount}名 / 上限: {d.maxGuests}名 / 残り枠: {d.remainingGuests}名）
                    </div>
                  ))}
                </div>
              ) : (
                <span>
                  選択期間はご予約可能です（期間内の最小残り枠: <strong>{minRemaining}名</strong>）
                </span>
              )}
            </div>
          )}

          <div className="form-actions">
            <button
              type="submit"
              className="btn btn-primary"
              disabled={submitting || blockedDays.length > 0}
            >
              {submitting ? '登録中...' : blockedDays.length > 0 ? '上限に達しています' : '宿泊を登録する'}
            </button>
          </div>
        </form>
      </div>
    </section>
  );
}
