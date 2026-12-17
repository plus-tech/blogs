import { BadRequestError, NotFoundError } from './errors.js';
import { addDays, diffDays, isValidDateStr, todayDateStr } from './dateUtils.js';

const DEFAULT_RANGE_DAYS = 14;
const MAX_RANGE_DAYS = 90;
const PHONE_REGEX = /^[0-9+\-()\s]{6,30}$/;

function toBookingResponse(booking) {
  return {
    id: booking.id,
    guestName: booking.guestName,
    phoneNumber: booking.phoneNumber,
    checkInDate: booking.checkInDate,
    checkOutDate: booking.checkOutDate,
    guestCount: booking.guestCount,
    nights: diffDays(booking.checkInDate, booking.checkOutDate),
    createdAt: booking.createdAt,
  };
}

function validateBookingRequest(body) {
  const errors = {};
  const payload = body && typeof body === 'object' ? body : {};

  const guestName = typeof payload.guestName === 'string' ? payload.guestName.trim() : '';
  if (!guestName) {
    errors.guestName = '宿泊客氏名を入力してください';
  } else if (guestName.length > 100) {
    errors.guestName = '宿泊客氏名は100文字以内で入力してください';
  }

  const phoneNumber = typeof payload.phoneNumber === 'string' ? payload.phoneNumber.trim() : '';
  if (!phoneNumber) {
    errors.phoneNumber = '電話番号を入力してください';
  } else if (phoneNumber.length > 30) {
    errors.phoneNumber = '電話番号は30文字以内で入力してください';
  } else if (!PHONE_REGEX.test(phoneNumber)) {
    errors.phoneNumber = '有効な電話番号を入力してください（例: 090-1234-5678）';
  }

  if (!isValidDateStr(payload.checkInDate)) {
    errors.checkInDate = 'チェックイン日を入力してください';
  }
  if (!isValidDateStr(payload.checkOutDate)) {
    errors.checkOutDate = 'チェックアウト日を入力してください';
  }

  let guestCount = 1;
  if (payload.guestCount !== undefined && payload.guestCount !== null && payload.guestCount !== '') {
    guestCount = Number(payload.guestCount);
    if (!Number.isInteger(guestCount) || guestCount < 1) {
      errors.guestCount = '宿泊人数は1名以上を指定してください';
    } else if (guestCount > 50) {
      errors.guestCount = '宿泊人数は50名以内で指定してください';
    }
  }

  if (Object.keys(errors).length > 0) {
    throw new BadRequestError('入力内容に誤りがあります', errors);
  }

  if (payload.checkOutDate <= payload.checkInDate) {
    throw new BadRequestError('チェックアウト日はチェックイン日より後の日付を指定してください');
  }

  return {
    guestName,
    phoneNumber,
    checkInDate: payload.checkInDate,
    checkOutDate: payload.checkOutDate,
    guestCount,
  };
}

export function createBookingService(repo) {
  return {
    async registerBooking(body) {
      const validated = validateBookingRequest(body);
      const saved = await repo.insert(validated);
      return toBookingResponse(saved);
    },

    async getAllBookings() {
      const bookings = await repo.findAll();
      return bookings.map(toBookingResponse);
    },

    async getDailyGuestSummary(startDateParam, endDateParam) {
      if (startDateParam !== undefined && startDateParam !== null && startDateParam !== '' && !isValidDateStr(startDateParam)) {
        throw new BadRequestError('startDate は YYYY-MM-DD 形式で指定してください');
      }
      if (endDateParam !== undefined && endDateParam !== null && endDateParam !== '' && !isValidDateStr(endDateParam)) {
        throw new BadRequestError('endDate は YYYY-MM-DD 形式で指定してください');
      }

      const start = startDateParam || todayDateStr();
      const end = endDateParam || addDays(start, DEFAULT_RANGE_DAYS - 1);

      const rangeDays = diffDays(start, end);
      if (rangeDays < 0) {
        throw new BadRequestError('終了日は開始日以降の日付を指定してください');
      }
      if (rangeDays > MAX_RANGE_DAYS) {
        throw new BadRequestError('照会期間は最大90日間まで指定できます');
      }

      const overlapping = await repo.findOverlappingRange(start, end);
      const result = [];

      for (let i = 0; i <= rangeDays; i += 1) {
        const targetDate = addDays(start, i);
        const stayingGuests = overlapping
          .filter((b) => targetDate >= b.checkInDate && targetDate < b.checkOutDate)
          .map(toBookingResponse);

        const totalGuests = stayingGuests.reduce((sum, item) => sum + item.guestCount, 0);

        result.push({
          date: targetDate,
          guestCount: totalGuests,
          bookingCount: stayingGuests.length,
          guests: stayingGuests,
        });
      }

      return result;
    },

    async deleteBooking(idParam) {
      const id = Number(idParam);
      if (!Number.isInteger(id) || id <= 0) {
        throw new BadRequestError('有効な予約IDを指定してください');
      }

      const existing = await repo.findById(id);
      if (!existing) {
        throw new NotFoundError(`ID [${id}] の宿泊予約が見つかりません`);
      }

      await repo.deleteById(id);
    },
  };
}
