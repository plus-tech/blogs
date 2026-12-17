import { getConnection } from './oracle.js';
import { formatDateOnly, formatTimestamp } from './dateUtils.js';

function mapRowToBooking(row) {
  return {
    id: Number(row.ID),
    guestName: row.GUEST_NAME,
    phoneNumber: row.PHONE_NUMBER,
    checkInDate: formatDateOnly(row.CHECK_IN_DATE),
    checkOutDate: formatDateOnly(row.CHECK_OUT_DATE),
    guestCount: Number(row.GUEST_COUNT),
    createdAt: formatTimestamp(row.CREATED_AT),
  };
}

export const bookingRepository = {
  async findAll() {
    let conn;
    try {
      conn = await getConnection();
      const result = await conn.execute(
        `SELECT id, guest_name, phone_number, check_in_date, check_out_date, guest_count, created_at
         FROM bookroom_reservations
         ORDER BY check_in_date ASC, id DESC`
      );
      return result.rows.map(mapRowToBooking);
    } finally {
      if (conn) await conn.close();
    }
  },

  async findOverlappingRange(startDate, endDate) {
    let conn;
    try {
      conn = await getConnection();
      const result = await conn.execute(
        `SELECT id, guest_name, phone_number, check_in_date, check_out_date, guest_count, created_at
         FROM bookroom_reservations
         WHERE check_in_date <= TO_DATE(:endDate, 'YYYY-MM-DD')
           AND check_out_date > TO_DATE(:startDate, 'YYYY-MM-DD')
         ORDER BY check_in_date ASC, id ASC`,
        { startDate, endDate }
      );
      return result.rows.map(mapRowToBooking);
    } finally {
      if (conn) await conn.close();
    }
  },

  async findById(id) {
    let conn;
    try {
      conn = await getConnection();
      const result = await conn.execute(
        `SELECT id, guest_name, phone_number, check_in_date, check_out_date, guest_count, created_at
         FROM bookroom_reservations
         WHERE id = :id`,
        { id }
      );
      if (result.rows.length === 0) {
        return null;
      }
      return mapRowToBooking(result.rows[0]);
    } finally {
      if (conn) await conn.close();
    }
  },

  async insert(booking) {
    let conn;
    try {
      conn = await getConnection();
      const seqResult = await conn.execute(
        `SELECT bookroom_reservations_seq.NEXTVAL AS ID FROM dual`
      );
      const newId = Number(seqResult.rows[0].ID);

      await conn.execute(
        `INSERT INTO bookroom_reservations
           (id, guest_name, phone_number, check_in_date, check_out_date, guest_count, created_at)
         VALUES
           (:id, :guestName, :phoneNumber, TO_DATE(:checkInDate, 'YYYY-MM-DD'), TO_DATE(:checkOutDate, 'YYYY-MM-DD'), :guestCount, CURRENT_TIMESTAMP)`,
        {
          id: newId,
          guestName: booking.guestName,
          phoneNumber: booking.phoneNumber,
          checkInDate: booking.checkInDate,
          checkOutDate: booking.checkOutDate,
          guestCount: booking.guestCount,
        },
        { autoCommit: true }
      );

      const saved = await conn.execute(
        `SELECT id, guest_name, phone_number, check_in_date, check_out_date, guest_count, created_at
         FROM bookroom_reservations
         WHERE id = :id`,
        { id: newId }
      );
      return mapRowToBooking(saved.rows[0]);
    } finally {
      if (conn) await conn.close();
    }
  },

  async deleteById(id) {
    let conn;
    try {
      conn = await getConnection();
      const result = await conn.execute(
        `DELETE FROM bookroom_reservations WHERE id = :id`,
        { id },
        { autoCommit: true }
      );
      return result.rowsAffected || 0;
    } finally {
      if (conn) await conn.close();
    }
  },
};
