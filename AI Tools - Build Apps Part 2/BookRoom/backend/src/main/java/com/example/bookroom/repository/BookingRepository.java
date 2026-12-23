package com.example.bookroom.repository;

import com.example.bookroom.model.Booking;
import org.springframework.dao.EmptyResultDataAccessException;
import org.springframework.jdbc.core.JdbcTemplate;
import org.springframework.jdbc.core.RowMapper;
import org.springframework.stereotype.Repository;

import java.sql.Date;
import java.sql.Timestamp;
import java.time.LocalDate;
import java.time.LocalDateTime;
import java.util.List;
import java.util.Optional;

@Repository
public class BookingRepository {

    private final JdbcTemplate jdbcTemplate;

    private final RowMapper<Booking> rowMapper = (rs, rowNum) -> {
        Date checkIn = rs.getDate("check_in_date");
        Date checkOut = rs.getDate("check_out_date");
        Timestamp created = rs.getTimestamp("created_at");

        LocalDate checkInDate = (checkIn != null) ? checkIn.toLocalDate() : null;
        LocalDate checkOutDate = (checkOut != null) ? checkOut.toLocalDate() : null;
        LocalDateTime createdAt = (created != null) ? created.toLocalDateTime() : null;

        return new Booking(
                rs.getLong("id"),
                rs.getString("guest_last_name"),
                rs.getString("guest_first_name"),
                rs.getString("guest_name"),
                rs.getString("phone_number"),
                checkInDate,
                checkOutDate,
                rs.getInt("guest_count"),
                createdAt
        );
    };

    public BookingRepository(JdbcTemplate jdbcTemplate) {
        this.jdbcTemplate = jdbcTemplate;
    }

    /**
     * 全宿泊予約を取得
     */
    public List<Booking> findAll() {
        String sql = "SELECT id, guest_last_name, guest_first_name, guest_name, phone_number, "
                   + "check_in_date, check_out_date, guest_count, created_at "
                   + "FROM bookroom_reservations ORDER BY check_in_date ASC, id DESC";
        return jdbcTemplate.query(sql, rowMapper);
    }

    /**
     * 指定日付範囲に重複する宿泊予約を取得
     * 宿泊対象日: [check_in_date, check_out_date)
     */
    public List<Booking> findOverlappingRange(LocalDate startDate, LocalDate endDate) {
        String sql = "SELECT id, guest_last_name, guest_first_name, guest_name, phone_number, "
                   + "check_in_date, check_out_date, guest_count, created_at "
                   + "FROM bookroom_reservations "
                   + "WHERE check_in_date <= ? AND check_out_date > ? "
                   + "ORDER BY check_in_date ASC, id ASC";
        return jdbcTemplate.query(sql, rowMapper, Date.valueOf(endDate), Date.valueOf(startDate));
    }

    /**
     * ID指定で宿泊予約を取得
     */
    public Optional<Booking> findById(Long id) {
        String sql = "SELECT id, guest_last_name, guest_first_name, guest_name, phone_number, "
                   + "check_in_date, check_out_date, guest_count, created_at "
                   + "FROM bookroom_reservations WHERE id = ?";
        try {
            Booking booking = jdbcTemplate.queryForObject(sql, rowMapper, id);
            return Optional.ofNullable(booking);
        } catch (EmptyResultDataAccessException e) {
            return Optional.empty();
        }
    }

    /**
     * 宿泊予約を新規登録 (Oracle Sequence採番)
     */
    public Booking insert(Booking booking) {
        String seqSql = "SELECT bookroom_reservations_seq.NEXTVAL FROM dual";
        Long newId = jdbcTemplate.queryForObject(seqSql, Long.class);

        String insertSql = "INSERT INTO bookroom_reservations "
                         + "(id, guest_last_name, guest_first_name, guest_name, phone_number, "
                         + "check_in_date, check_out_date, guest_count, created_at) "
                         + "VALUES (?, ?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)";

        jdbcTemplate.update(
                insertSql,
                newId,
                booking.getGuestLastName(),
                booking.getGuestFirstName(),
                booking.getGuestName(),
                booking.getPhoneNumber(),
                Date.valueOf(booking.getCheckInDate()),
                Date.valueOf(booking.getCheckOutDate()),
                booking.getGuestCount()
        );

        return findById(newId).orElseThrow();
    }

    /**
     * 宿泊予約を削除
     */
    public int deleteById(Long id) {
        String sql = "DELETE FROM bookroom_reservations WHERE id = ?";
        return jdbcTemplate.update(sql, id);
    }
}
