package com.example.bookroom.repository;

import com.example.bookroom.model.DailyCapacity;
import org.springframework.jdbc.core.JdbcTemplate;
import org.springframework.jdbc.core.RowMapper;
import org.springframework.stereotype.Repository;

import java.sql.Date;
import java.sql.Timestamp;
import java.time.LocalDate;
import java.time.LocalDateTime;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

@Repository
public class DailyCapacityRepository {

    private final JdbcTemplate jdbcTemplate;

    private final RowMapper<DailyCapacity> rowMapper = (rs, rowNum) -> {
        Date dt = rs.getDate("target_date");
        Timestamp updated = rs.getTimestamp("updated_at");
        LocalDate targetDate = (dt != null) ? dt.toLocalDate() : null;
        LocalDateTime updatedAt = (updated != null) ? updated.toLocalDateTime() : null;
        return new DailyCapacity(targetDate, rs.getInt("max_guests"), updatedAt);
    };

    public DailyCapacityRepository(JdbcTemplate jdbcTemplate) {
        this.jdbcTemplate = jdbcTemplate;
    }

    /**
     * 指定期間内の個別定員設定を取得
     */
    public Map<LocalDate, Integer> findLimitsByDateRange(LocalDate startDate, LocalDate endDate) {
        String sql = "SELECT target_date, max_guests, updated_at "
                   + "FROM bookroom_daily_capacity "
                   + "WHERE target_date >= ? AND target_date <= ? "
                   + "ORDER BY target_date ASC";
        List<DailyCapacity> rows = jdbcTemplate.query(
                sql, rowMapper, Date.valueOf(startDate), Date.valueOf(endDate)
        );
        Map<LocalDate, Integer> result = new LinkedHashMap<>();
        for (DailyCapacity row : rows) {
            result.put(row.getTargetDate(), row.getMaxGuests());
        }
        return result;
    }

    /**
     * 対象日の定員を登録・更新 (Oracle MERGE)
     */
    public void upsert(LocalDate targetDate, int maxGuests) {
        String sql = "MERGE INTO bookroom_daily_capacity dst "
                   + "USING (SELECT ? AS target_date, ? AS max_guests FROM dual) src "
                   + "ON (dst.target_date = src.target_date) "
                   + "WHEN MATCHED THEN "
                   + "  UPDATE SET dst.max_guests = src.max_guests, dst.updated_at = CURRENT_TIMESTAMP "
                   + "WHEN NOT MATCHED THEN "
                   + "  INSERT (target_date, max_guests, updated_at) "
                   + "  VALUES (src.target_date, src.max_guests, CURRENT_TIMESTAMP)";
        jdbcTemplate.update(sql, Date.valueOf(targetDate), maxGuests);
    }

    /**
     * 対象日の個別定員設定を削除（デフォルトへ戻す）
     */
    public int deleteByDate(LocalDate targetDate) {
        String sql = "DELETE FROM bookroom_daily_capacity WHERE target_date = ?";
        return jdbcTemplate.update(sql, Date.valueOf(targetDate));
    }
}
