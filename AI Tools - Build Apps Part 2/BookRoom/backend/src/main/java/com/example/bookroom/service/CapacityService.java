package com.example.bookroom.service;

import com.example.bookroom.dto.DailyCapacityRequest;
import com.example.bookroom.dto.DailyCapacityResponse;
import com.example.bookroom.exception.BadRequestException;
import com.example.bookroom.model.Booking;
import com.example.bookroom.repository.BookingRepository;
import com.example.bookroom.repository.DailyCapacityRepository;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.stereotype.Service;
import org.springframework.transaction.annotation.Transactional;

import java.time.LocalDate;
import java.time.temporal.ChronoUnit;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;

@Service
@Transactional(readOnly = true)
public class CapacityService {

    private static final int DEFAULT_RANGE_DAYS = 14;
    private static final long MAX_RANGE_DAYS = 90;

    private final DailyCapacityRepository dailyCapacityRepository;
    private final BookingRepository bookingRepository;
    private final int defaultMaxGuests;

    public CapacityService(
            DailyCapacityRepository dailyCapacityRepository,
            BookingRepository bookingRepository,
            @Value("${bookroom.default-max-guests:10}") int defaultMaxGuests) {
        this.dailyCapacityRepository = dailyCapacityRepository;
        this.bookingRepository = bookingRepository;
        this.defaultMaxGuests = Math.max(0, defaultMaxGuests);
    }

    public int getDefaultMaxGuests() {
        return defaultMaxGuests;
    }

    public Map<LocalDate, Integer> getCustomLimitsMap(LocalDate startDate, LocalDate endDate) {
        return dailyCapacityRepository.findLimitsByDateRange(startDate, endDate);
    }

    /**
     * 指定期間の日別宿泊人数上限と現在の予約状況を取得
     */
    public List<DailyCapacityResponse> getDailyCapacities(LocalDate startDate, LocalDate endDate) {
        LocalDate start = (startDate != null) ? startDate : LocalDate.now();
        LocalDate end = (endDate != null) ? endDate : start.plusDays(DEFAULT_RANGE_DAYS - 1L);

        validateDateRange(start, end);

        Map<LocalDate, Integer> customLimits = dailyCapacityRepository.findLimitsByDateRange(start, end);
        List<Booking> overlapping = bookingRepository.findOverlappingRange(start, end);
        List<DailyCapacityResponse> result = new ArrayList<>();

        for (LocalDate date = start; !date.isAfter(end); date = date.plusDays(1)) {
            final LocalDate targetDate = date;
            int bookedGuests = overlapping.stream()
                    .filter(b -> !targetDate.isBefore(b.getCheckInDate()) && targetDate.isBefore(b.getCheckOutDate()))
                    .mapToInt(Booking::getGuestCount)
                    .sum();

            boolean isCustom = customLimits.containsKey(targetDate);
            int maxGuests = isCustom ? customLimits.get(targetDate) : defaultMaxGuests;

            result.add(new DailyCapacityResponse(
                    targetDate,
                    maxGuests,
                    defaultMaxGuests,
                    isCustom,
                    bookedGuests
            ));
        }

        return result;
    }

    /**
     * 指定日または期間の日別宿泊人数上限を設定
     */
    @Transactional
    public List<DailyCapacityResponse> setDailyCapacities(DailyCapacityRequest request) {
        LocalDate start = request.getStartDate();
        LocalDate end = (request.getEndDate() != null) ? request.getEndDate() : start;

        validateDateRange(start, end);

        for (LocalDate date = start; !date.isAfter(end); date = date.plusDays(1)) {
            dailyCapacityRepository.upsert(date, request.getMaxGuests());
        }

        return getDailyCapacities(start, end);
    }

    /**
     * 指定日の個別上限設定を削除（デフォルト定員に戻す）
     */
    @Transactional
    public void resetDailyCapacity(LocalDate targetDate) {
        dailyCapacityRepository.deleteByDate(targetDate);
    }

    private void validateDateRange(LocalDate start, LocalDate end) {
        if (end.isBefore(start)) {
            throw new BadRequestException("終了日は開始日以降の日付を指定してください");
        }
        if (ChronoUnit.DAYS.between(start, end) > MAX_RANGE_DAYS) {
            throw new BadRequestException("対象期間は最大90日間まで指定できます");
        }
    }
}
