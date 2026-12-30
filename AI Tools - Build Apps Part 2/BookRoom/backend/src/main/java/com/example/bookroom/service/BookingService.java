package com.example.bookroom.service;

import com.example.bookroom.dto.BookingRequest;
import com.example.bookroom.dto.BookingResponse;
import com.example.bookroom.dto.DailyGuestSummaryResponse;
import com.example.bookroom.exception.BadRequestException;
import com.example.bookroom.exception.CapacityExceededException;
import com.example.bookroom.exception.ResourceNotFoundException;
import com.example.bookroom.model.Booking;
import com.example.bookroom.repository.BookingRepository;
import org.springframework.stereotype.Service;
import org.springframework.transaction.annotation.Transactional;

import java.time.LocalDate;
import java.time.temporal.ChronoUnit;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.concurrent.locks.ReentrantLock;
import java.util.stream.Collectors;

@Service
@Transactional(readOnly = true)
public class BookingService {

    private static final int DEFAULT_RANGE_DAYS = 14;
    private static final long MAX_RANGE_DAYS = 90;

    private final BookingRepository bookingRepository;
    private final CapacityService capacityService;
    private final ReentrantLock bookingLock = new ReentrantLock();

    public BookingService(BookingRepository bookingRepository, CapacityService capacityService) {
        this.bookingRepository = bookingRepository;
        this.capacityService = capacityService;
    }

    /**
     * 宿泊予約を登録（日付ごとの宿泊人数上限チェックあり）
     */
    @Transactional
    public BookingResponse registerBooking(BookingRequest request) {
        LocalDate checkIn = request.getCheckInDate();
        LocalDate checkOut = request.getCheckOutDate();

        if (!checkOut.isAfter(checkIn)) {
            throw new BadRequestException("チェックアウト日はチェックイン日より後の日付を指定してください");
        }

        int requestedGuests = (request.getGuestCount() != null) ? request.getGuestCount() : 1;
        String lastName = request.getGuestLastName().trim();
        String firstName = request.getGuestFirstName().trim();

        bookingLock.lock();
        try {
            LocalDate lastNight = checkOut.minusDays(1);
            List<Booking> overlapping = bookingRepository.findOverlappingRange(checkIn, lastNight);
            Map<LocalDate, Integer> customLimits = capacityService.getCustomLimitsMap(checkIn, lastNight);
            int defaultMax = capacityService.getDefaultMaxGuests();

            for (LocalDate date = checkIn; date.isBefore(checkOut); date = date.plusDays(1)) {
                final LocalDate targetDate = date;
                int currentGuests = overlapping.stream()
                        .filter(b -> !targetDate.isBefore(b.getCheckInDate()) && targetDate.isBefore(b.getCheckOutDate()))
                        .mapToInt(Booking::getGuestCount)
                        .sum();

                int maxGuests = customLimits.getOrDefault(targetDate, defaultMax);
                if (currentGuests + requestedGuests > maxGuests) {
                    int remaining = Math.max(0, maxGuests - currentGuests);
                    if (maxGuests == 0) {
                        throw new CapacityExceededException(
                                String.format("%s は宿泊受入停止日（上限 0名）のため予約できません", targetDate));
                    }
                    if (remaining == 0) {
                        throw new CapacityExceededException(
                                String.format("%s は既に宿泊人数上限（%d名）に達しているため予約できません", targetDate, maxGuests));
                    }
                    throw new CapacityExceededException(
                            String.format("%s は宿泊人数上限（%d名）を超えるため予約できません（現在の予約: %d名、残り枠: %d名、申込: %d名）",
                                    targetDate, maxGuests, currentGuests, remaining, requestedGuests));
                }
            }

            Booking booking = new Booking();
            booking.setGuestLastName(lastName);
            booking.setGuestFirstName(firstName);
            booking.setGuestName(lastName + " " + firstName);
            booking.setPhoneNumber(request.getPhoneNumber().trim());
            booking.setCheckInDate(checkIn);
            booking.setCheckOutDate(checkOut);
            booking.setGuestCount(requestedGuests);

            Booking saved = bookingRepository.insert(booking);
            return BookingResponse.fromModel(saved);
        } finally {
            bookingLock.unlock();
        }
    }

    /**
     * 全宿泊予約を取得
     */
    public List<BookingResponse> getAllBookings() {
        return bookingRepository.findAll().stream()
                .map(BookingResponse::fromModel)
                .collect(Collectors.toList());
    }

    /**
     * 日付ごとの宿泊客人数・定員・宿泊者一覧を取得
     */
    public List<DailyGuestSummaryResponse> getDailyGuestSummary(LocalDate startDate, LocalDate endDate) {
        LocalDate start = (startDate != null) ? startDate : LocalDate.now();
        LocalDate end = (endDate != null) ? endDate : start.plusDays(DEFAULT_RANGE_DAYS - 1L);

        if (end.isBefore(start)) {
            throw new BadRequestException("終了日は開始日以降の日付を指定してください");
        }
        if (ChronoUnit.DAYS.between(start, end) > MAX_RANGE_DAYS) {
            throw new BadRequestException("照会期間は最大90日間まで指定できます");
        }

        List<Booking> overlapping = bookingRepository.findOverlappingRange(start, end);
        Map<LocalDate, Integer> customLimits = capacityService.getCustomLimitsMap(start, end);
        int defaultMax = capacityService.getDefaultMaxGuests();
        List<DailyGuestSummaryResponse> result = new ArrayList<>();

        for (LocalDate date = start; !date.isAfter(end); date = date.plusDays(1)) {
            final LocalDate targetDate = date;
            List<BookingResponse> stayingGuests = overlapping.stream()
                    .filter(b -> !targetDate.isBefore(b.getCheckInDate()) && targetDate.isBefore(b.getCheckOutDate()))
                    .map(BookingResponse::fromModel)
                    .collect(Collectors.toList());

            int totalGuests = stayingGuests.stream()
                    .mapToInt(BookingResponse::getGuestCount)
                    .sum();

            boolean isCustom = customLimits.containsKey(targetDate);
            int maxGuests = isCustom ? customLimits.get(targetDate) : defaultMax;

            result.add(new DailyGuestSummaryResponse(
                    targetDate,
                    totalGuests,
                    maxGuests,
                    isCustom,
                    stayingGuests.size(),
                    stayingGuests
            ));
        }

        return result;
    }

    /**
     * 宿泊予約を削除
     */
    @Transactional
    public void deleteBooking(Long id) {
        if (bookingRepository.findById(id).isEmpty()) {
            throw new ResourceNotFoundException("ID [" + id + "] の宿泊予約が見つかりません");
        }
        bookingRepository.deleteById(id);
    }
}
