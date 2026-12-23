package com.example.bookroom.service;

import com.example.bookroom.dto.BookingRequest;
import com.example.bookroom.dto.BookingResponse;
import com.example.bookroom.dto.DailyGuestSummaryResponse;
import com.example.bookroom.exception.BadRequestException;
import com.example.bookroom.exception.ResourceNotFoundException;
import com.example.bookroom.model.Booking;
import com.example.bookroom.repository.BookingRepository;
import org.springframework.stereotype.Service;
import org.springframework.transaction.annotation.Transactional;

import java.time.LocalDate;
import java.time.temporal.ChronoUnit;
import java.util.ArrayList;
import java.util.List;
import java.util.stream.Collectors;

@Service
@Transactional(readOnly = true)
public class BookingService {

    private static final int DEFAULT_RANGE_DAYS = 14;
    private static final long MAX_RANGE_DAYS = 90;

    private final BookingRepository bookingRepository;

    public BookingService(BookingRepository bookingRepository) {
        this.bookingRepository = bookingRepository;
    }

    /**
     * 宿泊予約を登録
     */
    @Transactional
    public BookingResponse registerBooking(BookingRequest request) {
        if (!request.getCheckOutDate().isAfter(request.getCheckInDate())) {
            throw new BadRequestException("チェックアウト日はチェックイン日より後の日付を指定してください");
        }

        String lastName = request.getGuestLastName().trim();
        String firstName = request.getGuestFirstName().trim();

        Booking booking = new Booking();
        booking.setGuestLastName(lastName);
        booking.setGuestFirstName(firstName);
        booking.setGuestName(lastName + " " + firstName);
        booking.setPhoneNumber(request.getPhoneNumber().trim());
        booking.setCheckInDate(request.getCheckInDate());
        booking.setCheckOutDate(request.getCheckOutDate());
        booking.setGuestCount(request.getGuestCount() != null ? request.getGuestCount() : 1);

        Booking saved = bookingRepository.insert(booking);
        return BookingResponse.fromModel(saved);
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
     * 日付ごとの宿泊客人数・宿泊者一覧を取得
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

            result.add(new DailyGuestSummaryResponse(
                    targetDate,
                    totalGuests,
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
