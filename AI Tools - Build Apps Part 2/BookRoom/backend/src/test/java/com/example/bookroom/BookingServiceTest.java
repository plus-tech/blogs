package com.example.bookroom;

import com.example.bookroom.dto.BookingRequest;
import com.example.bookroom.dto.BookingResponse;
import com.example.bookroom.dto.DailyGuestSummaryResponse;
import com.example.bookroom.exception.BadRequestException;
import com.example.bookroom.exception.CapacityExceededException;
import com.example.bookroom.model.Booking;
import com.example.bookroom.repository.BookingRepository;
import com.example.bookroom.repository.DailyCapacityRepository;
import com.example.bookroom.service.BookingService;
import com.example.bookroom.service.CapacityService;
import org.junit.jupiter.api.Test;

import java.time.LocalDate;
import java.time.LocalDateTime;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.*;

class BookingServiceTest {

    static class StubBookingRepository extends BookingRepository {
        private final List<Booking> stubbedBookings;
        boolean insertCalled = false;

        StubBookingRepository(List<Booking> stubbedBookings) {
            super(null);
            this.stubbedBookings = stubbedBookings;
        }

        @Override
        public List<Booking> findOverlappingRange(LocalDate startDate, LocalDate endDate) {
            return stubbedBookings;
        }

        @Override
        public Booking insert(Booking booking) {
            insertCalled = true;
            booking.setId(10L);
            booking.setCreatedAt(LocalDateTime.now());
            return booking;
        }
    }

    static class StubCapacityRepository extends DailyCapacityRepository {
        private final Map<LocalDate, Integer> limits;

        StubCapacityRepository(Map<LocalDate, Integer> limits) {
            super(null);
            this.limits = limits;
        }

        @Override
        public Map<LocalDate, Integer> findLimitsByDateRange(LocalDate startDate, LocalDate endDate) {
            Map<LocalDate, Integer> result = new HashMap<>();
            for (Map.Entry<LocalDate, Integer> entry : limits.entrySet()) {
                if (!entry.getKey().isBefore(startDate) && !entry.getKey().isAfter(endDate)) {
                    result.put(entry.getKey(), entry.getValue());
                }
            }
            return result;
        }
    }

    @Test
    void getDailyGuestSummaryIncludesCapacityAndRemaining() {
        LocalDate start = LocalDate.of(2026, 12, 7);
        LocalDate end = LocalDate.of(2026, 12, 9);

        Booking booking1 = new Booking(
                1L, "高橋", "健太", "高橋 健太", "090-1234-5678",
                LocalDate.of(2026, 12, 7), LocalDate.of(2026, 12, 9), 2, LocalDateTime.now()
        );
        Booking booking2 = new Booking(
                2L, "鈴木", "美咲", "鈴木 美咲", "080-9876-5432",
                LocalDate.of(2026, 12, 8), LocalDate.of(2026, 12, 10), 1, LocalDateTime.now()
        );

        StubBookingRepository stubRepo = new StubBookingRepository(List.of(booking1, booking2));
        StubCapacityRepository capRepo = new StubCapacityRepository(Map.of(LocalDate.of(2026, 12, 8), 3));
        CapacityService capacityService = new CapacityService(capRepo, stubRepo, 10);
        BookingService service = new BookingService(stubRepo, capacityService);

        List<DailyGuestSummaryResponse> result = service.getDailyGuestSummary(start, end);

        assertEquals(3, result.size());
        assertEquals(2, result.get(0).getGuestCount());
        assertEquals(10, result.get(0).getMaxGuests());
        assertEquals(8, result.get(0).getRemainingGuests());
        assertFalse(result.get(0).isFull());

        // 12/8 has custom limit 3 and 3 guests -> full
        assertEquals(3, result.get(1).getGuestCount());
        assertEquals(3, result.get(1).getMaxGuests());
        assertEquals(0, result.get(1).getRemainingGuests());
        assertTrue(result.get(1).isFull());
        assertTrue(result.get(1).isCustomLimit());

        assertEquals(1, result.get(2).getGuestCount());
    }

    @Test
    void registerBookingCombinesLastAndFirstName() {
        StubBookingRepository stubRepo = new StubBookingRepository(List.of());
        StubCapacityRepository capRepo = new StubCapacityRepository(Map.of());
        CapacityService capacityService = new CapacityService(capRepo, stubRepo, 10);
        BookingService service = new BookingService(stubRepo, capacityService);

        BookingRequest req = new BookingRequest();
        req.setGuestLastName("山田");
        req.setGuestFirstName("太郎");
        req.setPhoneNumber("090-1111-2222");
        req.setCheckInDate(LocalDate.of(2026, 12, 18));
        req.setCheckOutDate(LocalDate.of(2026, 12, 20));
        req.setGuestCount(2);

        BookingResponse saved = service.registerBooking(req);

        assertTrue(stubRepo.insertCalled);
        assertEquals("山田", saved.getGuestLastName());
        assertEquals("太郎", saved.getGuestFirstName());
        assertEquals("山田 太郎", saved.getGuestName());
    }

    @Test
    void registerBookingRejectsWhenDailyCapacityExceeded() {
        Booking existing = new Booking(
                1L, "佐藤", "花子", "佐藤 花子", "090-9999-0000",
                LocalDate.of(2026, 12, 30), LocalDate.of(2027, 1, 1), 3, LocalDateTime.now()
        );
        StubBookingRepository stubRepo = new StubBookingRepository(List.of(existing));
        StubCapacityRepository capRepo = new StubCapacityRepository(Map.of(LocalDate.of(2026, 12, 31), 4));
        CapacityService capacityService = new CapacityService(capRepo, stubRepo, 10);
        BookingService service = new BookingService(stubRepo, capacityService);

        BookingRequest req = new BookingRequest();
        req.setGuestLastName("田中");
        req.setGuestFirstName("一郎");
        req.setPhoneNumber("090-0000-0000");
        req.setCheckInDate(LocalDate.of(2026, 12, 30));
        req.setCheckOutDate(LocalDate.of(2027, 1, 1));
        req.setGuestCount(2); // 12/31 has 3 + 2 = 5 > limit 4

        CapacityExceededException ex = assertThrows(
                CapacityExceededException.class,
                () -> service.registerBooking(req)
        );
        assertTrue(ex.getMessage().contains("2026-12-31"));
        assertFalse(stubRepo.insertCalled);
    }

    @Test
    void registerBookingRejectsInvalidDateRange() {
        StubBookingRepository stubRepo = new StubBookingRepository(List.of());
        StubCapacityRepository capRepo = new StubCapacityRepository(Map.of());
        CapacityService capacityService = new CapacityService(capRepo, stubRepo, 10);
        BookingService service = new BookingService(stubRepo, capacityService);

        BookingRequest req = new BookingRequest();
        req.setGuestLastName("田中");
        req.setGuestFirstName("一郎");
        req.setPhoneNumber("090-0000-0000");
        req.setCheckInDate(LocalDate.of(2026, 12, 8));
        req.setCheckOutDate(LocalDate.of(2026, 12, 8));
        req.setGuestCount(1);

        assertThrows(BadRequestException.class, () -> service.registerBooking(req));
        assertFalse(stubRepo.insertCalled);
    }
}
