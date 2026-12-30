package com.example.bookroom;

import com.example.bookroom.dto.DailyCapacityRequest;
import com.example.bookroom.dto.DailyCapacityResponse;
import com.example.bookroom.repository.BookingRepository;
import com.example.bookroom.repository.DailyCapacityRepository;
import com.example.bookroom.service.CapacityService;
import org.junit.jupiter.api.Test;

import java.time.LocalDate;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.*;

class CapacityServiceTest {

    static class InMemoryCapacityRepo extends DailyCapacityRepository {
        final Map<LocalDate, Integer> store = new HashMap<>();

        InMemoryCapacityRepo() {
            super(null);
        }

        @Override
        public Map<LocalDate, Integer> findLimitsByDateRange(LocalDate startDate, LocalDate endDate) {
            Map<LocalDate, Integer> result = new HashMap<>();
            for (Map.Entry<LocalDate, Integer> entry : store.entrySet()) {
                if (!entry.getKey().isBefore(startDate) && !entry.getKey().isAfter(endDate)) {
                    result.put(entry.getKey(), entry.getValue());
                }
            }
            return result;
        }

        @Override
        public void upsert(LocalDate targetDate, int maxGuests) {
            store.put(targetDate, maxGuests);
        }

        @Override
        public int deleteByDate(LocalDate targetDate) {
            return store.remove(targetDate) != null ? 1 : 0;
        }
    }

    static class EmptyBookingRepo extends BookingRepository {
        EmptyBookingRepo() {
            super(null);
        }

        @Override
        public List<com.example.bookroom.model.Booking> findOverlappingRange(LocalDate startDate, LocalDate endDate) {
            return List.of();
        }
    }

    @Test
    void setDailyCapacitiesUpdatesDateRangeAndResetsToDefault() {
        InMemoryCapacityRepo capRepo = new InMemoryCapacityRepo();
        CapacityService service = new CapacityService(capRepo, new EmptyBookingRepo(), 10);

        DailyCapacityRequest req = new DailyCapacityRequest();
        req.setStartDate(LocalDate.of(2026, 12, 30));
        req.setEndDate(LocalDate.of(2026, 12, 31));
        req.setMaxGuests(5);

        List<DailyCapacityResponse> updated = service.setDailyCapacities(req);
        assertEquals(2, updated.size());
        assertEquals(5, updated.get(0).getMaxGuests());
        assertTrue(updated.get(0).isCustomLimit());

        service.resetDailyCapacity(LocalDate.of(2026, 12, 30));
        List<DailyCapacityResponse> afterReset = service.getDailyCapacities(
                LocalDate.of(2026, 12, 30), LocalDate.of(2026, 12, 31));
        assertEquals(10, afterReset.get(0).getMaxGuests());
        assertFalse(afterReset.get(0).isCustomLimit());
        assertEquals(5, afterReset.get(1).getMaxGuests());
        assertTrue(afterReset.get(1).isCustomLimit());
    }
}
