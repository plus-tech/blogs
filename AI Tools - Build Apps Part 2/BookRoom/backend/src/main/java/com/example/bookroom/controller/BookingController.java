package com.example.bookroom.controller;

import com.example.bookroom.dto.BookingRequest;
import com.example.bookroom.dto.BookingResponse;
import com.example.bookroom.dto.DailyGuestSummaryResponse;
import com.example.bookroom.service.BookingService;
import jakarta.validation.Valid;
import org.springframework.format.annotation.DateTimeFormat;
import org.springframework.http.HttpStatus;
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.*;

import java.time.LocalDate;
import java.util.List;
import java.util.Map;

@RestController
@RequestMapping("/api")
public class BookingController {

    private final BookingService bookingService;

    public BookingController(BookingService bookingService) {
        this.bookingService = bookingService;
    }

    @GetMapping("/health")
    public ResponseEntity<Map<String, String>> health() {
        return ResponseEntity.ok(Map.of("status", "UP", "service", "BookRoom"));
    }

    /**
     * 全宿泊予約一覧を取得 (GET /api/bookings)
     */
    @GetMapping("/bookings")
    public ResponseEntity<List<BookingResponse>> getAllBookings() {
        return ResponseEntity.ok(bookingService.getAllBookings());
    }

    /**
     * 宿泊予約登録 (POST /api/bookings)
     */
    @PostMapping("/bookings")
    public ResponseEntity<BookingResponse> registerBooking(@Valid @RequestBody BookingRequest request) {
        BookingResponse created = bookingService.registerBooking(request);
        return ResponseEntity.status(HttpStatus.CREATED).body(created);
    }

    /**
     * 日付毎の宿泊客人数・宿泊状況照会 (GET /api/bookings/daily-summary)
     */
    @GetMapping("/bookings/daily-summary")
    public ResponseEntity<List<DailyGuestSummaryResponse>> getDailySummary(
            @RequestParam(name = "startDate", required = false)
            @DateTimeFormat(iso = DateTimeFormat.ISO.DATE) LocalDate startDate,
            @RequestParam(name = "endDate", required = false)
            @DateTimeFormat(iso = DateTimeFormat.ISO.DATE) LocalDate endDate) {
        return ResponseEntity.ok(bookingService.getDailyGuestSummary(startDate, endDate));
    }

    /**
     * 宿泊予約削除 (DELETE /api/bookings/{id})
     */
    @DeleteMapping("/bookings/{id}")
    public ResponseEntity<Void> deleteBooking(@PathVariable("id") Long id) {
        bookingService.deleteBooking(id);
        return ResponseEntity.noContent().build();
    }
}
