package com.example.bookroom.dto;

import com.fasterxml.jackson.annotation.JsonFormat;

import java.time.LocalDate;
import java.util.List;

public class DailyGuestSummaryResponse {

    @JsonFormat(pattern = "yyyy-MM-dd")
    private LocalDate date;

    private int guestCount;
    private int maxGuests;
    private int remainingGuests;
    private boolean customLimit;
    private boolean full;
    private int bookingCount;
    private List<BookingResponse> guests;

    public DailyGuestSummaryResponse() {
    }

    public DailyGuestSummaryResponse(LocalDate date, int guestCount, int maxGuests,
                                     boolean customLimit, int bookingCount,
                                     List<BookingResponse> guests) {
        this.date = date;
        this.guestCount = guestCount;
        this.maxGuests = maxGuests;
        this.remainingGuests = Math.max(0, maxGuests - guestCount);
        this.customLimit = customLimit;
        this.full = guestCount >= maxGuests;
        this.bookingCount = bookingCount;
        this.guests = guests;
    }

    public LocalDate getDate() {
        return date;
    }

    public void setDate(LocalDate date) {
        this.date = date;
    }

    public int getGuestCount() {
        return guestCount;
    }

    public void setGuestCount(int guestCount) {
        this.guestCount = guestCount;
    }

    public int getMaxGuests() {
        return maxGuests;
    }

    public void setMaxGuests(int maxGuests) {
        this.maxGuests = maxGuests;
    }

    public int getRemainingGuests() {
        return remainingGuests;
    }

    public void setRemainingGuests(int remainingGuests) {
        this.remainingGuests = remainingGuests;
    }

    public boolean isCustomLimit() {
        return customLimit;
    }

    public void setCustomLimit(boolean customLimit) {
        this.customLimit = customLimit;
    }

    public boolean isFull() {
        return full;
    }

    public void setFull(boolean full) {
        this.full = full;
    }

    public int getBookingCount() {
        return bookingCount;
    }

    public void setBookingCount(int bookingCount) {
        this.bookingCount = bookingCount;
    }

    public List<BookingResponse> getGuests() {
        return guests;
    }

    public void setGuests(List<BookingResponse> guests) {
        this.guests = guests;
    }
}
