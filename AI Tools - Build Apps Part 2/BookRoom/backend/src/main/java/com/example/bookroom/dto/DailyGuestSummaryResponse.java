package com.example.bookroom.dto;

import com.fasterxml.jackson.annotation.JsonFormat;

import java.time.LocalDate;
import java.util.List;

public class DailyGuestSummaryResponse {

    @JsonFormat(pattern = "yyyy-MM-dd")
    private LocalDate date;

    private int guestCount;
    private int bookingCount;
    private List<BookingResponse> guests;

    public DailyGuestSummaryResponse() {
    }

    public DailyGuestSummaryResponse(LocalDate date, int guestCount, int bookingCount, List<BookingResponse> guests) {
        this.date = date;
        this.guestCount = guestCount;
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
