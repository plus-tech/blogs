package com.example.bookroom.dto;

import com.fasterxml.jackson.annotation.JsonFormat;

import java.time.LocalDate;

public class DailyCapacityResponse {

    @JsonFormat(pattern = "yyyy-MM-dd")
    private LocalDate date;

    private int maxGuests;
    private int defaultMaxGuests;
    private boolean customLimit;
    private int bookedGuests;
    private int remainingGuests;
    private boolean full;

    public DailyCapacityResponse() {
    }

    public DailyCapacityResponse(LocalDate date, int maxGuests, int defaultMaxGuests,
                                 boolean customLimit, int bookedGuests) {
        this.date = date;
        this.maxGuests = maxGuests;
        this.defaultMaxGuests = defaultMaxGuests;
        this.customLimit = customLimit;
        this.bookedGuests = bookedGuests;
        this.remainingGuests = Math.max(0, maxGuests - bookedGuests);
        this.full = bookedGuests >= maxGuests;
    }

    public LocalDate getDate() {
        return date;
    }

    public void setDate(LocalDate date) {
        this.date = date;
    }

    public int getMaxGuests() {
        return maxGuests;
    }

    public void setMaxGuests(int maxGuests) {
        this.maxGuests = maxGuests;
    }

    public int getDefaultMaxGuests() {
        return defaultMaxGuests;
    }

    public void setDefaultMaxGuests(int defaultMaxGuests) {
        this.defaultMaxGuests = defaultMaxGuests;
    }

    public boolean isCustomLimit() {
        return customLimit;
    }

    public void setCustomLimit(boolean customLimit) {
        this.customLimit = customLimit;
    }

    public int getBookedGuests() {
        return bookedGuests;
    }

    public void setBookedGuests(int bookedGuests) {
        this.bookedGuests = bookedGuests;
    }

    public int getRemainingGuests() {
        return remainingGuests;
    }

    public void setRemainingGuests(int remainingGuests) {
        this.remainingGuests = remainingGuests;
    }

    public boolean isFull() {
        return full;
    }

    public void setFull(boolean full) {
        this.full = full;
    }
}
