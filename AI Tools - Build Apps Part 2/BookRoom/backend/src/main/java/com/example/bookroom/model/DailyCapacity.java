package com.example.bookroom.model;

import java.time.LocalDate;
import java.time.LocalDateTime;

public class DailyCapacity {

    private LocalDate targetDate;
    private int maxGuests;
    private LocalDateTime updatedAt;

    public DailyCapacity() {
    }

    public DailyCapacity(LocalDate targetDate, int maxGuests, LocalDateTime updatedAt) {
        this.targetDate = targetDate;
        this.maxGuests = maxGuests;
        this.updatedAt = updatedAt;
    }

    public LocalDate getTargetDate() {
        return targetDate;
    }

    public void setTargetDate(LocalDate targetDate) {
        this.targetDate = targetDate;
    }

    public int getMaxGuests() {
        return maxGuests;
    }

    public void setMaxGuests(int maxGuests) {
        this.maxGuests = maxGuests;
    }

    public LocalDateTime getUpdatedAt() {
        return updatedAt;
    }

    public void setUpdatedAt(LocalDateTime updatedAt) {
        this.updatedAt = updatedAt;
    }
}
