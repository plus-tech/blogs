package com.example.bookroom.dto;

import jakarta.validation.constraints.Max;
import jakarta.validation.constraints.Min;
import jakarta.validation.constraints.NotNull;

import java.time.LocalDate;

public class DailyCapacityRequest {

    @NotNull(message = "対象日（開始日）を入力してください")
    private LocalDate startDate;

    private LocalDate endDate;

    @NotNull(message = "宿泊上限人数を入力してください")
    @Min(value = 0, message = "宿泊上限人数は0名以上を指定してください")
    @Max(value = 999, message = "宿泊上限人数は999名以内で指定してください")
    private Integer maxGuests;

    public LocalDate getStartDate() {
        return startDate;
    }

    public void setStartDate(LocalDate startDate) {
        this.startDate = startDate;
    }

    public LocalDate getEndDate() {
        return endDate;
    }

    public void setEndDate(LocalDate endDate) {
        this.endDate = endDate;
    }

    public Integer getMaxGuests() {
        return maxGuests;
    }

    public void setMaxGuests(Integer maxGuests) {
        this.maxGuests = maxGuests;
    }
}
