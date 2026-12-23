package com.example.bookroom.dto;

import jakarta.validation.constraints.Max;
import jakarta.validation.constraints.Min;
import jakarta.validation.constraints.NotBlank;
import jakarta.validation.constraints.NotNull;
import jakarta.validation.constraints.Pattern;
import jakarta.validation.constraints.Size;

import java.time.LocalDate;

public class BookingRequest {

    @NotBlank(message = "姓を入力してください")
    @Size(max = 50, message = "姓は50文字以内で入力してください")
    private String guestLastName;

    @NotBlank(message = "名を入力してください")
    @Size(max = 50, message = "名は50文字以内で入力してください")
    private String guestFirstName;

    @NotBlank(message = "電話番号を入力してください")
    @Size(max = 30, message = "電話番号は30文字以内で入力してください")
    @Pattern(regexp = "^[0-9+\\-()\\s]{6,30}$", message = "有効な電話番号を入力してください（例: 090-1234-5678）")
    private String phoneNumber;

    @NotNull(message = "チェックイン日を入力してください")
    private LocalDate checkInDate;

    @NotNull(message = "チェックアウト日を入力してください")
    private LocalDate checkOutDate;

    @Min(value = 1, message = "宿泊人数は1名以上を指定してください")
    @Max(value = 50, message = "宿泊人数は50名以内で指定してください")
    private Integer guestCount = 1;

    public String getGuestLastName() {
        return guestLastName;
    }

    public void setGuestLastName(String guestLastName) {
        this.guestLastName = guestLastName;
    }

    public String getGuestFirstName() {
        return guestFirstName;
    }

    public void setGuestFirstName(String guestFirstName) {
        this.guestFirstName = guestFirstName;
    }

    public String getPhoneNumber() {
        return phoneNumber;
    }

    public void setPhoneNumber(String phoneNumber) {
        this.phoneNumber = phoneNumber;
    }

    public LocalDate getCheckInDate() {
        return checkInDate;
    }

    public void setCheckInDate(LocalDate checkInDate) {
        this.checkInDate = checkInDate;
    }

    public LocalDate getCheckOutDate() {
        return checkOutDate;
    }

    public void setCheckOutDate(LocalDate checkOutDate) {
        this.checkOutDate = checkOutDate;
    }

    public Integer getGuestCount() {
        return guestCount;
    }

    public void setGuestCount(Integer guestCount) {
        this.guestCount = guestCount;
    }
}
