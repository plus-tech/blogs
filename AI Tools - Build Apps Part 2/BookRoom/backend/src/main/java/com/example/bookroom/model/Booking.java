package com.example.bookroom.model;

import java.time.LocalDate;
import java.time.LocalDateTime;

public class Booking {

    private Long id;
    private String guestLastName;
    private String guestFirstName;
    private String guestName;
    private String phoneNumber;
    private LocalDate checkInDate;
    private LocalDate checkOutDate;
    private int guestCount;
    private LocalDateTime createdAt;

    public Booking() {
    }

    public Booking(Long id, String guestLastName, String guestFirstName, String guestName,
                   String phoneNumber, LocalDate checkInDate, LocalDate checkOutDate,
                   int guestCount, LocalDateTime createdAt) {
        this.id = id;
        this.guestLastName = guestLastName;
        this.guestFirstName = guestFirstName;
        this.guestName = guestName;
        this.phoneNumber = phoneNumber;
        this.checkInDate = checkInDate;
        this.checkOutDate = checkOutDate;
        this.guestCount = guestCount;
        this.createdAt = createdAt;
    }

    public Long getId() {
        return id;
    }

    public void setId(Long id) {
        this.id = id;
    }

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

    public String getGuestName() {
        return guestName;
    }

    public void setGuestName(String guestName) {
        this.guestName = guestName;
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

    public int getGuestCount() {
        return guestCount;
    }

    public void setGuestCount(int guestCount) {
        this.guestCount = guestCount;
    }

    public LocalDateTime getCreatedAt() {
        return createdAt;
    }

    public void setCreatedAt(LocalDateTime createdAt) {
        this.createdAt = createdAt;
    }
}
