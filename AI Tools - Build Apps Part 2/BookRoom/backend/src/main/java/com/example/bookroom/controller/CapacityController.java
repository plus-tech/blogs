package com.example.bookroom.controller;

import com.example.bookroom.dto.DailyCapacityRequest;
import com.example.bookroom.dto.DailyCapacityResponse;
import com.example.bookroom.service.CapacityService;
import jakarta.validation.Valid;
import org.springframework.format.annotation.DateTimeFormat;
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.*;

import java.time.LocalDate;
import java.util.List;
import java.util.Map;

@RestController
@RequestMapping("/api/capacities")
public class CapacityController {

    private final CapacityService capacityService;

    public CapacityController(CapacityService capacityService) {
        this.capacityService = capacityService;
    }

    /**
     * 日別宿泊上限人数一覧を取得 (GET /api/capacities)
     */
    @GetMapping
    public ResponseEntity<Map<String, Object>> getCapacities(
            @RequestParam(name = "startDate", required = false)
            @DateTimeFormat(iso = DateTimeFormat.ISO.DATE) LocalDate startDate,
            @RequestParam(name = "endDate", required = false)
            @DateTimeFormat(iso = DateTimeFormat.ISO.DATE) LocalDate endDate) {
        List<DailyCapacityResponse> capacities = capacityService.getDailyCapacities(startDate, endDate);
        return ResponseEntity.ok(Map.of(
                "defaultMaxGuests", capacityService.getDefaultMaxGuests(),
                "capacities", capacities
        ));
    }

    /**
     * 日付ごと（単日または期間指定）の宿泊上限人数を設定 (PUT /api/capacities)
     */
    @PutMapping
    public ResponseEntity<List<DailyCapacityResponse>> setCapacities(
            @Valid @RequestBody DailyCapacityRequest request) {
        return ResponseEntity.ok(capacityService.setDailyCapacities(request));
    }

    /**
     * 指定日の個別設定をリセット（デフォルト上限に戻す） (DELETE /api/capacities/{date})
     */
    @DeleteMapping("/{date}")
    public ResponseEntity<Void> resetCapacity(
            @PathVariable("date")
            @DateTimeFormat(iso = DateTimeFormat.ISO.DATE) LocalDate date) {
        capacityService.resetDailyCapacity(date);
        return ResponseEntity.noContent().build();
    }
}
