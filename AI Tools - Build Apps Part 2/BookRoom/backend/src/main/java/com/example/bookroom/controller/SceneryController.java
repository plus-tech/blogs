package com.example.bookroom.controller;

import com.example.bookroom.dto.SceneryImageInfo;
import com.example.bookroom.service.SceneryService;
import org.springframework.core.io.Resource;
import org.springframework.http.CacheControl;
import org.springframework.http.MediaType;
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.PathVariable;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RestController;

import java.util.List;
import java.util.concurrent.TimeUnit;

@RestController
@RequestMapping("/api/scenery")
public class SceneryController {

    private final SceneryService sceneryService;

    public SceneryController(SceneryService sceneryService) {
        this.sceneryService = sceneryService;
    }

    /**
     * 周辺風景イメージ一覧を取得 (GET /api/scenery/images)
     */
    @GetMapping("/images")
    public ResponseEntity<List<SceneryImageInfo>> getSceneryImages() {
        return ResponseEntity.ok(sceneryService.listImages());
    }

    /**
     * 指定された周辺風景イメージを取得 (GET /api/scenery/images/{fileName})
     */
    @GetMapping("/images/{fileName}")
    public ResponseEntity<Resource> getSceneryImage(@PathVariable("fileName") String fileName) {
        Resource resource = sceneryService.loadImageAsResource(fileName);
        MediaType mediaType = sceneryService.resolveMediaType(fileName);
        return ResponseEntity.ok()
                .contentType(mediaType)
                .cacheControl(CacheControl.maxAge(10, TimeUnit.MINUTES))
                .body(resource);
    }
}
