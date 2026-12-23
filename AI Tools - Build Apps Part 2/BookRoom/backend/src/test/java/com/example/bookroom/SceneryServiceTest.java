package com.example.bookroom;

import com.example.bookroom.dto.SceneryImageInfo;
import com.example.bookroom.exception.ResourceNotFoundException;
import com.example.bookroom.service.SceneryService;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.springframework.core.io.Resource;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;

import static org.junit.jupiter.api.Assertions.*;

class SceneryServiceTest {

    @TempDir
    Path tempDir;

    @Test
    void listImagesFiltersSupportedFormatsAndIgnoresClasspath() throws IOException {
        Files.writeString(tempDir.resolve("b_view.png"), "png");
        Files.writeString(tempDir.resolve("a_lake.jpg"), "jpg");
        Files.writeString(tempDir.resolve("ignored.HEIC"), "heic");
        Files.writeString(tempDir.resolve("notes.txt"), "text");

        String fileUri = "file:/" + tempDir.toAbsolutePath().toString().replace("\\", "/") + "/";
        SceneryService service = new SceneryService(new String[]{fileUri, "classpath:/static/"});

        List<SceneryImageInfo> images = service.listImages();

        assertEquals(2, images.size());
        assertEquals("a_lake.jpg", images.get(0).getFileName());
        assertEquals("/api/scenery/images/a_lake.jpg", images.get(0).getUrl());
        assertEquals("b_view.png", images.get(1).getFileName());
    }

    @Test
    void loadImageRejectsPathTraversal() throws IOException {
        Files.writeString(tempDir.resolve("sample.jpg"), "jpg");
        String fileUri = "file:/" + tempDir.toAbsolutePath().toString().replace("\\", "/") + "/";
        SceneryService service = new SceneryService(new String[]{fileUri});

        Resource valid = service.loadImageAsResource("sample.jpg");
        assertTrue(valid.exists());

        assertThrows(ResourceNotFoundException.class, () -> service.loadImageAsResource("../secret.jpg"));
        assertThrows(ResourceNotFoundException.class, () -> service.loadImageAsResource("ignored.HEIC"));
    }
}
