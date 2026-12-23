package com.example.bookroom.service;

import com.example.bookroom.dto.SceneryImageInfo;
import com.example.bookroom.exception.ResourceNotFoundException;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.core.io.FileSystemResource;
import org.springframework.core.io.Resource;
import org.springframework.http.MediaType;
import org.springframework.stereotype.Service;

import java.io.IOException;
import java.net.URLEncoder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;
import java.util.Locale;
import java.util.Set;
import java.util.stream.Stream;

@Service
public class SceneryService {

    private static final Set<String> SUPPORTED_EXTENSIONS = Set.of(
            ".jpg", ".jpeg", ".png", ".gif", ".webp", ".svg"
    );

    private final List<Path> imageDirectories;

    public SceneryService(
            @Value("${spring.web.resources.static-locations:}") String[] staticLocations) {
        this.imageDirectories = resolveFileDirectories(staticLocations);
    }

    /**
     * Resolve external file: directories configured in application.properties.
     */
    static List<Path> resolveFileDirectories(String[] staticLocations) {
        List<Path> dirs = new ArrayList<>();
        if (staticLocations == null) {
            return dirs;
        }
        for (String rawLocation : staticLocations) {
            if (rawLocation == null) {
                continue;
            }
            String trimmed = rawLocation.trim();
            if (!trimmed.startsWith("file:")) {
                continue;
            }
            String pathPart = trimmed.substring("file:".length());
            // Handle Windows drive URI form like file:/C:/Users/...
            if (pathPart.matches("^/+[A-Za-z]:.*")) {
                pathPart = pathPart.replaceFirst("^/+", "");
            }
            Path dir = Paths.get(pathPart).normalize();
            dirs.add(dir);
        }
        return dirs;
    }

    /**
     * Return sorted list of web-supported scenery images from configured directories.
     */
    public List<SceneryImageInfo> listImages() {
        List<SceneryImageInfo> images = new ArrayList<>();
        for (Path dir : imageDirectories) {
            if (!Files.isDirectory(dir)) {
                continue;
            }
            try (Stream<Path> stream = Files.list(dir)) {
                stream.filter(Files::isRegularFile)
                      .filter(p -> isSupportedImage(p.getFileName().toString()))
                      .sorted(Comparator.comparing(p -> p.getFileName().toString().toLowerCase(Locale.ROOT)))
                      .forEach(p -> {
                          String fileName = p.getFileName().toString();
                          String encoded = URLEncoder.encode(fileName, StandardCharsets.UTF_8)
                                  .replace("+", "%20");
                          images.add(new SceneryImageInfo(
                                  fileName,
                                  stripExtension(fileName),
                                  "/api/scenery/images/" + encoded
                          ));
                      });
            } catch (IOException e) {
                throw new IllegalStateException("周辺風景イメージ一覧の取得に失敗しました: " + dir, e);
            }
        }
        return images;
    }

    /**
     * Load a single scenery image safely (preventing path traversal).
     */
    public Resource loadImageAsResource(String fileName) {
        if (fileName == null || fileName.isBlank()
                || fileName.contains("..") || fileName.contains("/") || fileName.contains("\\")) {
            throw new ResourceNotFoundException("指定されたイメージが見つかりません");
        }
        if (!isSupportedImage(fileName)) {
            throw new ResourceNotFoundException("非対応のイメージ形式です: " + fileName);
        }

        for (Path dir : imageDirectories) {
            Path resolved = dir.resolve(fileName).normalize();
            if (!resolved.startsWith(dir)) {
                continue;
            }
            if (Files.isRegularFile(resolved)) {
                return new FileSystemResource(resolved);
            }
        }
        throw new ResourceNotFoundException("指定されたイメージが見つかりません: " + fileName);
    }

    public MediaType resolveMediaType(String fileName) {
        String lower = fileName.toLowerCase(Locale.ROOT);
        if (lower.endsWith(".png")) {
            return MediaType.IMAGE_PNG;
        }
        if (lower.endsWith(".gif")) {
            return MediaType.IMAGE_GIF;
        }
        if (lower.endsWith(".webp")) {
            return MediaType.parseMediaType("image/webp");
        }
        if (lower.endsWith(".svg")) {
            return MediaType.parseMediaType("image/svg+xml");
        }
        return MediaType.IMAGE_JPEG;
    }

    private static boolean isSupportedImage(String fileName) {
        String lower = fileName.toLowerCase(Locale.ROOT);
        return SUPPORTED_EXTENSIONS.stream().anyMatch(lower::endsWith);
    }

    private static String stripExtension(String fileName) {
        int dotIdx = fileName.lastIndexOf('.');
        return dotIdx > 0 ? fileName.substring(0, dotIdx) : fileName;
    }
}
