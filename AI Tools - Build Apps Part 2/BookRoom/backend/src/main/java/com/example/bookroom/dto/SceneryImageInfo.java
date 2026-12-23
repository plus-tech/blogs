package com.example.bookroom.dto;

public class SceneryImageInfo {

    private String fileName;
    private String title;
    private String url;

    public SceneryImageInfo() {
    }

    public SceneryImageInfo(String fileName, String title, String url) {
        this.fileName = fileName;
        this.title = title;
        this.url = url;
    }

    public String getFileName() {
        return fileName;
    }

    public void setFileName(String fileName) {
        this.fileName = fileName;
    }

    public String getTitle() {
        return title;
    }

    public void setTitle(String title) {
        this.title = title;
    }

    public String getUrl() {
        return url;
    }

    public void setUrl(String url) {
        this.url = url;
    }
}
