import React, { useCallback, useEffect, useRef, useState } from 'react';
import { fetchSceneryImages } from '../api/bookingApi';

export default function SceneryPage() {
  const [images, setImages] = useState([]);
  const [currentIndex, setCurrentIndex] = useState(0);
  const [autoPlay, setAutoPlay] = useState(true);
  const [loading, setLoading] = useState(true);
  const [errorMsg, setErrorMsg] = useState('');

  const touchStartX = useRef(null);
  const thumbListRef = useRef(null);

  useEffect(() => {
    let active = true;
    setLoading(true);
    setErrorMsg('');

    fetchSceneryImages()
      .then((data) => {
        if (!active) return;
        setImages(data || []);
        setCurrentIndex(0);
      })
      .catch((err) => {
        if (!active) return;
        setErrorMsg(err.message || '周辺風景イメージの取得に失敗しました。');
      })
      .finally(() => {
        if (active) setLoading(false);
      });

    return () => {
      active = false;
    };
  }, []);

  const goPrev = useCallback(() => {
    setCurrentIndex((prev) => (images.length === 0 ? 0 : (prev - 1 + images.length) % images.length));
  }, [images.length]);

  const goNext = useCallback(() => {
    setCurrentIndex((prev) => (images.length === 0 ? 0 : (prev + 1) % images.length));
  }, [images.length]);

  useEffect(() => {
    if (!autoPlay || images.length <= 1) {
      return undefined;
    }
    const timer = setInterval(goNext, 4000);
    return () => clearInterval(timer);
  }, [autoPlay, images.length, goNext]);

  useEffect(() => {
    const onKeyDown = (e) => {
      if (images.length <= 1) return;
      if (e.key === 'ArrowLeft') goPrev();
      if (e.key === 'ArrowRight') goNext();
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [images.length, goPrev, goNext]);

  useEffect(() => {
    if (!thumbListRef.current) return;
    const activeThumb = thumbListRef.current.querySelector('.carousel-thumb.active');
    if (activeThumb) {
      activeThumb.scrollIntoView({ behavior: 'smooth', block: 'nearest', inline: 'center' });
    }
  }, [currentIndex]);

  const handleTouchStart = (e) => {
    touchStartX.current = e.touches[0]?.clientX ?? null;
  };

  const handleTouchEnd = (e) => {
    if (touchStartX.current === null || images.length <= 1) return;
    const endX = e.changedTouches[0]?.clientX ?? touchStartX.current;
    const diff = touchStartX.current - endX;
    if (Math.abs(diff) > 40) {
      if (diff > 0) goNext();
      else goPrev();
    }
    touchStartX.current = null;
  };

  const currentImage = images[currentIndex];

  return (
    <section className="page-section">
      <div className="page-header scenery-header">
        <div>
          <h1>周辺風景</h1>
          <p className="page-subtitle">施設周辺の風景写真をご覧いただけます。</p>
        </div>

        {images.length > 1 && (
          <button
            type="button"
            className={`btn btn-sm ${autoPlay ? 'btn-autoplay-on' : ''}`}
            onClick={() => setAutoPlay((prev) => !prev)}
          >
            {autoPlay ? '自動再生: ON' : '自動再生: OFF'}
          </button>
        )}
      </div>

      {errorMsg && (
        <div className="alert alert-error" role="alert">
          {errorMsg}
        </div>
      )}

      {loading ? (
        <div className="card loading-box">イメージを読み込み中...</div>
      ) : images.length === 0 ? (
        <div className="card empty-box">表示できる周辺風景イメージが見つかりませんでした。</div>
      ) : (
        <div className="card carousel-card">
          <div
            className="carousel-viewport"
            onTouchStart={handleTouchStart}
            onTouchEnd={handleTouchEnd}
            aria-roledescription="carousel"
            aria-label="周辺風景ギャラリー"
          >
            <img
              key={currentImage.fileName}
              src={currentImage.url}
              alt={`周辺風景 - ${currentImage.title}`}
              className="carousel-image"
            />

            {images.length > 1 && (
              <>
                <button
                  type="button"
                  className="carousel-arrow carousel-arrow-prev"
                  onClick={goPrev}
                  aria-label="前の写真"
                >
                  ‹
                </button>
                <button
                  type="button"
                  className="carousel-arrow carousel-arrow-next"
                  onClick={goNext}
                  aria-label="次の写真"
                >
                  ›
                </button>
              </>
            )}
          </div>

          <div className="carousel-caption-bar">
            <span className="carousel-caption-title">{currentImage.title}</span>
            <span className="carousel-counter">
              {currentIndex + 1} / {images.length}
            </span>
          </div>

          {images.length > 1 && (
            <div className="carousel-thumbs" ref={thumbListRef} role="tablist" aria-label="サムネイル一覧">
              {images.map((img, idx) => (
                <button
                  key={img.fileName}
                  type="button"
                  role="tab"
                  aria-selected={idx === currentIndex}
                  aria-label={`${idx + 1}枚目: ${img.title}`}
                  className={`carousel-thumb ${idx === currentIndex ? 'active' : ''}`}
                  onClick={() => setCurrentIndex(idx)}
                >
                  <img src={img.url} alt="" loading="lazy" />
                </button>
              ))}
            </div>
          )}
        </div>
      )}
    </section>
  );
}
