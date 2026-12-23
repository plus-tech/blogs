import React from 'react';

export default function HomePage({ onNavigate }) {
  return (
    <section className="home-section">
      <div className="card welcome-card">
        <p className="welcome-badge">宿泊管理システム</p>
        <h1 className="welcome-title">BookRoomへようこそ</h1>
        <p className="welcome-desc">
          宿泊予約の登録、日付ごとの宿泊状況照会、周辺風景の閲覧をシンプルに行える宿泊管理システムです。
        </p>

        <div className="home-actions">
          <button
            type="button"
            className="btn btn-primary"
            onClick={() => onNavigate('register', '/register')}
          >
            宿泊登録へ
          </button>
          <button
            type="button"
            className="btn btn-outline"
            onClick={() => onNavigate('status', '/status')}
          >
            宿泊状況照会へ
          </button>
          <button
            type="button"
            className="btn btn-outline"
            onClick={() => onNavigate('scenery', '/scenery')}
          >
            周辺風景を見る
          </button>
        </div>
      </div>

      <div className="feature-grid">
        <div className="card feature-card">
          <h2>宿泊登録</h2>
          <p>宿泊客の姓・名、電話番号、宿泊期間（チェックイン／チェックアウト）を入力して予約を登録できます。</p>
        </div>
        <div className="card feature-card">
          <h2>宿泊状況照会</h2>
          <p>日付ごとの宿泊客人数を一覧で出力し、各日の予約詳細もすぐに確認できます。</p>
        </div>
        <div className="card feature-card">
          <h2>周辺風景</h2>
          <p>施設周辺の風景写真をカルーセル形式でスライド表示してご覧いただけます。</p>
        </div>
      </div>
    </section>
  );
}
