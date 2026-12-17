import Link from 'next/link';

export default function HomePage() {
  return (
    <section className="home-section">
      <div className="card welcome-card">
        <p className="welcome-badge">宿泊管理システム</p>
        <h1 className="welcome-title">BookRoomへようこそ</h1>
        <p className="welcome-desc">
          宿泊予約の登録と、日付ごとの宿泊状況照会をシンプルに行える宿泊管理システムです。
        </p>

        <div className="home-actions">
          <Link href="/register" className="btn btn-primary">
            宿泊登録へ
          </Link>
          <Link href="/status" className="btn btn-outline">
            宿泊状況照会へ
          </Link>
        </div>
      </div>

      <div className="feature-grid">
        <div className="card feature-card">
          <h2>宿泊登録</h2>
          <p>宿泊客氏名・電話番号・宿泊期間（チェックイン／チェックアウト）を入力して予約を登録できます。</p>
        </div>
        <div className="card feature-card">
          <h2>宿泊状況照会</h2>
          <p>日付ごとの宿泊客人数を一覧で出力し、各日の予約詳細もすぐに確認できます。</p>
        </div>
      </div>
    </section>
  );
}
