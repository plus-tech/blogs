**bookroomjs** 
**Next.js（App Router）＋ Oracle（`oracledb`）** のフルスタック構成でGoogle AntiGravityにより新規構築されたプロジェクトです。

既存の Oracle DB スキーマ（[schema-oracle.sql](BookRoom/backend/schema-oracle.sql) の `BOOKROOM_RESERVATIONS` テーブルおよび `BOOKROOM_RESERVATIONS_SEQ` シーケンス）をそのまま流用します。

---

### 1. 主な構成とファイル

#### 設定・Oracle 接続
- [package.json](bookroomjs/package.json) / [next.config.mjs](bookroomjs/next.config.mjs)（`oracledb` を `serverComponentsExternalPackages` に指定）
- [.env.local](bookroomjs/.env.local) / [.env.example](bookroomjs/.env.example)（`ORACLE_USER=username`, `ORACLE_PASSWORD=xxxx`, `ORACLE_CONNECT_STRING=localhost:1521/xepdb1`）
- [oracle.js](bookroomjs/src/lib/oracle.js)（`oracledb` Thin モードのコネクションプール管理）

#### サーバーサイド（Next.js API Route Handlers + Oracle）
- [bookingRepository.js](bookroomjs/src/lib/bookingRepository.js) — `BOOKROOM_RESERVATIONS` / `BOOKROOM_RESERVATIONS_SEQ` への SQL 実行
- [bookingService.js](bookroomjs/src/lib/bookingService.js) — バリデーション、予約登録、日付別人数集計、削除処理
- [route.js (`GET /api/health`)](bookroomjs/src/app/api/health/route.js)
- [route.js (`GET / POST /api/bookings`)](bookroomjs/src/app/api/bookings/route.js)
- [route.js (`GET /api/bookings/daily-summary`)](bookroomjs/src/app/api/bookings/daily-summary/route.js)
- [route.js (`DELETE /api/bookings/[id]`)](bookroomjs/src/app/api/bookings/%5Bid%5D/route.js)

#### フロントエンド（Next.js App Router + レスポンシブUI）
- [layout.js](bookroomjs/src/app/layout.js) / [globals.css](bookroomjs/src/app/globals.css) — PC・タブレット・スマートフォン対応のレスポンシブデザイン
- [Navbar.jsx](bookroomjs/src/components/Navbar.jsx) — ページ上部のメニューバー（スマホ時はハンバーガーメニュー対応）
- [page.js (ホーム)](bookroomjs/src/app/page.js) — 「**BookRoomへようこそ**」メッセージ表示
- [page.js (宿泊登録)](bookroomjs/src/app/register/page.js) — 宿泊客氏名・電話番号・宿泊期間・宿泊人数の登録
- [page.js (宿泊状況照会)](bookroomjs/src/app/status/page.js) — 日付毎の宿泊客人数表示・詳細展開・削除
- [bookingService.test.js](bookroomjs/tests/bookingService.test.js) — 単体テスト

---

### 2. テスト・検証結果

- **単体テスト（`npm test`）**: 3/3 成功（Failures: 0, Skipped: 0）
- **本番ビルド（`npm run build`）**: 成功（全ページ・API ルートのビルド完了）
- **実 Oracle DB 結合検証（`next start -p 3000`）**:
  - `GET /api/health` → `200 OK` (`{"status":"UP","service":"BookRoom","runtime":"Next.js/Oracle"}`)
  - `GET /`, `/register`, `/status` → すべて `200 OK`（画面レンダリング確認済み）
  - `POST /api/bookings` → 2件登録（12/14〜12/16 2名、12/15〜12/17 1名）
  - `GET /api/bookings/daily-summary` → 12/14: `2名`, 12/15: `3名`, 12/16: `1名`, 12/17: `0名` を確認
  - `DELETE /api/bookings/{id}` → テストデータを削除し元の DB 状態へ復元済み

---

### 3. 起動方法

Next.js 単体でフロントエンドと Oracle 連携 API の両方が動作します（ポート `3000`）。

```powershell
cd bookroomjs\nextjs
npm run dev
```

本番ビルドモードで起動する場合：
```powershell
cd bookroomjs\nextjs
npm start
```

起動後、ブラウザで `http://localhost:3000` を開いてください。