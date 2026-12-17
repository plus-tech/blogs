**BookRoom**
フロントエンド: React、バックエンド: Spring Boot + JDBC、データベース: Oracle 21c
Google AntiGravityにより生成されたプロジェクトです。

---

### 1. 実装した機能・デザイン

- **上部メニューバー（レスポンシブ対応）** — [Navbar.jsx](BookRoom/frontend/src/components/Navbar.jsx)
  - ページ上部に固定配置し、PC・タブレットでは横並びメニュー、スマートフォン（640px以下）ではハンバーガーメニューへ切り替わります。
- **ホームページ** — [HomePage.jsx](BookRoom/frontend/src/pages/HomePage.jsx)
  - 「**BookRoomへようこそ**」のメッセージと、宿泊登録ページ・宿泊状況照会ページへの導線を簡潔に配置しています。
- **宿泊登録ページ** — [RegisterPage.jsx](BookRoom/frontend/src/pages/RegisterPage.jsx)
  - 宿泊客氏名・電話番号・宿泊期間（チェックイン日〜チェックアウト日）・宿泊人数を入力・登録できます。宿泊日数（〇泊）を自動表示し、入力バリデーションを行います。
- **宿泊状況照会ページ** — [StatusPage.jsx](BookRoom/frontend/src/pages/StatusPage.jsx)
  - 指定期間（デフォルト14日間、7日間／14日間／今月ボタン切替対応）の日付ごとに宿泊客の人数を出力します。日付行をクリックすると滞在者一覧（氏名・電話番号・宿泊期間・人数・削除ボタン）を展開表示します。
- **レスポンシブデザイン** — [index.css](BookRoom/frontend/src/index.css)
  - スマートフォン・タブレット・PCから見やすく操作しやすい簡潔なレイアウト（グリッド調整、モバイル縦並びフォーム、テーブル横スクロール）を実装しました。

---

### 2. ファイル構成

#### Oracle DB（DDL作成＆実行済み）
- [schema-oracle.sql](BookRoom/backend/schema-oracle.sql)
  - テーブル `BOOKROOM_RESERVATIONS`（`id`, `guest_name`, `phone_number`, `check_in_date`, `check_out_date`, `guest_count`, `created_at`）
  - シーケンス `BOOKROOM_RESERVATIONS_SEQ`
  - インデックス `IDX_BOOKROOM_RES_DATES`

#### バックエンド（Spring Boot + JDBC）
- [pom.xml](BookRoom/backend/pom.xml) / [application.properties](BookRoom/backend/src/main/resources/application.properties)
- [BookRoomApplication.java](BookRoom/backend/src/main/java/com/example/bookroom/BookRoomApplication.java)
- [WebConfig.java](BookRoom/backend/src/main/java/com/example/bookroom/config/WebConfig.java)（CORS・SPAフォールバック設定）
- [BookingRepository.java](BookRoom/backend/src/main/java/com/example/bookroom/repository/BookingRepository.java)（`JdbcTemplate` による Oracle CRUD・日付範囲検索）
- [BookingService.java](BookRoom/backend/src/main/java/com/example/bookroom/service/BookingService.java)（宿泊登録・日別人数集計・削除ロジック）
- [BookingController.java](BookRoom/backend/src/main/java/com/example/bookroom/controller/BookingController.java)（`/api/health`, `/api/bookings`, `/api/bookings/daily-summary`, `/api/bookings/{id}`）
- [GlobalExceptionHandler.java](BookRoom/backend/src/main/java/com/example/bookroom/exception/GlobalExceptionHandler.java)
- [BookingServiceTest.java](BookRoom/backend/src/test/java/com/example/bookroom/BookingServiceTest.java)

#### フロントエンド（React + Vite）
- [package.json](BookRoom/frontend/package.json) / [vite.config.js](BookRoom/frontend/vite.config.js)
- [App.jsx](BookRoom/frontend/src/App.jsx) / [bookingApi.js](BookRoom/frontend/src/api/bookingApi.js)

- ビルド済み静的ファイル（`npm run build`）を `BookRoom/backend/src/main/resources/static` に配置済みです。

---

### 3. テスト・検証結果

- **単体テスト（`BookingServiceTest`）**: 2件実行、すべて成功（Failures: 0, Errors: 0, Skipped: 0）
- **フロントエンドビルド（`vite build`）**: 成功（`dist/` 生成済み）
- **結合テスト（実Oracle DB連携）**:
  - `GET /api/health` → `200 OK` (`{"service":"BookRoom","status":"UP"}`)
  - `GET /` → `200 OK`（React画面配信確認）
  - `POST /api/bookings` → 2件登録（12/7〜12/9 2名、12/8〜12/10 1名）
  - `GET /api/bookings/daily-summary` → 12/7: `2名`, 12/8: `3名`, 12/9: `1名`, 12/10: `0名` を確認
  - `DELETE /api/bookings/{id}` → テストデータをクリーンアップ済み

---

### 4. 起動手順

#### 方法A: バックエンド一体型で起動する（推奨）
React ビルド済みアセットを Spring Boot に同梱しているため、以下のコマンドのみで `http://localhost:8080` から利用できます。

```powershell
cd BookRoom\backend
.\mvnw.cmd spring-boot:run
```
ブラウザで `http://localhost:8080` にアクセスしてください。

#### 方法B: React 開発サーバーと併用する場合
1. バックエンドを起動（ポート `8080`）:
   ```powershell
   cd BookRoom\backend
   .\mvnw.cmd spring-boot:run
   ```
2. 別ターミナルでフロントエンドを起動（ポート `5173`、`/api` は `8080` へ自動プロキシ）:
   ```powershell
   cd BookRoom\frontend
   npm run dev
   ```
ブラウザで `http://localhost:5173` にアクセスしてください。