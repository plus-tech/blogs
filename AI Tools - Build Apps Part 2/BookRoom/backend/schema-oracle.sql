-- ===================================================================
-- Oracle 21c DDL: BookRoom 宿泊管理システム用テーブル & シーケンス
-- ===================================================================

-- 1. シーケンス作成 (宿泊予約ID採番用)
CREATE SEQUENCE bookroom_reservations_seq
    START WITH 1
    INCREMENT BY 1
    NOCACHE
    NOCYCLE;

-- 2. 宿泊予約テーブル作成
CREATE TABLE bookroom_reservations (
    id               NUMBER(19)          DEFAULT bookroom_reservations_seq.NEXTVAL,
    guest_last_name  VARCHAR2(50),
    guest_first_name VARCHAR2(50),
    guest_name       VARCHAR2(120)       NOT NULL,
    phone_number     VARCHAR2(30)        NOT NULL,
    check_in_date    DATE                NOT NULL,
    check_out_date   DATE                NOT NULL,
    guest_count      NUMBER(5)           DEFAULT 1 NOT NULL,
    created_at       TIMESTAMP           DEFAULT CURRENT_TIMESTAMP NOT NULL,
    CONSTRAINT pk_bookroom_reservations PRIMARY KEY (id),
    CONSTRAINT chk_bookroom_dates CHECK (check_out_date > check_in_date),
    CONSTRAINT chk_bookroom_guest_count CHECK (guest_count >= 1)
);

-- 3. 日付範囲照会用インデックス
CREATE INDEX idx_bookroom_res_dates
    ON bookroom_reservations (check_in_date, check_out_date);

-- 4. 論理コメント
COMMENT ON TABLE  bookroom_reservations                  IS 'BookRoom 宿泊予約情報テーブル';
COMMENT ON COLUMN bookroom_reservations.id               IS '予約ID (bookroom_reservations_seq.NEXTVAL)';
COMMENT ON COLUMN bookroom_reservations.guest_last_name  IS '宿泊客 姓';
COMMENT ON COLUMN bookroom_reservations.guest_first_name IS '宿泊客 名';
COMMENT ON COLUMN bookroom_reservations.guest_name       IS '宿泊客氏名（フルネーム）';
COMMENT ON COLUMN bookroom_reservations.phone_number    IS '電話番号';
COMMENT ON COLUMN bookroom_reservations.check_in_date   IS 'チェックイン日';
COMMENT ON COLUMN bookroom_reservations.check_out_date  IS 'チェックアウト日';
COMMENT ON COLUMN bookroom_reservations.guest_count      IS '宿泊人数';
COMMENT ON COLUMN bookroom_reservations.created_at       IS '登録日時';

-- 5. 日別宿泊人数上限設定テーブル
CREATE TABLE bookroom_daily_capacity (
    target_date  DATE        NOT NULL,
    max_guests   NUMBER(5)   NOT NULL,
    updated_at   TIMESTAMP   DEFAULT CURRENT_TIMESTAMP NOT NULL,
    CONSTRAINT pk_bookroom_daily_capacity PRIMARY KEY (target_date),
    CONSTRAINT chk_bookroom_max_guests CHECK (max_guests >= 0)
);

COMMENT ON TABLE  bookroom_daily_capacity             IS 'BookRoom 日別宿泊人数上限設定テーブル';
COMMENT ON COLUMN bookroom_daily_capacity.target_date IS '対象日';
COMMENT ON COLUMN bookroom_daily_capacity.max_guests  IS '宿泊上限人数 (0は受入停止)';
COMMENT ON COLUMN bookroom_daily_capacity.updated_at  IS '更新日時';
