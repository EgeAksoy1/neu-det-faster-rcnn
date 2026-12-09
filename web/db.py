from contextlib import contextmanager
from typing import Any

import psycopg2
from psycopg2.extras import Json, RealDictCursor

from config import Config


@contextmanager
def get_conn():
    """Neon PostgreSQL bağlantısını güvenli şekilde açar, commit/rollback yapar ve kapatır."""
    if not Config.DATABASE_URL:
        raise RuntimeError("DATABASE_URL environment variable is not set.")

    conn = psycopg2.connect(Config.DATABASE_URL)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db() -> None:
    """Gerekli kullanıcı ve tarama geçmişi tablolarını yoksa oluşturur."""
    schema_sql = """
    CREATE TABLE IF NOT EXISTS users (
        id SERIAL PRIMARY KEY,
        email VARCHAR(255) UNIQUE NOT NULL,
        password_hash VARCHAR(255) NOT NULL,
        created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
    );

    CREATE TABLE IF NOT EXISTS scans (
        id SERIAL PRIMARY KEY,
        user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
        original_filename VARCHAR(255) NOT NULL,
        original_image_url TEXT NOT NULL,
        result_image_url TEXT NOT NULL,
        original_public_id TEXT,
        result_public_id TEXT,
        detections_json JSONB NOT NULL,
        defect_count INTEGER NOT NULL DEFAULT 0,
        score_threshold REAL NOT NULL DEFAULT 0.50,
        inference_ms REAL NOT NULL DEFAULT 0.0,
        created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
    );

    CREATE INDEX IF NOT EXISTS idx_scans_user_created
        ON scans(user_id, created_at DESC);
    """
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(schema_sql)


def create_user(email: str, password_hash: str) -> dict[str, Any]:
    """Yeni kullanıcı kaydı oluşturur."""
    sql = """
    INSERT INTO users (email, password_hash)
    VALUES (%s, %s)
    RETURNING id, email, created_at;
    """
    with get_conn() as conn:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute(sql, (email.strip().lower(), password_hash))
            return dict(cur.fetchone())


def get_user_by_email(email: str) -> dict[str, Any] | None:
    """E-posta adresine göre kullanıcı bilgilerini getirir."""
    sql = "SELECT id, email, password_hash, created_at FROM users WHERE email = %s;"
    with get_conn() as conn:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute(sql, (email.strip().lower(),))
            row = cur.fetchone()
            return dict(row) if row else None


def get_user_by_id(user_id: int) -> dict[str, Any] | None:
    """Kullanıcı ID'sine göre oturum bilgilerini getirir."""
    sql = "SELECT id, email, created_at FROM users WHERE id = %s;"
    with get_conn() as conn:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute(sql, (user_id,))
            row = cur.fetchone()
            return dict(row) if row else None


def create_scan(
    user_id: int,
    original_filename: str,
    original_image_url: str,
    result_image_url: str,
    original_public_id: str | None,
    result_public_id: str | None,
    detections: list[dict[str, Any]],
    score_threshold: float,
    inference_ms: float,
) -> dict[str, Any]:
    """Tamamlanan tarama sonucunu ve Cloudinary görsel bağlantılarını kaydeder."""
    sql = """
    INSERT INTO scans (
        user_id,
        original_filename,
        original_image_url,
        result_image_url,
        original_public_id,
        result_public_id,
        detections_json,
        defect_count,
        score_threshold,
        inference_ms
    )
    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
    RETURNING *;
    """
    with get_conn() as conn:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute(
                sql,
                (
                    user_id,
                    original_filename,
                    original_image_url,
                    result_image_url,
                    original_public_id,
                    result_public_id,
                    Json(detections),
                    len(detections),
                    score_threshold,
                    inference_ms,
                ),
            )
            return dict(cur.fetchone())


def get_user_scans(user_id: int, limit: int = 50) -> list[dict[str, Any]]:
    """Kullanıcının geçmiş taramalarını en yeniden en eskiye sıralı döndürür."""
    sql = """
    SELECT
        id,
        user_id,
        original_filename,
        original_image_url,
        result_image_url,
        detections_json,
        defect_count,
        score_threshold,
        inference_ms,
        created_at
    FROM scans
    WHERE user_id = %s
    ORDER BY created_at DESC
    LIMIT %s;
    """
    with get_conn() as conn:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute(sql, (user_id, limit))
            return [dict(row) for row in cur.fetchall()]


def delete_scan(scan_id: int, user_id: int) -> dict[str, Any] | None:
    """Yalnızca ilgili kullanıcıya ait taramayı siler ve Cloudinary temizliği için ID'leri döndürür."""
    sql = """
    DELETE FROM scans
    WHERE id = %s AND user_id = %s
    RETURNING id, original_public_id, result_public_id;
    """
    with get_conn() as conn:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute(sql, (scan_id, user_id))
            row = cur.fetchone()
            return dict(row) if row else None