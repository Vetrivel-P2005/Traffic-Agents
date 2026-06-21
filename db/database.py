import sqlite3
import os
from datetime import datetime

DB_PATH = os.path.join(os.path.dirname(__file__), "trafficlens.db")

def init_db():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("""
        CREATE TABLE IF NOT EXISTS violations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            plate TEXT,
            violation_type TEXT,
            confidence REAL,
            risk_level TEXT,
            risk_reason TEXT,
            location TEXT,
            timestamp TEXT,
            image_path TEXT,
            challan_path TEXT
        )
    """)
    conn.commit()
    conn.close()

def log_violation(plate, violation_type, confidence, risk_level, risk_reason,
                  location="Unknown", image_path="", challan_path=""):
    init_db()
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("""
        INSERT INTO violations
        (plate, violation_type, confidence, risk_level, risk_reason, location, timestamp, image_path, challan_path)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (plate, violation_type, confidence, risk_level, risk_reason,
          location, datetime.now().strftime("%Y-%m-%d %H:%M:%S"), image_path, challan_path))
    conn.commit()
    conn.close()

def lookup_offender(plate: str) -> dict:
    init_db()
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("SELECT * FROM violations WHERE plate = ? ORDER BY timestamp DESC", (plate,))
    rows = c.fetchall()
    conn.close()
    history = []
    for row in rows:
        history.append({
            "id": row[0], "plate": row[1], "violation_type": row[2],
            "confidence": row[3], "risk_level": row[4],
            "timestamp": row[7]
        })
    return {"plate": plate, "total_violations": len(history), "history": history}

def get_all_violations() -> list:
    init_db()
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("SELECT * FROM violations ORDER BY timestamp DESC")
    rows = c.fetchall()
    conn.close()
    return [{"id": r[0], "plate": r[1], "violation_type": r[2], "confidence": r[3],
             "risk_level": r[4], "risk_reason": r[5], "location": r[6],
             "timestamp": r[7]} for r in rows]
