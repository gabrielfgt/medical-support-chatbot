-- Schema mínimo para simular prontuário hospitalar.
-- Todos os dados populados pelo seed.py são sintéticos / anonimizados.

PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS patients (
    id                  TEXT PRIMARY KEY,            -- ex.: P001, P002...
    name                TEXT NOT NULL,
    dob                 DATE NOT NULL,
    sex                 TEXT CHECK (sex IN ('F','M','O')) NOT NULL,
    allergies           TEXT,                        -- CSV simples
    chronic_conditions  TEXT,                        -- CSV simples
    created_at          DATETIME DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS exams (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    patient_id    TEXT NOT NULL REFERENCES patients(id) ON DELETE CASCADE,
    exam_type     TEXT NOT NULL,
    requested_at  DATE NOT NULL,
    status        TEXT NOT NULL CHECK (status IN ('pending','done','cancelled')),
    result        TEXT,
    critical      INTEGER NOT NULL DEFAULT 0 CHECK (critical IN (0,1))
);
CREATE INDEX IF NOT EXISTS idx_exams_patient_status ON exams(patient_id, status);

CREATE TABLE IF NOT EXISTS prescriptions (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    patient_id      TEXT NOT NULL REFERENCES patients(id) ON DELETE CASCADE,
    drug            TEXT NOT NULL,
    dose            TEXT NOT NULL,
    prescribed_by   TEXT NOT NULL,
    prescribed_at   DATE NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_prescriptions_patient ON prescriptions(patient_id);

CREATE TABLE IF NOT EXISTS alerts (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    patient_id  TEXT NOT NULL REFERENCES patients(id) ON DELETE CASCADE,
    severity    TEXT NOT NULL CHECK (severity IN ('low','medium','high','critical')),
    message     TEXT NOT NULL,
    created_at  DATETIME DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS idx_alerts_patient ON alerts(patient_id);

CREATE TABLE IF NOT EXISTS audit_log (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id     TEXT NOT NULL,
    ts         DATETIME NOT NULL,
    node       TEXT NOT NULL,
    payload    TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_audit_run ON audit_log(run_id);
