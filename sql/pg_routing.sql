-- Postgres = OLTP / identity + notification routing.
-- Run after wiping the redundant mirror tables.

-- ── Drop redundant CH-mirror tables ──────────────────────────────────────────
DROP TABLE IF EXISTS alert_log    CASCADE;
DROP TABLE IF EXISTS alerts       CASCADE;
DROP TABLE IF EXISTS events       CASCADE;
DROP TABLE IF EXISTS alert_rules  CASCADE;

-- ── caregivers: who can be contacted ─────────────────────────────────────────
CREATE TABLE IF NOT EXISTS caregivers (
    caregiver_id  serial PRIMARY KEY,
    full_name     text  NOT NULL,
    relationship  text,                  -- 'daughter', 'son', 'aide', 'neighbor'
    phone         text,
    email         text,
    created_at    timestamptz DEFAULT now()
);

-- ── residents: extend existing table ─────────────────────────────────────────
ALTER TABLE residents
    ADD COLUMN IF NOT EXISTS dob date,
    ADD COLUMN IF NOT EXISTS conditions text[],
    ADD COLUMN IF NOT EXISTS primary_caregiver_id int REFERENCES caregivers(caregiver_id);

-- ── notification_routes: who-to-call rules per severity ──────────────────────
CREATE TABLE IF NOT EXISTS notification_routes (
    route_id      serial PRIMARY KEY,
    resident_id   text NOT NULL REFERENCES residents(person_id) ON DELETE CASCADE,
    caregiver_id  int  NOT NULL REFERENCES caregivers(caregiver_id) ON DELETE CASCADE,
    severity      text NOT NULL,        -- 'alert' | 'notice'
    priority      int  NOT NULL,        -- 1 = call first
    channel       text NOT NULL,        -- 'call' | 'sms' | 'email'
    UNIQUE (resident_id, caregiver_id, severity)
);

-- ── dispatch_log: audit trail of who was notified for which alert ────────────
CREATE TABLE IF NOT EXISTS dispatch_log (
    dispatch_id   bigserial PRIMARY KEY,
    resident_id   text NOT NULL,
    caregiver_id  int  NOT NULL,
    severity      text NOT NULL,
    channel       text NOT NULL,
    ch_alert_ts   timestamptz NOT NULL, -- the CH alert row this corresponds to
    dispatched_at timestamptz DEFAULT now(),
    acknowledged  boolean DEFAULT false,
    ack_at        timestamptz
);

CREATE INDEX IF NOT EXISTS dispatch_log_resident_ts_idx
    ON dispatch_log (resident_id, dispatched_at DESC);

-- ── Seed caregivers + routes for the demo ────────────────────────────────────
INSERT INTO caregivers (full_name, relationship, phone, email) VALUES
    ('Sarah Hayes',  'daughter',      '+1-415-555-0142', 'sarah.hayes@example.com'),
    ('Maria Ortiz',  'in_home_aide',  '+1-415-555-0190', 'maria.ortiz@example.com'),
    ('Dr. Chen',     'primary_care',  '+1-415-555-0177', 'chen@example.com')
ON CONFLICT DO NOTHING;

-- Wire Eleanor's profile to her primary caregiver (Sarah)
UPDATE residents
SET    dob = DATE '1948-03-15',
       conditions = ARRAY['osteoporosis','mild_dementia'],
       primary_caregiver_id = (SELECT caregiver_id FROM caregivers WHERE full_name='Sarah Hayes')
WHERE  person_id = 'eleanor';

-- Routes for Eleanor
INSERT INTO notification_routes (resident_id, caregiver_id, severity, priority, channel) VALUES
    ('eleanor', (SELECT caregiver_id FROM caregivers WHERE full_name='Sarah Hayes'),  'alert',  1, 'call'),
    ('eleanor', (SELECT caregiver_id FROM caregivers WHERE full_name='Maria Ortiz'),  'alert',  2, 'sms'),
    ('eleanor', (SELECT caregiver_id FROM caregivers WHERE full_name='Dr. Chen'),     'alert',  3, 'email'),
    ('eleanor', (SELECT caregiver_id FROM caregivers WHERE full_name='Sarah Hayes'),  'notice', 1, 'email')
ON CONFLICT DO NOTHING;
