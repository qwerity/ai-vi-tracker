/// Tables are created idempotently on every open.
pub const SCHEMA: &str = "
CREATE TABLE IF NOT EXISTS videos (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    path TEXT NOT NULL,
    status TEXT NOT NULL,
    stage TEXT NOT NULL DEFAULT '',
    error TEXT,
    duration REAL,
    created_at INTEGER NOT NULL,
    width INTEGER,
    height INTEGER,
    mode TEXT
);
CREATE TABLE IF NOT EXISTS shots (
    video_id TEXT NOT NULL REFERENCES videos(id) ON DELETE CASCADE,
    idx INTEGER NOT NULL,
    t_start REAL NOT NULL,
    t_end REAL NOT NULL,
    PRIMARY KEY (video_id, idx)
);
CREATE TABLE IF NOT EXISTS events (
    video_id TEXT NOT NULL REFERENCES videos(id) ON DELETE CASCADE,
    idx INTEGER NOT NULL,
    shot INTEGER NOT NULL,
    t_start REAL NOT NULL,
    t_end REAL NOT NULL,
    body TEXT NOT NULL,
    PRIMARY KEY (video_id, idx)
);
CREATE TABLE IF NOT EXISTS seconds (
    video_id TEXT NOT NULL REFERENCES videos(id) ON DELETE CASCADE,
    position INTEGER NOT NULL,
    second INTEGER NOT NULL,
    shot INTEGER NOT NULL,
    t_start REAL NOT NULL,
    t_end REAL NOT NULL,
    active INTEGER NOT NULL,
    model TEXT NOT NULL,
    frames TEXT NOT NULL,
    description TEXT NOT NULL,
    PRIMARY KEY (video_id, position)
);
CREATE TABLE IF NOT EXISTS usage (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    video_id TEXT NOT NULL REFERENCES videos(id) ON DELETE CASCADE,
    kind TEXT NOT NULL,
    step TEXT NOT NULL,
    tool TEXT NOT NULL,
    seconds REAL NOT NULL,
    calls INTEGER NOT NULL,
    input_tokens INTEGER NOT NULL,
    output_tokens INTEGER NOT NULL,
    cost_micros INTEGER NOT NULL,
    created_at INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS investigations (
    slug TEXT PRIMARY KEY,
    position INTEGER NOT NULL,
    body TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS settings (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE VIRTUAL TABLE IF NOT EXISTS seconds_fts USING fts5(
    video_id UNINDEXED,
    position UNINDEXED,
    body,
    tokenize = 'porter unicode61'
);
";
