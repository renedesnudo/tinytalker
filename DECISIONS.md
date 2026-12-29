| Date | Setting | Value | Why | If changed |
|---|---|---|---|---|
| 2026-12-28 | Characters | 96 | English only, no accents | Retrain |
| 2026-12-28 | COORDS | 16 | Enough for 96 characters | Retrain |
| 2026-12-28 | WINDOW | 32 | Small and cheap to start | Retrain |
| 2026-12-28 | UNITS | 256 | Starting guess | Retrain |
| 2026-12-28 | STEPS / BATCH | 50 / 64 | Fast replies | Keeps weights |
| 2026-12-28 | Learning rate | 0.001 | Common default | Keeps weights |
| 2026-12-28 | Learns from | My messages only | Avoids learning its own gibberish | Keeps weights |