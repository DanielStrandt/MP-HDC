# Frozen MTEB evaluation artifact

mp_hdc_v45.npz is the immutable converted artifact used by the MP-HDC
MTEB integration. It contains the released model in the CPU-native runtime
format and uses this active profile:

- active weights [1, 2, 0, 0, 0];
- active planes 1 and 2 only;
- 1,024 cells and 3,072 cosine-equivalent dense dimensions;
- query length 32 and passage length 192.

SHA-256: 0d7ea5ed61e1fe1c31f6d51f3e4f1597f3cb2bd9cda0aeb8bfcd02f4677e8f2f

This artifact is for reproducible evaluation. It does not claim official MTEB
leaderboard status by itself.
