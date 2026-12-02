# Frozen MTEB evaluation artifact

`mp_hdc_v45.npz` is the immutable converted artifact used by the MP-HDC
MTEB integration. It contains the released model in the CPU-native runtime
format and uses the paper's active profile:

- five trained planes in the source model;
- active weights `[1, 2, 0, 0, 0]`;
- active planes 1 and 2 only;
- 1,024 cells and 3,072 cosine-equivalent dense dimensions;
- query length 32 and passage length 192.

SHA-256: `0d7ea5ed61e1fe1c31f6d51f3e4f1597f3cb2bd9cda0aeb8bfcd02f4677e8f2f`

Source checkpoint SHA-256:
`7836d030dd5993a69ad707afeb8e1e5b77ea4ecc495648f770e39d965cefbfc3`

Source tokenizer SHA-256:
`e67e803f624fb4d67dea1c730d06e1067e1b14d830e2c2202569e3ef0f70bb50`

This artifact is for reproducible evaluation. It does not change the trained
weights or claim official MTEB leaderboard status by itself.
