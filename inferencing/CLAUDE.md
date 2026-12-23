# inferencing

- Parity tests must pass before any change to the model or the engine is done.
- The tolerance is `1e-6 * max(1, |value|)`, against the exported model with BatchNorm folded. With log-mel, parity is checked in parts, each with its own limit ([ADR 0002](../docs/project/adr/0002-safetensors-weights.md)).
- Run `just fixtures` to regenerate the parity fixture; `just check` fails on a stale one.
- Keep the engine free of ONNX Runtime, tract, burn and candle; `just guard-engine` checks it.
