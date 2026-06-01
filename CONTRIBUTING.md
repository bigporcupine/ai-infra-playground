# Contributing

Thanks for helping make AI inference systems easier to learn.

## Development

```bash
make install
make test
make playground
```

## Principles

- Keep the default experience local-first and friendly to macOS laptops.
- Label metrics as simulated, estimated, or measured.
- Prefer small, inspectable experiments over opaque demos.
- Keep Docker optional.
- Add focused tests for formulas and API behavior.

## Adding a Lab

Create a numbered directory under `labs/` with a `README.md`. Describe the
concept, learning goals, controls, metrics, and whether the lab uses a
simulation or a real backend. Add an API route or backend adapter only when the
lab needs it.

