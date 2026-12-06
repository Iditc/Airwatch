# AirWatch — Project Rules

## Language
- Code, comments, git messages, and PR descriptions: English
- Dashboard UI may include Hebrew labels

## API tokens and secrets
- NEVER embed tokens in URL strings. Use httpx `params=` kwarg for query parameters.
- Redact tokens from error messages: on `HTTPStatusError`, rebuild the message with `str(exc.request.url).split("?")[0]`.
- Suppress httpx/httpcore loggers to WARNING — INFO level logs the full request URL including tokens.
- `.env` is in `.gitignore`. Never commit secrets.

## SQLite connections
- Always wrap connections with `contextlib.closing()` or `try/finally conn.close()`.
- Use `check_same_thread=False` when connections are shared across threads (e.g. FastAPI).
- Use `?mode=ro` (read-only) for retrieval/query connections.

## File I/O
- Always pass `encoding="utf-8"` to `read_text()`, `write_text()`, and `open()`.
- Use `TemporaryDirectory` + atomic replace for writes that must not leave partial files.

## External data validation
- Never trust data from external APIs. Wrap per-row parsing in try/except and skip bad rows.
- Check `isinstance(data, list)` before calling `.extend()` on JSON responses.
- Guard against `None` values before indexing (e.g. `coords[0]`) or calling methods (e.g. `.get()`).
- Check list length before indexing: `if len(items) > 0` before `items[0]`.

## Falsy values
- Never use `if not x` to check for None when `x` could be `0` or `0.0`. Use `if x is None`.

## After fixing a bug
- Grep the entire codebase for the same pattern before closing the fix.
- Fix all occurrences in the same commit.

## Testing
- Run the full test suite (`pytest`) before declaring a PR ready.
- Tests must not depend on the current date — use `freezegun` for time-sensitive tests.

## Code review checklist
- Review code logic, not just tests and secrets.
- Check every file that handles external data for missing guards.
- Verify all database connections have cleanup paths.
