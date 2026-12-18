# Changelog

<!-- scriv-insert-here -->

<a id='changelog-2026.12.18'></a>
## Changes in release "2026.12.18"

An enhancement and bug fix release.

### API

- A directory store opened with `mode="w"` or `mode="a"` raises `ValueError`
  if its suffix has `*`, `?` or `[` in it, such as `fasta*`. A wildcard
  suffix only works for reading. Writing under one stored files with the
  wildcard characters in their names. A leading `*.`, as in `*.fasta`, is still
  stripped and accepted.

- A directory store now raises `ValueError` if given `limit` in any mode but
  `"r"`, as a SQLite store already did. A writable store with a limit could
  overwrite a record in append mode because the limit hid it.

### Enhancements

- Data stores have a `drop()` method that removes a record, completed or not,
  together with its checksum. It needs a store opened with `mode="w"` and
  raises `KeyError` for an identifier with no record unless `missing_ok=True`.
  A zipped store refuses it, and a data store class that does not provide it
  warns and changes nothing.

- `summary_logs` now shows a log it cannot parse, such as one not written by
  scitrack, with an empty string for each field it lacks. One such log used to
  make `summary_logs` raise for the whole store.

### Bug fixes

- Functions and methods decorated with `deprecated_args` now keep their
  argument and return types for type checkers, instead of becoming `Any`. As a
  result, mypy now reports `call-arg` on a call that still passes a renamed or
  discontinued argument. The call still works at run time and still warns.

- `drop_not_completed()` refuses a read-only store with `OSError`. A read-only
  directory store used to delete the records, and a read-only SQLite store
  raised a database error.
- `drop_not_completed()` keeps an older `md5/<name>.txt` checksum that belongs
  to a completed record hidden by `limit`, instead of deleting it.
- In a directory store with a suffix of your own such as `custom.data`,
  `write(unique_id="abc.custom.data")` stores `abc.custom.data` rather than
  `abc.custom.custom.data`, and its not-completed record is
  `not_completed/abc.json` rather than `not_completed/abc.custom.json`.

- A rerun of `apply_to()` into a directory store skips an input that failed on
  an earlier run, as it already did for a SQLite store. `"brca1" in dstore` is
  now True when `brca1` has a completed or a not-completed record.
- In `mode="a"` a directory store refuses to write a failure beside a
  completed record, or a completed record over a failure, as a SQLite store
  already did.
- In `mode="w"` a failure written over a completed record replaces it, so an
  input is always one record. A SQLite store used to keep the row marked
  completed, so the failure was read back as a result. A directory store used
  to keep both files.
- Opening a SQLite store read-only closes its connection when the file is not
  a valid store, rather than leaving it open behind the error.

- A SQLite data store now keeps every log a session writes. A second
  `write_log` call with a new name used to replace the first log. Writing a
  name that is already in the store replaces that log, as in a directory
  store.

- In append mode, `write_log` now refuses to overwrite a log that is already
  in the store, as append mode does for records. A directory store used to
  overwrite it silently. A SQLite store checked the name against the records
  instead of the logs, so it refused a log named like a record and let
  through one named like an existing log.

- In a directory store opened with a wildcard suffix such as `fasta*`, `in`
  finds a record by its name or stem. `"brca1" in dstore` is `True` when
  `brca1.fasta` or `brca1.fasta.gz` is there. It used to look for a file
  literally named `brca1.fasta*` and always answered `False`.

- A directory store now finds an input whose name ends in `.json` or `.log`.
  After `write_not_completed(unique_id="nc1.json", ...)`, or a `write` that
  stored `nc1.json` as `nc1.fasta`, `"nc1.json" in dstore` used to be False.

- A SQLite store opened with `mode="r"` written as a string now accepts
  `limit`. It used to raise `ValueError`.

- `app.as_completed()` no longer keeps every result in memory until the run
  ends. A result is freed once the caller has dropped it, whether the app runs
  serially, on threads, or on worker processes. Running over 2000 files used to
  grow the main process by 899 MB, and now grows it by 5 MB.
- A result sent back from a worker process no longer carries a list of every
  record in its data store. For a store of 2000 records each result was 56 KB,
  and is now under 1 KB.
- `atomic_write` frees its closed file as soon as the caller drops it, rather
  than waiting for Python's cycle collector. Writing many gzipped files used to
  hold hundreds of megabytes on the free-threaded build.
- Closing an `atomic_write` a second time now does nothing. It used to delete
  the file the first close had written.

### API changes

- `drop_not_completed()` needs a store opened with `mode="w"`, as `drop()`
  already did. A store in `mode="a"` never changes or removes a record. To
  retry failed inputs, open the store with `mode="w"`, call
  `drop_not_completed()`, close it, then rerun against the store in
  `mode="a"`.

Minor testing issue used by Debian distribution fixed.

<a id='changelog-2026.10.26'></a>
## Changes in release "2026.10.26"

### Contributors

- @GavinHuttley
- Thanks to @sanvila for reporting the test failures on single-CPU machines, and for the patch that fixed them.

### Bug fixes

- Threading backend tests that ask for two workers are now skipped on single-CPU machines.

<a id='changelog-2026.10.12'></a>
## Changes in release "2026.10.12"

Minor bug fix and including py 3.15.

### API

- `iter_splitlines` and `iter_line_blocks` take an `encoding` argument. When it is given the file is decoded with it, instead of the encoding `open_` would choose.

### Bug fixes

- `open_` and `iter_splitlines` read a file whose start is valid UTF-8 as UTF-8. They no longer depend on charset-normalizer's guess, which from 3.5.2 misread some CJK text.

- `open_` and `iter_splitlines` read a local file that starts with a UTF-16 or UTF-32 byte order mark in the encoding the mark names. charset-normalizer misread UTF-16 CJK text with a mark. A text file that starts with these bytes but is not UTF-16 or UTF-32 is now decoded as one, giving wrong text or a decoding error, so pass `encoding=` for such a file.

<a id='changelog-2026.10.2'></a>
## Changes in release "2026.10.2"

### API

- A writer's own `id_from_source` now names the records it writes. Before,
  `__call__`, `apply_to` and `as_completed` always used the global
  `get_id_from_source()` and ignored the writer's own setting. A custom
  extractor must be picklable under `parallel=True`, and `apply_to` uses it
  to work out which records are already done.

### Contributors

- @GavinHuttley

### Enhancements

- Apps now record which constructor arguments were passed explicitly,
  separately from the ones that took their defaults.
- When a SQLite store's lock is refused, the message now says who holds it:
  this thread, another thread in this process, or another process. For the
  first two, it suggests reusing or closing the open store instead of
  `unlock(force=True)`.

### Bug fixes

- Member ids are spelled with `/` on every platform, including Windows. This
  covers SQLite log ids too.
- Passing `id_from_source` to `as_completed` or `apply_to` no longer leaks
  into later calls. Re-composing an applied writer no longer raises
  `TypeError`.
- Calling `lock()` on a store that already holds its lock no longer fails.

### Documentation

- Added a vendor-neutral scinexus agent skill (`skills/scinexus/SKILL.md`)
  with reference files on pipelines, IO and extending.
- The docs site now publishes the skill at the standard
  `.well-known/agent-skills/` paths.
- Improved the wording of the parallel-usage docs and the developer docs.

<!-- scriv-end-here -->

## Differences from cogent3

Changes from the original cogent3 app infrastructure.

### New Features

- Standalone package extracted from `cogent3.app` — no cogent3 dependency required.
- Generic base classes `AppBase[T, R]`, `ComposableApp[T, R]`, and `WriterApp[T, R]` that apps can inherit from directly as an alternative to the `@define_app` decorator. Type checkers can resolve types through class inheritance without a plugin.
- mypy plugin (`scinexus._mypy_plugin`) for correct type inference of `@define_app` decorated classes. Synthesises the `__call__` return type as `R | NotCompleted`.
- `check_data_type` attribute on apps — a settable property to toggle runtime input type checking on or off. Disabling can speed up execution and simplify debugging.
- `NotCompletedType` enum (`ERROR`, `FAIL`, `BUG`) for categorising failure types, replacing bare strings.
- `set_summary_display()` / `get_summary_display()` — a module-level registry allowing downstream packages (e.g. cogent3) to register custom display functions for data store summary methods (`describe`, `summary_logs`, `summary_not_completed`, `summary_citations`, `validate`).
- `citations` and `bib` properties on apps for tracking software citations via the `citeable` library. Citations propagate through composed pipelines.
- Pluggable parallel backends -- choose between stdlib multiprocessing, loky, or MPI via `set_parallel_backend()`.
- Pluggable progress bars -- use `tqdm` or `rich` via the `Progress` protocol and `set_default_progress()`.
- `set_id_from_source()` / `get_id_from_source()` -- register a custom function for extracting storage identifiers from data.
- `apply_to()` accepts `logger=False` to disable log file creation.

### Enhancements

- App composition (`+`) now makes shallow copies of the right-hand operand. Composed pipelines no longer share mutable state.
- Composition-time type compatibility checking via `check_type_compatibility()` — catches type mismatches when apps are composed with `+`, before any data is processed.
- Data store summary methods (`describe`, `summary_logs`, etc.) return `list[dict]` or `dict` instead of cogent3 `Table` objects. Custom display can be restored via `set_summary_display()`.
- All modules pass mypy strict type checking.
- `StrOrBytes` type alias replaced with `str | bytes` throughout.
- Inline `assert` statements replaced with explicit `ValueError` / `TypeError` raises.
- Type-hint-related imports moved under `TYPE_CHECKING` for lighter runtime import overhead.
- `max_workers` below 1 is refused by the local backends with a message naming the value, where it previously reached the executor and surfaced that library's own error. `max_workers=0` was a silent synonym for `None` and is now an error, and a `bool` raises `TypeError` where `True` previously asked for one worker, so `None` is the only way to ask for one worker per CPU. The MPI backend is unchanged and still reads `0` as one worker.
- `chunksize` follows the same rule as `max_workers`: below 1 raises `ValueError` and a `bool` raises `TypeError`, where `0` and `False` previously meant "no preference" and `True` asked for one item per chunk. Every call that accepts the argument now checks it, including the ones that go on to ignore it — only `imap` on the process and MPI backends chunks the work by it, since `as_completed` submits one task per item and a thread pool has no per-item transport cost to amortise.
- A writable `DataStoreSqlite` is created only by the master process, matching `DataStoreDirectory`, which has always returned early off the master. Construction off the master still succeeds, and the first read or write that reaches a database which does not exist, or a file carrying no schema, now raises `OSError` instead of creating the database and its tables. So an app that opens a writable store of its own inside a worker no longer works, as it already did not for a directory store. Using a store the master made is unchanged, and an in-memory store is exempt: it has no file to race over, so refusing would remove it outright for no gain.
- `open_()` takes a bare `"r"` or `"w"` as text for every suffix, matching builtin `open` rather than `gzip`, `bz2` and `lzma`, which take a bare mode as binary. Previously `open_(path, "w")` on a `.gz` gave a binary handle and `open_(path, "r")` raised. Use `"rb"` or `"wb"` for bytes. This also applies to `atomic_write`, whose mode defaults to `"w"`.
- A writer constructed with an `id_from_source` argument now names records with it. Calling the app, `apply_to()` and `as_completed()` all consult it before the function registered through `set_id_from_source()`, so a writer that takes its own callable is no longer overruled by the framework. Passing `id_from_source=` to `apply_to()` or `as_completed()`, or `identifier=` to the call, still wins over both. Only a writer is consulted, since `id_from_source` means whatever its author chose on any other app type. The user provided function must be picklable to run under `parallel=True`.
- `id_from_source` passed to `apply_to()` or `as_completed()` is a setting on the app rather than a one-off. It applies to later calls of either method until another is given, and on a writer to calling the app as well, and it outranks the `id_from_source` a writer was constructed with.

### Deprecated

- `ComposableApp.disconnect()` — discontinued, will be removed in version 2026.9. No longer required since composition uses shallow copies.
