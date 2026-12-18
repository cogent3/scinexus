from __future__ import annotations

import contextlib
import glob
import inspect
import json
import re
import reprlib
from abc import ABC, abstractmethod
from collections import defaultdict
from enum import Enum
from fnmatch import fnmatchcase
from functools import singledispatch
from io import TextIOWrapper
from pathlib import Path
from typing import TYPE_CHECKING, TypedDict, overload

from scitrack import get_text_hexdigest  # type: ignore[import-untyped]

from scinexus._sync import LockMixin
from scinexus.deserialise import deserialise_object
from scinexus.io_util import get_format_suffixes, open_
from scinexus.parallel import is_master_process

if TYPE_CHECKING:  # pragma: no cover
    from collections.abc import Callable, Iterable, Iterator
    from typing import Any, Self

    from citeable import CitationBase

NOT_COMPLETED_TABLE = "not_completed"
LOG_TABLE = "logs"
MD5_TABLE = "md5"

# used for log files, not-completed results
_special_suffixes = re.compile(r"\.(log|json)$")

CITATIONS_FILE = "bibliography.citations"

# a checksum file is named for the record it belongs to and for which of the
# two kinds that record is. LEGACY is what both kinds shared before, so a
# file still carrying it belongs to a record this store cannot identify
COMPLETED_CHECKSUM = "cmplt"
NOT_COMPLETED_CHECKSUM = "ncmplt"
LEGACY_CHECKSUM = "txt"


class ChecksumMigration(TypedDict):
    """what :meth:`DataStoreDirectory.migrate_checksums` did, and did not

    ``ambiguous`` is a stem both kinds of record carry, so the file cannot
    be attributed. ``orphaned`` is one no record carries. ``superseded`` is
    one whose record already has a checksum under the current name.
    """

    migrated: int
    ambiguous: list[str]
    orphaned: list[str]
    superseded: list[str]


def _member_id(subdir: str, name: str) -> str:
    """the store relative identifier of a record held in subdir

    Parameters
    ----------
    subdir
        directory the record sits in, empty for a completed record
    name
        file name the record is stored under

    Notes
    -----
    An identifier rather than a path, so it is spelled with "/" wherever it
    is composed. Joining with Path would spell it with the separator of the
    platform doing the joining, and a store's members would then read
    not_completed/nc1.json on POSIX and not_completed\\nc1.json on Windows.
    """
    return f"{subdir}/{name}" if subdir else name


def _record_stem(unique_id: str) -> str:
    """the identifier with its format and compression suffixes removed"""
    stem = Path(unique_id).name
    sfx, cmp = get_format_suffixes(stem)
    for part in (cmp, sfx):
        if part:
            stem = stem.removesuffix(f".{part}")
    return stem


def _is_record(name: str, suffix: str) -> bool:
    """whether a file of this name is a record stored under this suffix

    Notes
    -----
    A hidden file is not a record. The suffix may carry a trailing
    wildcard, so the rest is a pattern match, and fnmatchcase because
    Path.glob and fnmatch both fold case on Windows.
    """
    return not name.startswith(".") and fnmatchcase(name, f"*.{suffix}")


def _check_identifier(unique_id: str, stem: str | None = None) -> None:
    """raise if the identifier has nothing to name a record by

    Parameters
    ----------
    unique_id
        identifier as given by the caller
    stem
        the stem the store names the record by, if not the one
        _record_stem gives

    Raises
    ------
    ValueError
        if the stem is blank, or names a hidden file

    Notes
    -----
    A record is named by its stem. Every data store asks this, so the
    same identifier is a record in all of them or in none.
    """
    stem = _record_stem(unique_id) if stem is None else stem
    if stem.strip() and not stem.startswith("."):
        return

    why = "names a hidden file" if stem.strip() else "is blank"
    msg = f"identifier {unique_id!r} names no record: its stem {why}"
    raise ValueError(msg)


def _check_compression(unique_id: str, suffix: str) -> None:
    """raise if the identifier names a compression this suffix does not write

    Parameters
    ----------
    unique_id
        identifier as given by the caller
    suffix
        format suffix the record is about to be stored with

    Raises
    ------
    ValueError
        if the two name different compressions, or the identifier names
        one and the suffix does not
    """
    asked = get_format_suffixes(Path(unique_id).name)[1]
    stored = get_format_suffixes(f"x.{suffix}")[1]
    # naming none is never a conflict: the suffix supplies whatever
    # compression there is, and the identifier is only asked not to
    # contradict it
    if asked is None or asked == stored:
        return

    carries = f".{stored}" if stored else "no compression"
    msg = (
        f"identifier {unique_id!r} names .{asked}, but a record stored "
        f"as .{suffix} carries {carries}"
    )
    raise ValueError(msg)


def _files_named(folder: Path, name: str) -> list[Path]:
    """the file in folder with exactly this name, if there is one"""
    # listed and compared by name because exists() and glob fold case on
    # Windows
    if not folder.is_dir():
        return []
    return [p for p in folder.iterdir() if p.name == name]


def _has_wildcard(suffix: str) -> bool:
    """whether the suffix is a pattern, as _is_record matches it"""
    return any(char in suffix for char in "*?[")


def _checksum_name(unique_id: str, *, completed: bool) -> str:
    """the file a record's checksum is kept in"""
    suffix = COMPLETED_CHECKSUM if completed else NOT_COMPLETED_CHECKSUM
    return f"{_record_stem(unique_id)}.{suffix}"


def _legacy_checksum_name(unique_id: str) -> str:
    """the file a record's checksum was kept in before the kinds were named"""
    return f"{_record_stem(unique_id)}.{LEGACY_CHECKSUM}"


NoneType = type(None)


class Mode(Enum):
    r = "r"
    w = "w"
    a = "a"


APPEND = Mode.a
OVERWRITE = Mode.w
READONLY = Mode.r

# Summary display registry
_summary_display_func: Callable[..., Any] | None = None

# Unique-ID extractor registry
_id_from_source_func: Callable[..., Any] | None = None


def set_summary_display(func: Callable[..., Any] | None) -> None:
    """Set the function used to display data store summaries.

    Parameters
    ----------
    func
        A callable with signature ``func(data, *, name) -> Any`` where
        *data* is a ``dict`` or ``list[dict]`` and *name* identifies the
        summary method (e.g. ``"describe"``). Pass ``None`` to clear.
    """
    global _summary_display_func  # noqa: PLW0603
    _summary_display_func = func


def get_summary_display() -> Callable[..., Any] | None:
    """Return the currently registered summary display function, or ``None``."""
    return _summary_display_func


def _apply_summary_display(data: Any, *, name: str) -> Any:
    if _summary_display_func is not None:
        return _summary_display_func(data, name=name)
    return data


def _summary_property(data_method: Callable[..., Any]) -> property:
    """Create a property that delegates to a protected data method and applies display.

    The *data_method* should be a method defined on ``DataStoreABC`` (or a
    subclass) whose name starts with ``_``.  Subclasses customise the raw
    data by overriding the ``_``-prefixed method; the public property
    created here handles display wrapping automatically.
    """
    method_name = data_method.__name__
    public_name = method_name.removeprefix("_")

    def fget(self: DataStoreABC) -> Any:
        data = getattr(self, method_name)()
        return _apply_summary_display(data, name=public_name)

    return property(fget, doc=data_method.__doc__)


class DataMemberABC(ABC):
    """Abstract base class for DataMember

    A data member is a handle to a record in a DataStore. It has a reference
    to its data store and a unique identifier.
    """

    @property
    @abstractmethod
    def data_store(self) -> DataStoreABC: ...

    @property
    @abstractmethod
    def unique_id(self) -> str: ...

    def __str__(self) -> str:
        return self.unique_id

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(data_store={self.data_store.source}, unique_id={self.unique_id})"

    def read(self) -> str | bytes:
        return self.data_store.read(self.unique_id)

    def __eq__(self, other: object) -> bool:
        """to check equality of members and check existence of a
        member in a list of members"""
        return isinstance(other, type(self)) and (self.data_store, self.unique_id) == (
            other.data_store,
            other.unique_id,
        )

    @property
    def md5(self) -> str | None:
        return self.data_store.md5(self.unique_id)


class DataStoreABC(LockMixin, ABC):
    """Abstract base class for DataStore"""

    _init_vals: dict[str, Any]
    _completed: list[DataMemberABC]
    _not_completed: list[DataMemberABC]

    def __new__(cls, *args: Any, **kwargs: Any) -> Self:
        obj = object.__new__(cls)

        init_sig = inspect.signature(cls.__init__)
        bargs = init_sig.bind_partial(cls, *args, **kwargs)
        bargs.apply_defaults()
        init_vals = bargs.arguments
        init_vals.pop("self", None)

        obj._init_vals = init_vals
        obj._completed = []
        obj._not_completed = []
        # here rather than __init__ so instances built by __new__ alone,
        # including those pickle reconstructs, still get one
        obj._cache_lock = cls.new_lock()
        return obj

    @property
    @abstractmethod
    def source(self) -> str | Path:
        """string that references connecting to data store, override in subclass constructor"""
        ...

    @property
    @abstractmethod
    def mode(self) -> Mode:
        """string that references datastore mode, override in subclass constructor"""
        ...

    @property
    @abstractmethod
    def limit(self) -> int | None: ...

    def __repr__(self) -> str:
        name = self.__class__.__name__
        construction = ", ".join(f"{k}={v}" for k, v in self._init_vals.items())
        return f"{name}({construction})"

    def __str__(self) -> str:
        members = self.members
        num = len(members)
        name = self.__class__.__name__
        sample = f"{members[:2]}..." if num > 2 else members
        return f"{num}x member {name}(source='{self.source}', members={sample})"

    @overload
    def __getitem__(self, index: int) -> DataMemberABC: ...
    @overload
    def __getitem__(self, index: slice) -> list[DataMemberABC]: ...
    def __getitem__(self, index: int | slice) -> DataMemberABC | list[DataMemberABC]:
        return self.members[index]

    def __len__(self) -> int:
        return len(self.members)

    def __contains__(self, identifier: object) -> bool:
        """whether relative identifier has been stored

        Notes
        -----
        Compared on Path.parts, so a member id composed with either
        separator names the same record. Not Path equality, which is
        case insensitive on Windows and would make ID_0.fasta and
        id_0.fasta one record there and two here.
        """
        if not isinstance(identifier, str):
            return False

        return self._holds(identifier)

    def _holds(self, *member_ids: str) -> bool:
        """whether any of member_ids is exactly the id of a member"""
        wanted = {Path(member_id).parts for member_id in member_ids}
        return any(Path(m.unique_id).parts in wanted for m in self)

    @abstractmethod
    def read(self, unique_id: str) -> str | bytes: ...

    def close(self) -> None:
        """release whatever the store holds open

        Notes
        -----
        Does nothing for a store that holds nothing, which is every one but
        :class:`DataStoreSqlite`. It is defined here so a caller can close
        what :func:`open_data_store` returned without knowing which backend
        it got.
        """

    @staticmethod
    def _append_once(
        current: list[DataMemberABC],
        member: DataMemberABC,
    ) -> None:
        """record a just-written member in the cache, at most once

        Parameters
        ----------
        current
            the cached list as it stands now
        member
            the member to record
        """
        # current already holds an equal member when a scan in the gap
        # between the file landing on disk and this call published one, and
        # when the record is being written a second time. only the first
        # rebinds the list, so identity cannot stand in for the O(n) test
        if member not in current:
            current.append(member)

    def _refuse_readonly(self) -> None:
        if self.mode is READONLY:
            msg = "datastore is readonly"
            raise OSError(msg)

    def _check_droppable(self) -> None:
        if self.mode is not OVERWRITE:
            msg = 'dropping a record removes it from the store, which needs mode="w"'
            raise OSError(msg)

    def _check_writable(self, *member_ids: str) -> None:
        self._refuse_readonly()
        if self.mode is APPEND and self._holds(*member_ids):
            msg = "cannot overwrite existing record in append mode"
            raise OSError(msg)

    def _check_log_writable(self, name: str) -> None:
        self._refuse_readonly()
        if self.mode is not APPEND:
            return
        member_id = Path(_member_id(LOG_TABLE, name)).parts
        if any(Path(m.unique_id).parts == member_id for m in self.logs):
            msg = "cannot overwrite existing log in append mode"
            raise OSError(msg)

    @abstractmethod
    def write(self, *, unique_id: str, data: str | bytes) -> None:
        self._check_writable(unique_id)

    @abstractmethod
    def write_not_completed(self, *, unique_id: str, data: str | bytes) -> None:
        self._check_writable(unique_id)

    @abstractmethod
    def write_log(self, *, unique_id: str, data: str | bytes) -> None:
        self._check_log_writable(unique_id)

    @property
    def members(self) -> list[DataMemberABC]:
        # one acquisition spanning both, so the halves describe the same
        # moment. write() takes a record out of not_completed and then puts
        # it into completed, so halves read either side of that pair of
        # steps account for it in neither
        with self._cache_lock:
            return self.completed + self.not_completed

    def __iter__(self) -> Iterator[DataMemberABC]:
        yield from self.members

    @property
    @abstractmethod
    def logs(self) -> list[DataMemberABC]: ...

    @property
    @abstractmethod
    def completed(self) -> list[DataMemberABC]: ...

    @property
    @abstractmethod
    def not_completed(self) -> list[DataMemberABC]: ...

    def _summary_logs(self) -> list[dict]:
        """returns a list of dicts summarising log files

        The time is the first line up to its first tab. Any other field the
        log does not hold, as in one not written by scitrack, is an empty
        string.
        """
        rows = []
        for record in self.logs:
            data = record.read()
            if isinstance(data, bytes):
                text = data.decode("utf-8", errors="replace")
            else:
                text = str(data)
            lines = text.splitlines() or [""]
            first = lines.pop(0).split("\t")
            row = {"time": first[0], "name": record.unique_id}
            key: str | None = None
            mapped: dict[str, str] = {}
            for line in lines:
                parts = line.split("\t")[-1].split(" : ", maxsplit=1)
                if len(parts) == 1:
                    # text before any key has no field to belong to
                    if key is not None:
                        mapped[key] += parts[0]
                    continue

                key = parts[0]
                mapped[key] = parts[1]

            row["python_version"] = mapped.get("python", "")
            row["who"] = mapped.get("user", "")
            row["command"] = mapped.get("command_string", "")
            row["composable"] = mapped.get("composable function", "")
            rows.append(row)
        return rows

    summary_logs = _summary_property(_summary_logs)

    def _summary_not_completed(self) -> list[dict]:
        """returns a list of dicts summarising not completed results"""
        return summary_not_completeds(self.not_completed)

    summary_not_completed = _summary_property(_summary_not_completed)

    def _describe(self) -> dict[str, object]:
        num_not_completed = len(self.not_completed)
        num_completed = len(self.completed)
        num_logs = len(self.logs)
        return {
            "completed": num_completed,
            "not_completed": num_not_completed,
            "logs": num_logs,
        }

    describe = _summary_property(_describe)

    @abstractmethod
    def drop_not_completed(self, *, unique_id: str | None = None) -> None: ...

    def drop(self, *, unique_id: str, missing_ok: bool = False) -> None:
        """remove a record, completed or not, and its checksum

        Parameters
        ----------
        unique_id
            name of the record
        missing_ok
            in a store that supports this, if False, raise KeyError when no
            record has this name

        Notes
        -----
        Displays a UserWarning for a store that does not support this.
        """
        import warnings

        warnings.warn(
            f"{type(self).__name__!r} does not support dropping records",
            UserWarning,
            stacklevel=2,
        )

    def _validate(self) -> dict[str, object]:
        members = self.members
        correct_md5 = len(members)
        missing_md5 = 0
        for m in members:
            data = m.read()
            md5 = self.md5(m.unique_id)
            if md5 is None:
                missing_md5 += 1
                correct_md5 -= 1
            elif md5 != get_text_hexdigest(data):
                correct_md5 -= 1

        incorrect_md5 = len(members) - correct_md5 - missing_md5

        return {
            "md5_correct": correct_md5,
            "md5_incorrect": incorrect_md5,
            "md5_missing": missing_md5,
            "md5_legacy": self._count_legacy_checksums(),
            "has_log": len(self.logs) > 0,
        }

    def _count_legacy_checksums(self) -> int:
        """how many checksum files are still under the name both kinds shared

        Notes
        -----
        Zero for a store that keeps no checksum files of its own.
        """
        return 0

    def validate(self) -> dict[str, object]:
        return _apply_summary_display(self._validate(), name="validate")

    @abstractmethod
    def md5(self, unique_id: str) -> str | None:
        """
        Parameters
        ----------
        unique_id
            name of data store member

        Returns
        -------
        md5 checksum for the member, if available, None otherwise
        """

    def write_citations(self, *, data: tuple[CitationBase, ...]) -> None:
        """Write citations to the data store. Subclasses should override."""
        if not data:
            return
        import warnings

        warnings.warn(
            f"{type(self).__name__!r} does not support saving citations",
            UserWarning,
            stacklevel=2,
        )

    def _summary_citations(self) -> list[dict]:
        """Return a list of dicts summarising stored citations."""
        if type(self)._load_citations is DataStoreABC._load_citations:
            import warnings

            warnings.warn(
                f"{type(self).__name__!r} does not support saving citations",
                UserWarning,
                stacklevel=2,
            )
        citations = self._load_citations()
        return [{"app": c.summary()[0], "citation": c.summary()[1]} for c in citations]

    summary_citations = _summary_property(_summary_citations)

    def write_bib(self, dest_path: str | Path) -> None:
        """Write stored citations as a BibTeX .bib file."""
        citations = self._load_citations()
        if not citations:
            import warnings

            warnings.warn(
                "No citations stored in this data store",
                UserWarning,
                stacklevel=2,
            )
            return
        from citeable import write_bibtex

        dest_path = Path(dest_path).expanduser().absolute()
        write_bibtex(citations, dest_path)

    def _load_citations(self) -> list[CitationBase]:
        """Load stored citations. Override in subclasses."""
        return []


class DataMember(DataMemberABC):
    """Generic DataMember class, bound to a data store. All read operations
    delivered by the parent."""

    def __init__(self, *, data_store: DataStoreABC, unique_id: str) -> None:
        self._data_store = data_store
        self._unique_id = str(unique_id)

    @property
    def data_store(self) -> DataStoreABC:
        return self._data_store

    @property
    def unique_id(self) -> str:
        return self._unique_id


def summary_not_completeds(
    not_completed: list[DataMemberABC],
    deserialise: Callable[..., Any] | None = None,
) -> list[dict]:
    """
    Parameters
    ----------
    not_completed
        list of DataMember instances for notcompleted records
    deserialise
        a callable for converting not completed contents, the result of member.read() must be a json string
    """
    err_pat = re.compile(r"[A-Z][a-z]+[A-Z][a-z]+\:.+")
    types = defaultdict(list)
    indices = "type", "origin"
    num_bytes = 0
    for member in not_completed:
        record = member.read()
        if deserialise:
            record = deserialise(record)
        if isinstance(record, bytes):
            num_bytes += 1
            continue
        record = deserialise_object(record)
        key = tuple(getattr(record, k, None) for k in indices)
        match = err_pat.findall(record.message)
        types[key].append([match[-1] if match else record.message, record.source])

    if num_bytes == len(not_completed):
        return []

    rows = []
    maxtring = reprlib.aRepr.maxstring
    reprlib.aRepr.maxstring = 45
    limit_len = 45
    for key in types:
        msg_list, src_list = list(zip(*types[key], strict=False))
        messages = reprlib.repr(", ".join(m.splitlines()[-1] for m in set(msg_list)))
        sources = ", ".join(s.splitlines()[-1] for s in src_list if s)
        if len(sources) > limit_len:
            idx = sources.rfind(",", None, limit_len) + 1
            idx = idx if idx > 0 else limit_len
            sources = f"{sources[:idx]} ..."
        row = {
            "type": getattr(key[0], "value", key[0]),
            "origin": key[1],
            "message": messages,
            "num": len(types[key]),
            "source": sources,
        }
        rows.append(row)
    reprlib.aRepr.maxstring = maxtring  # restoring original val
    return rows


def _tidy_and_check_suffix(suffix: str | None) -> str:
    """tidies suffix by removing leading wildcards and dots"""
    suffix = suffix or ""
    suffix = re.sub(r"^[\s.*]+", "", suffix)  # tidy the suffix
    if not suffix or suffix == "*":
        msg = "suffix is required for DataStoreDirectory and cannot be just a wildcard"
        raise ValueError(msg)

    return suffix


class _ScannedMembersMixin(LockMixin):
    # every member refers to its store, so a pickled member would otherwise
    # carry every other member with it. DataStoreABC.__new__ resets both
    # lists to empty on unpickling, and the next read scans for them again
    def __getstate__(self) -> dict[str, Any]:
        state = super().__getstate__()
        state.pop("_completed", None)
        state.pop("_not_completed", None)
        return state


class DataStoreDirectory(_ScannedMembersMixin, DataStoreABC):
    """data store backed by a directory on the filesystem"""

    def __init__(
        self,
        source: str | Path,
        mode: Mode | str = READONLY,
        suffix: str | None = None,
        limit: int | None = None,
        verbose: bool = False,
    ) -> None:
        self._mode = Mode(mode)
        source = Path(source)
        self._source = source.expanduser()
        self.suffix = _tidy_and_check_suffix(suffix)
        if self._mode is not READONLY and _has_wildcard(self.suffix):
            msg = (
                f"suffix {self.suffix!r} has a wildcard, which only a "
                "read-only store accepts"
            )
            raise ValueError(msg)
        if self._mode is not READONLY and limit is not None:
            msg = "Using limit argument is only valid for readonly datastores"
            raise ValueError(msg)
        self._verbose = verbose
        self._source_check_create(self._mode)
        self._limit = limit

    def __contains__(self, item: object) -> bool:
        if not isinstance(item, str):
            return False
        # an item naming a subdirectory is a member id, exact as given
        if Path(item).parent.name:
            return self._holds(item)
        # a bare input name such as "brca1" is in the store whether its
        # record completed or failed
        failed = _member_id(NOT_COMPLETED_TABLE, self._record_name(item, "json")[0])
        if _special_suffixes.search(item):
            completed = self._record_name(item, self.suffix)[0]
            return self._holds(item, completed, failed)
        if _has_wildcard(self.suffix):
            name = Path(item).name
            pattern = f"{glob.escape(name)}.{self.suffix}"
            # the pattern alone lets "dup" match dup.fasta.fasta, whose stem
            # is dup.fasta, so the stem must agree as well
            stem = _record_stem(name)
            return self._holds(failed) or any(
                m.unique_id == name
                or (
                    fnmatchcase(m.unique_id, pattern)
                    and _record_stem(m.unique_id) == stem
                )
                for m in self.completed
            )
        completed = f"{item}.{self.suffix}" if self.suffix not in item else item
        return self._holds(completed, failed)

    def _source_check_create(self, mode: Mode) -> None:
        if not is_master_process():
            return

        sub_dirs = [NOT_COMPLETED_TABLE, LOG_TABLE, MD5_TABLE]
        source = self.source
        if mode is READONLY:
            if not source.exists():
                msg = f"'{source}' does not exist"
                raise OSError(msg)
            return

        if not source.exists():
            source.mkdir(parents=True, exist_ok=True)

        for sub_dir in sub_dirs:
            (source / sub_dir).mkdir(parents=True, exist_ok=True)

    @property
    def source(self) -> Path:
        """path that references the data store"""
        return self._source

    @property
    def mode(self) -> Mode:
        """string that references datastore mode, override in subclass constructor"""
        return self._mode

    @property
    def limit(self) -> int | None:
        return self._limit

    def read(self, unique_id: str) -> str:
        """reads data corresponding to identifier"""
        with open_(self.source / unique_id) as infile:
            return infile.read()

    def drop_not_completed(self, *, unique_id: str | None = None) -> None:
        """remove not-completed records from the directory

        Parameters
        ----------
        unique_id
            if provided, only drop the record with this identifier,
            otherwise drop all not-completed records

        Raises
        ------
        OSError
            if the store is read only, or not opened with mode="w"
        """
        self._refuse_readonly()
        self._check_droppable()
        self._drop_not_completed(unique_id)

    def _drop_not_completed(self, unique_id: str | None) -> None:
        # named by the rule that stored it, given the suffix
        # write_not_completed passes to _write
        target = self._record_name(unique_id, "json")[0] if unique_id else ""
        # members carry the subdirectory, so the comparison below needs the
        # same form. built once: write() drops a twin on every call
        wanted = _member_id(NOT_COMPLETED_TABLE, target) if target else ""
        nc_dir = self.source / NOT_COMPLETED_TABLE
        # the removals and the reset are one region, so a scan cannot run
        # against a half-emptied directory. it does NOT stop a caller that
        # already holds the list from watching it shrink: the members are
        # removed from that list rather than it being rebound. nor is it
        # atomic -- an unlink can still raise and leave it torn
        with self._cache_lock:
            dropped: list[str] = []
            for m in list(self.not_completed):
                # exact: an endswith test also matches a record whose name
                # merely ends with this one, such as abc1.json for c1.json
                if wanted and m.unique_id != wanted:
                    continue

                self._unlink_with_checksum(
                    nc_dir / Path(m.unique_id).name, completed=False
                )
                dropped.append(_record_stem(m.unique_id))
                self.not_completed.remove(m)

            self._unlink_unowned_legacy_checksums(dropped)
            if not target:
                # reset _not_completed to force not_completed to rebuild it
                self._not_completed: list[DataMemberABC] = []

    def _drop_completed(self, unique_id: str) -> None:
        wanted = self._record_name(unique_id, self.suffix)[0]
        # looked for on disk, since the member list is a cache another
        # writer cannot have updated
        path = self.source / wanted
        with self._cache_lock:
            if not path.exists():
                return
            self._unlink_with_checksum(path, completed=True)
            self._unlink_unowned_legacy_checksums([_record_stem(wanted)])
            for m in [m for m in self._completed if m.unique_id == wanted]:
                self._completed.remove(m)

    def drop(self, *, unique_id: str, missing_ok: bool = False) -> None:
        """remove every record with this name, completed or not, and their checksums

        Parameters
        ----------
        unique_id
            names records by their stem, so ``"abc"``, ``"abc.fasta"`` and
            ``"not_completed/abc.json"`` each name both ``abc.fasta`` and
            ``not_completed/abc.json``
        missing_ok
            if False, raise KeyError when no record has this name

        Raises
        ------
        OSError
            unless the store was opened with ``mode="w"``
        ValueError
            if unique_id names no record, or sits in a folder other than
            ``not_completed``
        KeyError
            if no record has this name and missing_ok is False

        Notes
        -----
        Not safe if another thread writes a record of the same
        name.
        """
        self._check_droppable()
        if Path(unique_id).parts[:-1] not in ((), (NOT_COMPLETED_TABLE,)):
            msg = f"identifier {unique_id!r} does not name a record in this store"
            raise ValueError(msg)
        stem = self._stem(unique_id)
        _check_identifier(unique_id, stem)

        with self._cache_lock:
            # read from the directories rather than the member properties,
            # which answer from a cache another writer cannot have updated
            completed = _files_named(self.source, f"{stem}.{self.suffix}")
            not_completed = _files_named(
                self.source / NOT_COMPLETED_TABLE, f"{stem}.json"
            )
            removed = completed + not_completed
            if not removed:
                if missing_ok:
                    return
                msg = f"no record named {unique_id!r}"
                raise KeyError(msg)

            try:
                for path in completed:
                    self._unlink_with_checksum(path, completed=True)
                for path in not_completed:
                    self._unlink_with_checksum(path, completed=False)
                # shared checksums were named for each file's own stem
                self._unlink_unowned_legacy_checksums(
                    _record_stem(p.name) for p in removed
                )
            finally:
                # a delete that raises may follow one that succeeded
                self._completed = []
                self._not_completed = []

    @property
    def logs(self) -> list[DataMemberABC]:
        log_dir = self.source / LOG_TABLE
        return (
            [
                DataMember(data_store=self, unique_id=_member_id(LOG_TABLE, m.name))
                for m in log_dir.glob("*")
            ]
            if log_dir.exists()
            else []
        )

    @property
    def completed(self) -> list[DataMemberABC]:
        # the lock spans check, scan and publish: a writer appending between
        # the scan and the publish would otherwise be discarded by it
        with self._cache_lock:
            if not self._completed:
                # built locally and assigned once: appending to
                # self._completed would publish a partly scanned list
                found: list[DataMemberABC] = []
                # counts what it keeps, not what it looked at: the scan
                # now sees every entry in the directory, and limit
                # truncates the members
                for m in self.source.glob("*"):
                    if not _is_record(m.name, self.suffix):
                        continue
                    found.append(DataMember(data_store=self, unique_id=m.name))
                    if self.limit and len(found) == self.limit:
                        break
                self._completed = found
            return self._completed

    @property
    def not_completed(self) -> list[DataMemberABC]:
        with self._cache_lock:
            if not self._not_completed:
                found: list[DataMemberABC] = []
                for m in (self.source / NOT_COMPLETED_TABLE).glob("*"):
                    if not _is_record(m.name, "json"):
                        continue
                    found.append(
                        DataMember(
                            data_store=self,
                            unique_id=_member_id(NOT_COMPLETED_TABLE, m.name),
                        ),
                    )
                    if self.limit and len(found) == self.limit:
                        break
                self._not_completed = found
            return self._not_completed

    def _record_name(self, unique_id: str, suffix: str) -> tuple[str, str | None]:
        """the file name a record with this identifier is stored under

        Parameters
        ----------
        unique_id
            identifier as given by the caller
        suffix
            format suffix the record is stored with

        Returns
        -------
        the file name, and the compression suffix it carries if any

        Notes
        -----
        The suffix names the file and the identifier supplies the stem,
        so the completed records of a ``.fasta.gz`` store are all
        ``.fasta.gz``. The stem is the identifier with a trailing format
        or compression suffix taken off, recognised as written: in a
        ``.fasta`` store ``id_0.FASTA`` keeps its extension and becomes
        ``id_0.FASTA.fasta``. A store suffix the format table cannot split,
        such as ``custom.data``, is taken off whole.
        """
        name = f"{self._stem(unique_id)}.{suffix}"
        return name, get_format_suffixes(name)[1]

    def _stem(self, unique_id: str) -> str:
        """the identifier with the store's suffix, or its own, taken off"""
        tail = f".{self.suffix}"
        name = Path(unique_id).name
        # _record_stem takes off only the parts the format table knows, so
        # it splits custom.data and leaves custom behind
        if name.endswith(tail) and _record_stem(f"x{tail}") != "x":
            return name.removesuffix(tail)
        return _record_stem(unique_id)

    def _write(
        self,
        *,
        subdir: str,
        unique_id: str,
        suffix: str,
        data: str,
    ) -> DataMember | None:
        given = unique_id
        unique_id = self._record_name(unique_id, suffix)[0]
        member_id = _member_id(subdir, unique_id)
        # a read only store and an APPEND overwrite are more fundamental
        # than a complaint about the name, so they answer first. APPEND
        # treats an input's completed and failed records as one, so either
        # refuses a write of the other. a log is not a record of an input
        if subdir == LOG_TABLE:
            self._check_log_writable(unique_id)
        else:
            self._check_writable(
                self._record_name(given, self.suffix)[0],
                _member_id(NOT_COMPLETED_TABLE, self._record_name(given, "json")[0]),
            )
        _check_identifier(given, self._stem(given))
        _check_compression(given, suffix)
        # unique_id names a completed record whatever subdir holds, so this
        # can only speak for completed ones
        if not subdir and suffix != "log" and self._holds(unique_id):
            return None
        # the newline is named for every suffix, not just the plain one.
        # the default of None is universal newlines, which on a write turns
        # each \n into os.linesep, so a compressed record left on it holds
        # \r\n on windows. reads undo that, which is why it stayed hidden,
        # but the file itself then differs from the one written elsewhere
        with open_(self.source / subdir / unique_id, mode="w", newline="\n") as out:
            out.write(data)

        if subdir == LOG_TABLE:
            return None
        member = DataMember(data_store=self, unique_id=member_id)

        md5 = get_text_hexdigest(data)
        # named for the kind as well as the record, so a completed record
        # and a not-completed one of the same name no longer share a file.
        # they still share one with a compressed record of that name, since
        # the stem drops the compression suffix
        checksum = _checksum_name(unique_id, completed=not subdir)
        with open_(self.source / MD5_TABLE / checksum, mode="w", newline="\n") as out:
            out.write(md5)

        return member

    def write(self, *, unique_id: str, data: str) -> DataMember:  # type: ignore[override]
        """writes a completed record ending with .suffix

        Parameters
        ----------
        unique_id
            unique identifier
        data
            text data to be written

        Returns
        -------
        a member for this record

        Raises
        ------
        ValueError
            if unique_id does not name a record, or names a compression
            this store does not write

        Notes
        -----
        Drops any not-completed member corresponding to this identifier

        The store's suffix names the file, so any format suffix on
        unique_id is replaced by it. A compression suffix says how to
        read the record back, so it is refused rather than replaced.
        """
        member = self._write(
            subdir="",
            unique_id=unique_id,
            suffix=self.suffix,
            data=data,
        )
        # one region: the record leaves not_completed and enters completed
        # together, so no reader finds it in neither
        with self._cache_lock:
            self._drop_not_completed(unique_id)
            if member is not None:
                self._append_once(self._completed, member)
        return member  # type: ignore[return-value]

    def write_not_completed(self, *, unique_id: str, data: str) -> DataMember:  # type: ignore[override]
        """writes a not completed record as json

        Replaces any completed record of this identifier.

        Parameters
        ----------
        unique_id
            unique identifier
        data
            text data to be written

        Returns
        -------
        a member for this record

        Raises
        ------
        ValueError
            if unique_id does not name a record, or names a compression.
            These are written as plain json whatever the store's suffix is
        """
        (self.source / NOT_COMPLETED_TABLE).mkdir(parents=True, exist_ok=True)
        member = self._write(
            subdir=NOT_COMPLETED_TABLE,
            unique_id=unique_id,
            suffix="json",
            data=data,
        )
        # one region: the record leaves completed and enters not_completed
        # together, so no reader finds it in neither
        with self._cache_lock:
            self._drop_completed(unique_id)
            # never None for this subdir, but _write is typed to allow it
            if member is not None:
                self._append_once(self._not_completed, member)
        return member  # type: ignore[return-value]

    def write_log(self, *, unique_id: str, data: str) -> None:  # type: ignore[override]
        """writes a log file

        Parameters
        ----------
        unique_id
            unique identifier
        data
            text data to be written

        Raises
        ------
        ValueError
            if unique_id does not name a record, or names a compression.
            Logs are written as plain .log whatever the store's suffix is
        OSError
            if the store is read only, or is in append mode and already
            holds a log of that name
        """
        (self.source / LOG_TABLE).mkdir(parents=True, exist_ok=True)
        _ = self._write(subdir=LOG_TABLE, unique_id=unique_id, suffix="log", data=data)

    def md5(self, unique_id: str) -> str | None:
        """
        Parameters
        ----------
        unique_id
            name of data store member

        Returns
        -------
        md5 checksum for the member, if available, None otherwise
        """
        completed = Path(unique_id).parent.name != NOT_COMPLETED_TABLE
        path = self.source / MD5_TABLE / _checksum_name(unique_id, completed=completed)
        if path.exists():
            return path.read_text()

        # a store written before the kinds were named keeps both under one
        # name, so nothing has to be rewritten for it to be readable
        legacy = self.source / MD5_TABLE / _legacy_checksum_name(unique_id)
        return legacy.read_text() if legacy.exists() else None

    def _unlink_with_checksum(self, path: Path, *, completed: bool) -> None:
        """delete a record file and the checksum named for its kind"""
        path.unlink()
        # a checksum is optional -- md5() returns None without one and
        # _validate counts it under md5_missing -- so a record that has none
        # is still deleted
        checksum = _checksum_name(path.name, completed=completed)
        (self.source / MD5_TABLE / checksum).unlink(missing_ok=True)

    def _unlink_unowned_legacy_checksums(self, stems: Iterable[str]) -> None:
        """delete the shared checksum of each stem no stored record carries

        Called after the records are deleted. A file under the name both
        kinds shared cannot be attributed while either kind still carries
        the stem, and leaving it lets it answer for that record.
        """
        md5_dir = self.source / MD5_TABLE
        legacies = [
            path
            for stem in set(stems)
            if (path := md5_dir / f"{stem}.{LEGACY_CHECKSUM}").exists()
        ]
        # a scan, so only made for a store that still holds such a file
        if not legacies:
            return
        kept = self._stems_on_disk("", self.suffix) | self._stems_on_disk(
            NOT_COMPLETED_TABLE, "json"
        )
        for legacy in legacies:
            if legacy.name.removesuffix(f".{LEGACY_CHECKSUM}") not in kept:
                legacy.unlink()

    def _stems_on_disk(self, subdir: str, suffix: str) -> set[str]:
        """stems of every record stored in subdir, read from disk"""
        return {
            _record_stem(p.name)
            for p in (self.source / subdir).glob("*")
            if _is_record(p.name, suffix)
        }

    def _count_legacy_checksums(self) -> int:
        md5_dir = self.source / MD5_TABLE
        return sum(_is_record(p.name, LEGACY_CHECKSUM) for p in md5_dir.glob("*"))

    def migrate_checksums(self) -> ChecksumMigration:
        """rename checksum files that predate the two kinds being named

        Returns
        -------
        how many were renamed, and the stems of those that were not

        Notes
        -----
        A file under the shared name holds whichever of the two records
        wrote last, which was never recorded, so one can be attributed only
        when a single record carries its stem. The rest are reported and
        left alone rather than guessed at.

        Requires ``mode="w"``. Read-only cannot rewrite anything, and
        append undertakes not to touch what is already in the store, which
        is what renaming these does.
        """
        if self.mode is not OVERWRITE:
            msg = (
                "migrating checksums rewrites files already in the store, "
                'which needs mode="w"'
            )
            raise OSError(msg)

        md5_dir = self.source / MD5_TABLE
        # read from the directories rather than the member properties,
        # which answer from a cache another writer cannot have updated.
        # attributing a file to a record that is merely out of view is the
        # guess this exists to avoid
        completed = self._stems_on_disk("", self.suffix)
        not_completed = self._stems_on_disk(NOT_COMPLETED_TABLE, "json")

        migrated = 0
        ambiguous: list[str] = []
        orphaned: list[str] = []
        superseded: list[str] = []
        legacies = (p for p in md5_dir.glob("*") if _is_record(p.name, LEGACY_CHECKSUM))
        for legacy in sorted(legacies):
            stem = legacy.name.removesuffix(f".{LEGACY_CHECKSUM}")
            kinds = (stem in completed, stem in not_completed)
            if all(kinds):
                ambiguous.append(stem)
                continue
            if not any(kinds):
                orphaned.append(stem)
                continue

            suffix = COMPLETED_CHECKSUM if kinds[0] else NOT_COMPLETED_CHECKSUM
            target = md5_dir / f"{stem}.{suffix}"
            # a file already under the current name was written for that
            # record by this version, so it is the authority. renaming over
            # it replaces a checksum known to be right with one that may
            # belong to a record since dropped
            if target.exists():
                superseded.append(stem)
                continue
            legacy.rename(target)
            migrated += 1

        return {
            "migrated": migrated,
            "ambiguous": ambiguous,
            "orphaned": orphaned,
            "superseded": superseded,
        }

    def write_citations(self, *, data: tuple[CitationBase, ...]) -> None:
        if not data:
            return
        from citeable import to_jsons

        path = self.source / CITATIONS_FILE
        path.write_text(to_jsons(data))

    def _load_citations(self) -> list[CitationBase]:
        from citeable import from_jsons

        path = self.source / CITATIONS_FILE
        if not path.exists():
            return []
        return from_jsons(path.read_text())


class ReadOnlyDataStoreZipped(_ScannedMembersMixin, DataStoreABC):
    """read-only data store backed by a zip archive"""

    def __init__(
        self,
        source: str | Path,
        mode: Mode | str = READONLY,
        suffix: str | None = None,
        limit: int | None = None,
        verbose: bool = False,
    ) -> None:
        self._mode = Mode(mode)
        if self._mode is not READONLY:
            msg = "this is a read only data store"
            raise ValueError(msg)

        self.suffix = _tidy_and_check_suffix(suffix)
        source = Path(source)
        self._source = source.expanduser()
        if not self._source.exists():
            msg = f"{self._source!s} does not exit"
            raise OSError(msg)

        self._verbose = verbose
        self._limit = limit

    @property
    def limit(self) -> int | None:
        return self._limit

    @property
    def mode(self) -> Mode:
        return self._mode

    @property
    def source(self) -> Path:
        return self._source

    def read(self, unique_id: str) -> str | bytes:
        """reads data corresponding to identifier from the zip archive"""
        import zipfile

        member_path = str(Path(self.source.stem, unique_id)).replace("\\", "/")
        with zipfile.ZipFile(self.source) as archive:
            raw = archive.open(member_path)
            wrapped = TextIOWrapper(raw, encoding="latin-1")
            return wrapped.read()

    def _iter_matches(self, subdir: str, suffix: str | None) -> Iterator[Path]:
        """archive entries under subdir, stored with this suffix

        Parameters
        ----------
        subdir
            directory the entry sits in. An empty string means no check
            at all, so entries at every depth are considered, which is
            why a zipped store's completed can pick up a .json out of
            not_completed and report it twice
        suffix
            suffix the entry is stored under, None for any

        Notes
        -----
        A suffix rather than a glob pattern, because Path.match folds
        case on Windows and an archive has the same membership wherever
        it is opened.
        """
        import zipfile

        with zipfile.ZipFile(self._source) as archive:
            names = archive.namelist()
            for name in names:
                p = Path(name)
                if subdir and p.parent.name != subdir:
                    continue
                if p.name.startswith("."):
                    continue
                if suffix is None or _is_record(p.name, suffix):
                    yield p

    @property
    def completed(self) -> list[DataMemberABC]:
        # this store is read only, so publishing once is already enough for
        # correctness. the lock collapses N concurrent readers re-parsing the
        # zip central directory into one scan, and keeps the four member
        # properties uniform
        with self._cache_lock:
            if not self._completed:
                found: list[DataMemberABC] = []
                num_matches = 0
                for name in self._iter_matches("", self.suffix):
                    num_matches += 1
                    member = DataMember(data_store=self, unique_id=name.name)
                    found.append(member)

                    if self.limit and num_matches >= self.limit:
                        break

                self._completed = found

            return self._completed

    @property
    def not_completed(self) -> list[DataMemberABC]:
        with self._cache_lock:
            if not self._not_completed:
                found: list[DataMemberABC] = []
                num_matches = 0
                for name in self._iter_matches(NOT_COMPLETED_TABLE, "json"):
                    num_matches += 1
                    member = DataMember(
                        data_store=self,
                        unique_id=_member_id(NOT_COMPLETED_TABLE, name.name),
                    )
                    found.append(member)
                    if self.limit and num_matches >= self.limit:
                        break

                self._not_completed = found

            return self._not_completed

    @property
    def logs(self) -> list[DataMemberABC]:
        logs: list[DataMemberABC] = []
        for name in self._iter_matches(LOG_TABLE, None):
            m = DataMember(data_store=self, unique_id=_member_id(LOG_TABLE, name.name))
            logs.append(m)
        return logs

    def md5(self, unique_id: str) -> str | None:
        """
        Parameters
        ----------
        unique_id
            name of data store member

        Returns
        -------
        md5 checksum for the member, if available, None otherwise
        """
        completed = Path(unique_id).parent.name != NOT_COMPLETED_TABLE
        # the legacy name second: an archive cannot be rewritten, so a
        # store zipped before the kinds were named falls back forever
        candidates = (
            _checksum_name(unique_id, completed=completed),
            _legacy_checksum_name(unique_id),
        )
        # one pass: _iter_matches opens the archive and reads its central
        # directory each time it is called, so asking it per candidate
        # would open the file twice to answer one question
        found = {
            name.name: name
            for name in self._iter_matches(MD5_TABLE, None)
            if name.name in candidates
        }
        for md5_name in candidates:
            if md5_name not in found:
                continue
            m = DataMember(data_store=self, unique_id=_member_id(MD5_TABLE, md5_name))
            result = m.read()
            return result if isinstance(result, str) else result.decode()
        return None

    def _count_legacy_checksums(self) -> int:
        return len(list(self._iter_matches(MD5_TABLE, LEGACY_CHECKSUM)))

    def drop_not_completed(self, *, unique_id: str | None = None) -> None:
        """not supported on read-only zip data stores"""
        msg = "zip data stores are read only"
        raise TypeError(msg)

    def drop(self, *, unique_id: str, missing_ok: bool = False) -> None:
        """not supported on read-only zip data stores"""
        msg = "zip data stores are read only"
        raise TypeError(msg)

    def write(self, *, unique_id: str, data: str | bytes) -> None:
        msg = "zip data stores are read only"
        raise TypeError(msg)

    def write_not_completed(self, *, unique_id: str, data: str | bytes) -> None:
        msg = "zip data stores are read only"
        raise TypeError(msg)

    def write_log(self, *, unique_id: str, data: str | bytes) -> None:
        msg = "zip data stores are read only"
        raise TypeError(msg)

    def write_citations(self, *, data: tuple[CitationBase, ...]) -> None:
        msg = "zip data stores are read only"
        raise TypeError(msg)

    def _load_citations(self) -> list[CitationBase]:
        import zipfile

        from citeable import from_jsons

        target = str(Path(self.source.stem, CITATIONS_FILE)).replace("\\", "/")
        try:
            with zipfile.ZipFile(self.source) as archive:
                data = archive.read(target).decode("utf-8")
            return from_jsons(data)
        except KeyError:
            return []


def get_unique_id(name: object) -> str | None:
    """strips any format suffixes from name"""
    if (name := get_data_source(name)) is None:
        return None
    suffixes = ".".join(sfx for sfx in get_format_suffixes(name) if sfx)
    # name is data as often as it is a path, so the suffix can be anything at
    # all. Interpolating it into a pattern let '(1)' or '.*' compile.
    tail = f".{suffixes}"
    return name[: -len(tail)] if suffixes and name.endswith(tail) else name


def set_id_from_source(func: Callable[..., Any] | None) -> None:
    """Register a custom function for extracting unique IDs from data objects.

    The registered function is consulted as the default by
    :meth:`AppBase.as_completed` and :meth:`WriterApp.apply_to` to derive a
    unique identifier for each input, and by :class:`NotCompleted` to
    normalise the ``source=`` keyword on error records. Pass ``None`` to
    clear the registration and restore the built-in :func:`get_unique_id`.

    Parameters
    ----------
    func
        A callable taking a single data object and returning a string
        identifier (or ``None`` if no identifier can be extracted). The
        callable must be picklable if scinexus apps will be executed in
        parallel via ``loky`` / MPI.

    Notes
    -----
    Per-call overrides via the ``id_from_source`` keyword on
    :meth:`as_completed` and :meth:`apply_to` still take precedence over
    the registered function. Register before constructing apps for the
    cleanest behaviour.
    """
    global _id_from_source_func  # noqa: PLW0603
    _id_from_source_func = func


def get_id_from_source() -> Callable[..., Any]:
    """Return the active unique-ID extractor.

    Returns the function previously passed to :func:`set_id_from_source`,
    or :func:`get_unique_id` if nothing has been registered.
    """
    return _id_from_source_func or get_unique_id


@singledispatch
def get_data_source(data: object) -> str | None:
    source = getattr(data, "source", None)
    return None if source is None else get_data_source(source)


@get_data_source.register
def _(data: str) -> str | None:
    return get_data_source(Path(data))


@get_data_source.register
def _(data: Path) -> str | None:
    return data.name


@get_data_source.register
def _(data: dict) -> str | None:
    try:
        source = data.get("info", {})["source"]
    except KeyError:
        source = data.get("source", None)  # noqa
    return get_data_source(source)


@get_data_source.register
def _(data: DataMemberABC) -> str | None:
    return str(data.unique_id)


def make_record_for_json(
    identifier: str, data: Any, completed: bool
) -> dict[str, object]:
    """returns a dict for storage as json"""
    with contextlib.suppress(AttributeError):
        data = data.to_rich_dict()

    data = json.dumps(data)
    return {"identifier": identifier, "data": data, "completed": completed}


def load_record_from_json(data: Any) -> tuple[str, Any, bool]:
    """returns identifier, data, completed status from json string"""
    if isinstance(data, str):
        data = json.loads(data)

    value = data["data"]
    if isinstance(value, str):
        with contextlib.suppress(json.JSONDecodeError):
            value = json.loads(value)
    return data["identifier"], value, data["completed"]
