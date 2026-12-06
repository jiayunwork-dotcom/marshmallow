"""Internal helpers for the opt-in public validation diagnostics.

When ``Schema.load`` or ``Schema.validate`` is called with
``public_errors=True``, marshmallow collects a flat, message-free list of
issues shaped as ``{"issues": [{"path": [...], "code": ...}]}``.

The state in this module is intentionally held per call (a
:class:`PublicBook` and :class:`PublicCtx` are created for each outermost
public call and threaded through the call stack). Nothing is stored on
``Schema`` or ``Field`` instances, so a shared schema can serve public and
legacy calls concurrently or be re-entered from a callback without the
modes leaking into each other.

This module is private API.
"""

from __future__ import annotations

import contextlib
import contextvars
import typing

#: A field conversion or field/validator failure located at a field path.
CODE_FIELD = "field"

#: One or more unknown keys were rejected at the object on which they occur.
CODE_UNKNOWN = "unknown"

#: An object/collection type error or a schema-level callback failure.
CODE_SCHEMA = "schema"

Issue = dict[str, typing.Any]

#: Carries the field-location context through ``Field.deserialize`` calls
#: without adding keyword arguments to the public field API. It is set only
#: for the duration of a field/element dispatch and always reset with a
#: token. Fresh legacy ``_do_load`` calls shield themselves from an ambient
#: value so callback reentrancy cannot inherit a public run's context.
current_public_ctx: contextvars.ContextVar[PublicCtx | None] = contextvars.ContextVar(
    "marshmallow_public_ctx", default=None
)


@contextlib.contextmanager
def public_field_scope(ctx: PublicCtx | None) -> typing.Iterator[None]:
    """Set the field-location carrier for one field/element dispatch.

    The token is always reset, including when the dispatched call raises.
    When ``ctx`` is `None` (a legacy call) the carrier is left untouched.
    """
    token = current_public_ctx.set(ctx) if ctx is not None else None
    try:
        yield
    finally:
        if token is not None:
            current_public_ctx.reset(token)


#: Attribute marker set on a public ``ValidationError`` raised by ``_do_load``.
PUBLIC_EXC_ATTR = "_marshmallow_public_exc"

#: Private channel for the partially converted result of a failed nested
#: schema, so the legacy ``valid_data`` propagation (and therefore
#: ``skip_on_field_errors=False`` validators) keeps working.
PUBLIC_VALID_DATA_ATTR = "_marshmallow_public_valid_data"

#: Marker on a ``ValidationError`` whose failure locations have already been
#: recorded as public issues by a container (``Nested``/``List``), so the
#: enclosing schema does not add a coarser duplicate issue.
PUBLIC_REPORTED_ATTR = "_marshmallow_public_reported"


class PublicBook:
    """Collects the deduplicated issues of one outermost public call."""

    def __init__(self) -> None:
        self.issues: list[Issue] = []
        self._seen: set[tuple[tuple[typing.Any, ...], str]] = set()

    def add(self, path: typing.Sequence[typing.Any], code: str) -> None:
        """Record an issue at a full root-relative ``path``.

        Identical ``(path, code)`` pairs are kept only once.
        """
        key = (tuple(path), code)
        if key not in self._seen:
            self._seen.add(key)
            self.issues.append({"path": list(path), "code": code})

    def within(self, prefix: tuple[typing.Any, ...]) -> list[Issue]:
        """Return the issues located at ``prefix`` or below it.

        Used to scope the public exception raised by a nested schema level
        to its own subtree while the root report keeps the whole book.
        """
        scoped: list[Issue] = []
        for issue in self.issues:
            path = tuple(issue["path"])
            if path == prefix or path[: len(prefix)] == prefix:
                scoped.append(issue)
        return scoped


class PublicCtx:
    """A shared :class:`PublicBook` plus the root-relative path of the
    object currently being processed by a schema.
    """

    __slots__ = ("book", "prefix")

    def __init__(
        self, book: PublicBook | None = None, prefix: tuple[typing.Any, ...] = ()
    ) -> None:
        self.book = book if book is not None else PublicBook()
        self.prefix = tuple(prefix)

    def child(self, segment: typing.Any) -> PublicCtx:
        """Return the context for the value at ``prefix + (segment,)``."""
        return PublicCtx(self.book, (*self.prefix, segment))

    def add(self, local_path: typing.Sequence[typing.Any], code: str) -> None:
        """Record an issue whose path is relative to this context's prefix."""
        self.book.add((*self.prefix, *local_path), code)


def validate_public_errors_flag(value: typing.Any) -> None:
    """Validate the ``public_errors`` keyword argument.

    Only strict booleans are accepted; in particular ``1``/``0`` and
    ``None`` are rejected rather than treated as truthy/falsy.
    """
    if not isinstance(value, bool):
        raise ValueError(
            "public_errors must be a boolean (True or False), "
            f"got {type(value).__name__!r}"
        )


def mark_public_exception(exc: Exception, valid_data: typing.Any) -> None:
    """Mark a public exception and stash its internal partial result."""
    setattr(exc, PUBLIC_EXC_ATTR, True)
    setattr(exc, PUBLIC_VALID_DATA_ATTR, valid_data)


def is_public_exception(error: Exception) -> bool:
    return bool(getattr(error, PUBLIC_EXC_ATTR, False))


def public_exception_valid_data(error: Exception) -> typing.Any:
    return getattr(error, PUBLIC_VALID_DATA_ATTR, None)


def mark_reported(error: Exception) -> None:
    """Mark an error as already represented by public issues."""
    setattr(error, PUBLIC_REPORTED_ATTR, True)


def is_reported(error: Exception) -> bool:
    return bool(getattr(error, PUBLIC_REPORTED_ATTR, False))
