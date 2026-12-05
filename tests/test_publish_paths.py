"""Field-scoped external serialization with ``publish_paths``.

These tests cover ``Schema.dump(obj, publish_paths=paths)`` and
``Schema.dumps(obj, publish_paths=paths)`` using the repository's Blog and
User fixtures (``tests.base`` and the ``blog`` / ``user`` fixtures in
``tests.conftest``).

Calling the two publish entry points
------------------------------------

``publish_paths`` is a non-empty list of non-empty tuples of non-empty
strings. Each tuple is a path through the *output keys* of the schemas
involved at every level: a field's ``data_key`` is used when set, and dots
inside a segment are literal characters (paths are tuples, not dot-separated
strings). Intermediate segments must be ``Nested`` or ``List(Nested)``
fields (the path applies to every list item); the final segment must be
exactly a ``fields.String``, ``fields.Integer``, or ``fields.Boolean`` field
(subclasses such as ``UUID`` or ``Email`` are rejected).

.. code-block:: python

    from tests.base import BlogSchema, Blog, User

    schema = BlogSchema()
    blog = Blog("My blog", User("Monty"), collaborators=[User("Mick")])

    # Native Python data containing only the listed fields and ancestors:
    schema.dump(
        blog,
        publish_paths=[
            ("title",),
            ("user", "name"),
            ("user", "registered"),
            ("collaborators", "name"),
        ],
    )
    # {"title": "My blog",
    #  "user": {"name": "Monty", "registered": True},
    #  "collaborators": [{"name": "Mick"}]}

    # JSON string rendered by the schema's original render_module:
    schema.dumps(blog, publish_paths=[("title",), ("user", "name")])

    # Omitting publish_paths or passing None serializes everything as usual:
    schema.dump(blog)
    schema.dumps(blog)

Invalid path formats, unresolved keys, disallowed terminal field types, and
``pre_dump`` / ``post_dump(pass_original=True)`` hooks on the root or any
traversed sub-schema raise ``ValueError`` before any input value is read or
serialization hook is invoked.
"""

from __future__ import annotations

import json
import threading
from typing import Any

import pytest
import simplejson

from marshmallow import Schema, fields, post_dump, pre_dump
from tests.base import (
    Blog,
    BlogOnlySchema,
    BlogSchema,
    BlogSchemaExclude,
    User,
    UserSchema,
)


def make_blog() -> Blog:
    """A Blog with a fully populated author and two collaborators."""
    author = User(name="Monty", age=42, id_="user-1", registered=True)
    mick = User(name="Mick", age=123, id_="collab-1", registered=False)
    keith = User(name="Keith", age=456, id_="collab-2", registered=True)
    return Blog(
        title="Monty's blog",
        user=author,
        collaborators=[mick, keith],
        categories=["humor", "violence"],
        id_="blog-1",
    )


# ---------------------------------------------------------------------------
# Basic filtering with the Blog / User fixtures
# ---------------------------------------------------------------------------


class TestPublishDumpFiltering:
    def test_omitted_and_none_match_regular_serialization(self, blog: Blog):
        schema = BlogSchema()
        assert schema.dump(blog, publish_paths=None) == schema.dump(blog)
        # The full fixture output contains a Decimal (User.balance), so use
        # the simplejson-backed schema for the renderer parity check.
        json_schema = SimplejsonBlogSchema()
        assert (
            json_schema.dumps(blog, publish_paths=None)
            == json_schema.dumps(blog)
            == simplejson.dumps(json_schema.dump(blog))
        )

    def test_root_and_nested_paths(self):
        blog = make_blog()
        schema = BlogSchema()
        result = schema.dump(
            blog, publish_paths=[("title",), ("id",), ("user", "name")]
        )
        assert result == {
            "title": "Monty's blog",
            "user": {"name": "Monty"},
            "id": "blog-1",
        }
        # Output key order follows the schema's declaration order.
        assert list(result) == ["title", "user", "id"]

    def test_list_of_nested_applies_path_to_every_item_in_order(self):
        blog = make_blog()
        paths = [
            ("collaborators", "name"),
            ("collaborators", "id"),
            ("collaborators", "registered"),
            ("collaborators", "finger_count"),
        ]
        result = BlogSchema().dump(blog, publish_paths=paths)
        assert result == {
            "collaborators": [
                {
                    "name": "Mick",
                    "id": "collab-1",
                    "registered": False,
                    "finger_count": 10,
                },
                {
                    "name": "Keith",
                    "id": "collab-2",
                    "registered": True,
                    "finger_count": 10,
                },
            ]
        }
        # The collaborator list order is preserved.
        assert [item["name"] for item in result["collaborators"]] == [
            "Mick",
            "Keith",
        ]
        # Keys inside each item follow UserSchema declaration order.
        assert list(result["collaborators"][0]) == [
            "name",
            "id",
            "registered",
            "finger_count",
        ]

    def test_duplicate_paths_count_once(self):
        blog = make_blog()
        schema = BlogSchema()
        base = [("title",), ("user", "name")]
        duplicated = [
            ("title",),
            ("user", "name"),
            ("title",),
            ("user", "name"),
        ]
        assert schema.dump(blog, publish_paths=duplicated) == schema.dump(
            blog, publish_paths=base
        )

    def test_root_many_applies_paths_to_each_item(self):
        blog_a = make_blog()
        blog_b = Blog("Second blog", User("Ada"))
        result = BlogSchema().dump(
            [blog_a, blog_b], many=True, publish_paths=[("title",)]
        )
        assert result == [
            {"title": "Monty's blog"},
            {"title": "Second blog"},
        ]

    def test_none_selected_nested_value(self):
        blog = Blog("Orphan", None)
        result = BlogSchema().dump(blog, publish_paths=[("title",), ("user", "name")])
        assert result == {"title": "Orphan", "user": None}

    def test_missing_nested_attribute_omits_ancestor(self):
        blog = make_blog()
        del blog.user
        result = BlogSchema().dump(blog, publish_paths=[("title",), ("user", "name")])
        assert result == {"title": "Monty's blog"}

    def test_none_leaf_value_is_preserved(self):
        user = User("Null", registered=None)
        result = UserSchema().dump(user, publish_paths=[("name",), ("registered",)])
        assert result == {"name": "Null", "registered": None}

    def test_dump_default_applies_when_attribute_missing(self):
        blog = make_blog()
        del blog.user.id  # User.id defaults to None; removing it is "missing"
        result = BlogSchema().dump(blog, publish_paths=[("user", "id")])
        # UserSchema.id has dump_default="no-id".
        assert result == {"user": {"id": "no-id"}}

    def test_validate_configuration_even_when_root_object_is_none(self):
        # Static configuration validation must run regardless of the data.
        assert BlogSchema().dump(None, publish_paths=[("title",)]) == {}
        with pytest.raises(ValueError):
            BlogSchema().dump(None, publish_paths=[("user", "age")])


# ---------------------------------------------------------------------------
# data_key matching, including dots that are part of a key
# ---------------------------------------------------------------------------


class DataKeyUserSchema(UserSchema):
    name = fields.String(data_key="full.name")
    finger_count = fields.Integer(data_key="fingers")


class DataKeyBlogSchema(BlogSchema):
    title = fields.String(data_key="blog.title")
    user = fields.Nested(DataKeyUserSchema, data_key="author")
    collaborators = fields.List(
        fields.Nested(DataKeyUserSchema()), data_key="collab-list"
    )


class TestDataKeyMatching:
    def test_data_key_is_the_output_key_and_dots_are_literal(self):
        blog = make_blog()
        schema = DataKeyBlogSchema()
        paths = [
            ("blog.title",),
            ("author", "full.name"),
            ("collab-list", "fingers"),
        ]
        result = schema.dump(blog, publish_paths=paths)
        assert result == {
            "blog.title": "Monty's blog",
            "author": {"full.name": "Monty"},
            "collab-list": [{"fingers": 10}, {"fingers": 10}],
        }
        rendered = schema.dumps(blog, publish_paths=[("blog.title",)])
        assert json.loads(rendered) == {"blog.title": "Monty's blog"}

    def test_dot_is_not_a_path_separator(self):
        blog = make_blog()
        schema = DataKeyBlogSchema()
        # ("blog", "title") looks for a root key "blog", which does not exist.
        with pytest.raises(ValueError):
            schema.dump(blog, publish_paths=[("blog", "title")])
        # Likewise the nested dotted key is a single segment.
        with pytest.raises(ValueError):
            schema.dump(blog, publish_paths=[("author", "full", "name")])


# ---------------------------------------------------------------------------
# Interaction with schema-level only / exclude
# ---------------------------------------------------------------------------


class TestOnlyExcludeInteraction:
    def test_paths_use_actual_dump_fields_after_only(self):
        blog = make_blog()
        # BlogOnlySchema restricts the collaborator UserSchema to ("id",).
        result = BlogOnlySchema().dump(blog, publish_paths=[("collaborators", "id")])
        assert result == {"collaborators": [{"id": "collab-1"}, {"id": "collab-2"}]}
        with pytest.raises(ValueError):
            BlogOnlySchema().dump(blog, publish_paths=[("collaborators", "name")])

    def test_paths_use_actual_dump_fields_after_exclude(self):
        blog = make_blog()
        # BlogSchemaExclude excludes user.uppername and user.species.
        result = BlogSchemaExclude().dump(blog, publish_paths=[("user", "name")])
        assert result == {"user": {"name": "Monty"}}
        with pytest.raises(ValueError):
            BlogSchemaExclude().dump(blog, publish_paths=[("user", "species")])


# ---------------------------------------------------------------------------
# Path format / field type validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "paths",
    [
        [],
        (("title",),),  # outer container must be a list
        [()],  # empty path tuple
        [("title", "")],  # empty segment
        [("", "title")],
        [("title", 1)],  # non-string segment
        [("title", None)],
        [("title", b"title")],  # bytes are not strings
        ["title"],  # a bare string is not a tuple
        [("title",), "title"],  # second item is not a tuple
    ],
)
def test_malformed_paths_raise_value_error(paths: Any):
    schema = BlogSchema()
    blog = make_blog()
    with pytest.raises(ValueError):
        schema.dump(blog, publish_paths=paths)
    with pytest.raises(ValueError):
        schema.dumps(blog, publish_paths=paths)


@pytest.mark.parametrize(
    "paths",
    [
        [("missing",)],
        [("user", "missing")],
        [("user", "age")],  # Float, not an allowed leaf
        [("user", "created")],  # DateTime
        [("user", "updated")],
        [("user", "uid")],  # UUID is a String subclass -> rejected
        [("user", "email")],  # Email is a String subclass -> rejected
        [("user", "homepage")],  # Url is a String subclass -> rejected
        [("user", "balance")],  # Decimal
        [("user", "various_data")],  # Dict
        [("user", "is_old")],  # Method
        [("user", "lowername")],  # Function
        [("user", "since_created")],  # TimeDelta
        [("user", "hair_colors")],  # List(Raw)
        [("collaborators",)],  # List(Nested) is not a leaf
        [("categories",)],  # List(String) is not a leaf
        [("categories", "whatever")],  # cannot descend through List(String)
        [("user", "name", "extra")],  # cannot descend through String
        [("user", "registered", "extra")],  # cannot descend through Boolean
    ],
)
def test_invalid_path_resolution_raises_value_error(paths: list[tuple[str, ...]]):
    with pytest.raises(ValueError):
        BlogSchema().dump(make_blog(), publish_paths=paths)


def test_exact_leaf_classes_are_accepted():
    class LeafSchema(Schema):
        s = fields.String()
        i = fields.Integer()
        b = fields.Boolean()

    obj = type("LeafObj", (), {"s": "x", "i": 1, "b": False})()
    result = LeafSchema().dump(obj, publish_paths=[("s",), ("i",), ("b",)])
    assert result == {"s": "x", "i": 1, "b": False}


# ---------------------------------------------------------------------------
# Hook configuration restrictions and post_dump semantics
# ---------------------------------------------------------------------------


class PreDumpRootSchema(BlogSchema):
    @pre_dump
    def root_pre(self, obj: Any, **kwargs: Any) -> Any:
        return obj


class PreDumpUserSchema(UserSchema):
    @pre_dump
    def user_pre(self, obj: Any, **kwargs: Any) -> Any:
        return obj


class PreDumpBlogSchema(BlogSchema):
    user = fields.Nested(PreDumpUserSchema)


class PostOriginalUserSchema(UserSchema):
    @post_dump(pass_original=True)
    def user_post_original(self, data: dict, original: Any, **kwargs: Any) -> dict:
        return data


class PostOriginalBlogSchema(BlogSchema):
    user = fields.Nested(PostOriginalUserSchema)


class PostOriginalCollabBlogSchema(BlogSchema):
    collaborators = fields.List(fields.Nested(PostOriginalUserSchema()))


def test_pre_dump_on_root_is_rejected_before_invocation(
    monkeypatch: pytest.MonkeyPatch,
):
    calls: list[Any] = []

    def spy_pre(self: Schema, obj: Any, **kwargs: Any) -> Any:
        calls.append(obj)
        return obj

    monkeypatch.setattr(PreDumpRootSchema, "root_pre", spy_pre)
    schema = PreDumpRootSchema()
    with pytest.raises(ValueError, match="pre_dump"):
        schema.dump(make_blog(), publish_paths=[("title",)])
    assert calls == []


def test_pre_dump_on_traversed_nested_schema_is_rejected():
    with pytest.raises(ValueError, match="pre_dump"):
        PreDumpBlogSchema().dump(make_blog(), publish_paths=[("user", "name")])


def test_post_dump_pass_original_on_root_is_rejected():
    class RootPostOriginal(BlogSchema):
        @post_dump(pass_original=True)
        def root_po(self, data: dict, original: Any, **kwargs: Any) -> dict:
            return data

    with pytest.raises(ValueError, match="pass_original"):
        RootPostOriginal().dump(make_blog(), publish_paths=[("title",)])


def test_post_dump_pass_original_on_traversed_nested_is_rejected():
    with pytest.raises(ValueError, match="pass_original"):
        PostOriginalBlogSchema().dump(make_blog(), publish_paths=[("user", "name")])
    with pytest.raises(ValueError, match="pass_original"):
        PostOriginalCollabBlogSchema().dump(
            make_blog(), publish_paths=[("collaborators", "name")]
        )


def test_hooks_on_non_traversed_schemas_are_not_checked():
    # The pass_original user schema is never reached by a root-only path.
    schema = PostOriginalBlogSchema()
    blog = make_blog()
    assert schema.dump(blog, publish_paths=[("title",)]) == {"title": blog.title}


HOOK_LOG: list[tuple[Any, ...]] = []


class LoggingUserSchema(Schema):
    name = fields.String()
    age = fields.Integer()

    @post_dump
    def log_plain(self, data: dict, many, **kwargs: Any) -> dict:
        HOOK_LOG.append(("user.plain", many, tuple(data)))
        return data

    @post_dump(pass_many=True)
    def log_pass_many(self, data: Any, many, **kwargs: Any) -> Any:
        HOOK_LOG.append(("user.pass_many", many, type(data).__name__))
        return data


class LoggingBlogSchema(Schema):
    title = fields.String()
    user = fields.Nested(LoggingUserSchema)
    collaborators = fields.List(fields.Nested(LoggingUserSchema()))

    @post_dump
    def log_root(self, data: dict, many, **kwargs: Any) -> dict:
        HOOK_LOG.append(("root.plain", many, tuple(sorted(data))))
        data["root_seen"] = True  # prove the hook's return value is used
        return data


def test_remaining_post_dump_hooks_run_in_order_on_filtered_output():
    blog = make_blog()

    HOOK_LOG.clear()
    normal = LoggingBlogSchema().dump(blog)
    normal_log_count = len(HOOK_LOG)
    assert normal["root_seen"] is True  # hook return value feeds the result

    HOOK_LOG.clear()
    schema = LoggingBlogSchema()
    result = schema.dump(
        blog,
        publish_paths=[
            ("title",),
            ("user", "name"),
            ("collaborators", "name"),
        ],
    )

    assert result["root_seen"] is True
    # One nested dump for the author and one per collaborator; each nested
    # schema runs its plain hook before its pass_many hook; the root hook
    # runs last on the filtered root output.
    assert HOOK_LOG == [
        ("user.plain", False, ("name",)),
        ("user.pass_many", False, "dict"),
        ("user.plain", False, ("name",)),
        ("user.pass_many", False, "dict"),
        ("user.plain", False, ("name",)),
        ("user.pass_many", False, "dict"),
        ("root.plain", False, ("collaborators", "title", "user")),
    ]
    # The same hooks are invoked the same number of times as in a full dump.
    assert len(HOOK_LOG) == normal_log_count


class ManyRootSchema(Schema):
    title = fields.String()
    log: list[tuple[Any, ...]] = []

    @post_dump
    def per_item(self, data: dict, many, **kwargs: Any) -> dict:
        type(self).log.append(("item", many))
        return data

    @post_dump(pass_many=True)
    def whole_collection(self, data: list, many, **kwargs: Any) -> list:
        type(self).log.append(("whole", many, len(data)))
        return data


def test_post_dump_many_semantics_are_unchanged():
    ManyRootSchema.log.clear()
    blogs = [make_blog(), make_blog()]
    result = ManyRootSchema().dump(blogs, many=True, publish_paths=[("title",)])
    assert result == [{"title": "Monty's blog"}, {"title": "Monty's blog"}]
    assert ManyRootSchema.log == [
        ("item", True),
        ("item", True),
        ("whole", True, 2),
    ]


# ---------------------------------------------------------------------------
# Getter access timing with a Blog/User-derived fixture
# ---------------------------------------------------------------------------


class SecretUser(User):
    """A User whose extra property getter records every access."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.secret_reads = 0

    @property
    def secret_token(self) -> str:
        self.secret_reads += 1
        return "top-secret"


class SecretUserSchema(UserSchema):
    secret_token = fields.String()


class SecretBlogSchema(BlogSchema):
    hook_calls = 0

    user = fields.Nested(SecretUserSchema)
    collaborators = fields.List(fields.Nested(SecretUserSchema()))

    @post_dump
    def count_root_hook(self, data: dict, many, **kwargs: Any) -> dict:
        type(self).hook_calls += 1
        return data


def test_unlisted_property_getter_is_never_read_during_publish():
    secret_author = SecretUser(name="Secret Author")
    secret_collab = SecretUser(name="Secret Collab")
    blog = Blog("Secret blog", user=secret_author, collaborators=[secret_collab])
    schema = SecretBlogSchema()
    result = schema.dump(blog, publish_paths=[("title",), ("user", "name")])
    assert result == {
        "title": "Secret blog",
        "user": {"name": "Secret Author"},
    }
    assert secret_author.secret_reads == 0
    assert secret_collab.secret_reads == 0


def test_listed_property_getter_is_read_normally():
    secret_author = SecretUser(name="Secret Author")
    blog = Blog("Secret blog", user=secret_author)
    result = SecretBlogSchema().dump(blog, publish_paths=[("user", "secret_token")])
    assert result == {"user": {"secret_token": "top-secret"}}
    assert secret_author.secret_reads == 1


def test_invalid_config_raises_before_getter_or_hook():
    SecretBlogSchema.hook_calls = 0
    secret_author = SecretUser(name="Secret Author")
    blog = Blog("Secret blog", user=secret_author)
    schema = SecretBlogSchema()

    with pytest.raises(ValueError):
        schema.dump(blog, publish_paths=[("user", "does_not_exist")])

    assert secret_author.secret_reads == 0
    assert SecretBlogSchema.hook_calls == 0


# ---------------------------------------------------------------------------
# dumps rendering
# ---------------------------------------------------------------------------


class RecordingRenderModule:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def dumps(self, obj: Any, *args: Any, **kwargs: Any) -> str:
        self.calls.append({"obj": obj, "args": args, "kwargs": kwargs})
        return "recorded-json"

    def loads(self, value: Any, *args: Any, **kwargs: Any) -> Any:
        return json.loads(value)


class RenderRecordingBlogSchema(BlogSchema):
    class Meta:
        render_module = RecordingRenderModule()


class SimplejsonBlogSchema(BlogSchema):
    class Meta:
        render_module = simplejson


def test_dumps_hands_filtered_result_to_original_render_module():
    blog = make_blog()
    schema = RenderRecordingBlogSchema()
    paths = [("title",), ("user", "name")]

    rendered = schema.dumps(blog, publish_paths=paths, indent=2)

    assert rendered == "recorded-json"
    renderer = schema.opts.render_module
    assert isinstance(renderer, RecordingRenderModule)
    assert len(renderer.calls) == 1
    call = renderer.calls[0]
    assert call["obj"] == schema.dump(blog, publish_paths=paths)
    assert call["kwargs"] == {"indent": 2}


def test_dumps_with_simplejson_renders_same_filtered_result():
    blog = make_blog()
    paths = [
        ("title",),
        ("collaborators", "name"),
        ("collaborators", "registered"),
    ]
    schema = SimplejsonBlogSchema()
    text = schema.dumps(blog, publish_paths=paths)
    assert simplejson.loads(text) == schema.dump(blog, publish_paths=paths)


def test_dumps_invalid_paths_raise_value_error():
    with pytest.raises(ValueError):
        BlogSchema().dumps(make_blog(), publish_paths=[("user", "age")])


# ---------------------------------------------------------------------------
# Concurrency / re-entrancy on a shared schema instance
# ---------------------------------------------------------------------------


class GatedBlogSchema(BlogSchema):
    """Root post_dump that blocks (or raises) only for a title-only publish
    of ``gated_title``. All other payload shapes pass through immediately."""

    def __init__(
        self,
        *args: Any,
        gated_title: str = "GATED",
        fail: bool = False,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.entered = threading.Event()
        self.release = threading.Event()
        self.gated_title = gated_title
        self.fail = fail

    @post_dump
    def gate(self, data: Any, many, **kwargs: Any) -> Any:
        if (
            isinstance(data, dict)
            and set(data) == {"title"}
            and data.get("title") == self.gated_title
        ):
            self.entered.set()
            self.release.wait(timeout=10)
            if self.fail:
                raise RuntimeError("gated post_dump failed")
        return data


def test_parallel_different_paths_on_one_schema_instance():
    blog = make_blog()
    schema = BlogSchema()
    paths_a = [("title",), ("user", "name"), ("collaborators", "name")]
    paths_b = [
        ("id",),
        ("user", "registered"),
        ("collaborators", "finger_count"),
    ]
    expected_a = {
        "title": "Monty's blog",
        "user": {"name": "Monty"},
        "collaborators": [{"name": "Mick"}, {"name": "Keith"}],
    }
    expected_b = {
        "id": "blog-1",
        "user": {"registered": True},
        "collaborators": [{"finger_count": 10}, {"finger_count": 10}],
    }

    outcomes: list[tuple[str, Any, BaseException | None]] = []
    lock = threading.Lock()

    def worker(label: str, paths: list[tuple[str, ...]], expected: dict) -> None:
        try:
            value = schema.dump(blog, publish_paths=paths)
            assert value == expected
            with lock:
                outcomes.append((label, value, None))
        except BaseException as exc:  # noqa: BLE001 - reported to the test
            with lock:
                outcomes.append((label, None, exc))

    threads = [
        threading.Thread(target=worker, args=(label, paths, expected))
        for label, paths, expected in (
            ("A", paths_a, expected_a),
            ("B", paths_b, expected_b),
        )
        for _ in range(6)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=15)

    assert all(not thread.is_alive() for thread in threads)
    assert len(outcomes) == 12
    failures = [item for item in outcomes if item[2] is not None]
    assert failures == []


def test_blocking_post_dump_does_not_block_normal_or_other_publish():
    blog = make_blog()
    blog.title = "GATED"
    schema = GatedBlogSchema(gated_title="GATED")
    schema.dump(blog)  # warm field/schema caches

    result: dict[str, Any] = {}
    error: dict[str, BaseException] = {}

    def blocked_publish() -> None:
        try:
            result["value"] = schema.dump(blog, publish_paths=[("title",)])
        except BaseException as exc:  # noqa: BLE001
            error["error"] = exc

    blocked_thread = threading.Thread(target=blocked_publish)
    blocked_thread.start()
    assert schema.entered.wait(timeout=5), "gated hook was never entered"

    # A regular full dump on the same schema instance completes immediately.
    normal = schema.dump(blog)
    assert normal["title"] == "GATED"
    assert "user" in normal
    assert "collaborators" in normal

    # A different publish list on the same instance also completes.
    other = schema.dump(blog, publish_paths=[("user", "name"), ("collaborators", "id")])
    assert other == {
        "user": {"name": "Monty"},
        "collaborators": [{"id": "collab-1"}, {"id": "collab-2"}],
    }

    schema.release.set()
    blocked_thread.join(timeout=10)
    assert not blocked_thread.is_alive()
    assert error == {}
    assert result["value"] == {"title": "GATED"}


def test_raising_post_dump_on_one_publish_does_not_affect_others():
    blog = make_blog()
    blog.title = "GATED"
    schema = GatedBlogSchema(gated_title="GATED", fail=True)
    schema.dump(blog)

    error: dict[str, BaseException] = {}
    result: dict[str, Any] = {}

    def blocked_publish() -> None:
        try:
            result["value"] = schema.dump(blog, publish_paths=[("title",)])
        except BaseException as exc:  # noqa: BLE001
            error["error"] = exc

    blocked_thread = threading.Thread(target=blocked_publish)
    blocked_thread.start()
    assert schema.entered.wait(timeout=5)

    normal = schema.dump(blog)
    assert normal["user"]["name"] == "Monty"
    other = schema.dump(blog, publish_paths=[("user", "registered")])
    assert other == {"user": {"registered": True}}

    schema.release.set()
    blocked_thread.join(timeout=10)
    assert not blocked_thread.is_alive()
    assert isinstance(error.get("error"), RuntimeError)
    assert "value" not in result

    # The shared schema remains usable for other calls.
    assert schema.dump(blog, publish_paths=[("user", "name")]) == {
        "user": {"name": "Monty"}
    }


class ReentrantBlogSchema(BlogSchema):
    def __init__(self, *args: Any, blog: Blog | None = None, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._blog = blog
        self.same_instance_full: dict | None = None
        self.independent_full: dict | None = None

    @post_dump
    def reenter_normal_dump(self, data: dict, many, **kwargs: Any) -> dict:
        if isinstance(data, dict) and set(data) == {"user"}:
            assert self._blog is not None
            # Ordinary dump on the same schema instance: all fields read.
            self.same_instance_full = self.dump(self._blog)
            # Ordinary dump via an independent schema instance.
            self.independent_full = BlogSchema().dump(self._blog)
        return data


def test_reentrant_normal_dump_inside_hook_reads_fields_normally():
    blog = make_blog()
    schema = ReentrantBlogSchema(blog=blog)

    result = schema.dump(blog, publish_paths=[("user", "name")])
    assert result == {"user": {"name": "Monty"}}

    full = BlogSchema().dump(blog)
    assert schema.same_instance_full == full
    assert schema.independent_full == full
    # Fields outside the publish list were read by the re-entrant dump.
    assert schema.same_instance_full["user"]["various_data"] == (blog.user.various_data)
    assert schema.same_instance_full["collaborators"][0]["hair_colors"] == (
        blog.collaborators[0].hair_colors
    )


class ReentrantSecretBlogSchema(SecretBlogSchema):
    def __init__(self, *args: Any, blog: Blog | None = None, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._blog = blog
        self.full_inside_hook: dict | None = None

    @post_dump
    def reenter_secret_dump(self, data: dict, many, **kwargs: Any) -> dict:
        if isinstance(data, dict) and set(data) == {"title"}:
            assert self._blog is not None
            self.full_inside_hook = self.dump(self._blog)
        return data


def test_reentrant_normal_dump_reads_guarded_getter():
    secret_author = SecretUser(name="Secret Author")
    blog = Blog("Secret blog", user=secret_author)
    schema = ReentrantSecretBlogSchema(blog=blog)

    schema.dump(blog, publish_paths=[("title",)])

    # The publish itself only read the title; the re-entrant ordinary dump
    # inside the hook reads the secret getter under normal rules.
    assert secret_author.secret_reads == 1
    assert schema.full_inside_hook is not None
    assert schema.full_inside_hook["user"]["secret_token"] == "top-secret"


def test_blocking_hook_bound_to_independent_schema_instance():
    blog = make_blog()
    blog.title = "GATED-INDEPENDENT"

    gated = GatedBlogSchema(gated_title="GATED-INDEPENDENT")
    shared = BlogSchema()  # independent schema instance over the same data
    shared.dump(blog)

    error: dict[str, BaseException] = {}
    result: dict[str, Any] = {}

    def gated_publish() -> None:
        try:
            result["value"] = gated.dump(blog, publish_paths=[("title",)])
        except BaseException as exc:  # noqa: BLE001
            error["error"] = exc

    gated_thread = threading.Thread(target=gated_publish)
    gated_thread.start()
    assert gated.entered.wait(timeout=5)

    # Calls on the independent shared schema are unaffected by the gate.
    assert shared.dump(blog, publish_paths=[("user", "name")]) == {
        "user": {"name": "Monty"}
    }
    assert shared.dump(blog)["title"] == "GATED-INDEPENDENT"

    gated.release.set()
    gated_thread.join(timeout=10)
    assert not gated_thread.is_alive()
    assert error == {}
    assert result["value"] == {"title": "GATED-INDEPENDENT"}
