"""Regression tests for path-based public validation diagnostics.

Covers ``Schema.load(..., public_errors=True)`` and
``Schema.validate(..., public_errors=True)`` as specified:

* the diagnostic shape ``{"issues": [{"path": [...], "code": ...}]}``;
* root-relative paths using ``data_key``/field names and zero-based indices
  for ``many`` and ``List`` elements (even with ``index_errors=False``);
* the ``field``/``unknown``/``schema`` codes and collapse rules for ``Dict``
  and custom fields;
* callback location rules for ``pre_load``/``post_load``/schema validators;
* the public ``ValidationError`` contract (public-only messages/args,
  ``data``/``valid_data`` ``None``, no chained detailed error);
* ``handle_error`` invocation at every schema level;
* preservation of success results, hook behavior, partial nested data for
  ``skip_on_field_errors=False`` validators, and isolation under
  concurrency/reentrancy.
"""

from __future__ import annotations

import json
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

from marshmallow import (
    RAISE,
    Schema,
    ValidationError,
    fields,
    post_load,
    pre_load,
    validates,
    validates_schema,
)


def issue_pairs(diagnostic):
    """Return the diagnostic issues as a set of ``(path_tuple, code)``."""
    return {(tuple(issue["path"]), issue["code"]) for issue in diagnostic["issues"]}


def public_issues(exc):
    assert isinstance(exc, ValidationError)
    return issue_pairs(exc.messages)


def load_public(schema, data, **kwargs):
    with pytest.raises(ValidationError) as excinfo:
        schema.load(data, public_errors=True, **kwargs)
    return excinfo.value


class TestPublicErrorsFlag:
    @pytest.mark.parametrize("value", [True, False])
    def test_bool_accepted(self, value):
        schema = Schema.from_dict({"name": fields.Str()})()
        if value:
            result = schema.load({"name": "ok"}, public_errors=value)
            assert result == {"name": "ok"}
        else:
            assert schema.load({"name": "ok"}, public_errors=value) == {"name": "ok"}

    @pytest.mark.parametrize(
        "value", [1, 0, None, "true", "False", "yes", object(), [], {}]
    )
    def test_non_bool_raises_value_error_for_load(self, value):
        schema = Schema.from_dict({"name": fields.Str()})()
        with pytest.raises(ValueError, match="public_errors must be a boolean"):
            schema.load({"name": "ok"}, public_errors=value)

    @pytest.mark.parametrize(
        "value", [1, 0, None, "true", "False", "yes", object(), [], {}]
    )
    def test_non_bool_raises_value_error_for_validate(self, value):
        schema = Schema.from_dict({"name": fields.Str()})()
        with pytest.raises(ValueError, match="public_errors must be a boolean"):
            schema.validate({"name": "ok"}, public_errors=value)

    def test_value_error_before_hooks_run(self):
        ran = []

        class HookSchema(Schema):
            name = fields.Str()

            @pre_load
            def hook(self, data, **kwargs):
                ran.append(True)
                return data

        with pytest.raises(ValueError):
            HookSchema().load({"name": "ok"}, public_errors=1)
        assert ran == []

    def test_omitted_and_false_keep_legacy_detailed_errors(self):
        class MySchema(Schema):
            age = fields.Int()

        data = {"age": "not-an-int"}
        for kwargs in ({}, {"public_errors": False}):
            with pytest.raises(ValidationError) as excinfo:
                MySchema().load(data, **kwargs)
            exc = excinfo.value
            assert exc.messages == {"age": ["Not a valid integer."]}
            assert exc.data == data
            assert exc.valid_data == {}
            assert "age" in exc.messages

        assert MySchema().validate(data) == {"age": ["Not a valid integer."]}
        assert MySchema().validate(data, public_errors=False) == {
            "age": ["Not a valid integer."]
        }


class TestBasicDiagnostics:
    def test_load_reports_field_issues_in_declaration_order(self):
        class MySchema(Schema):
            name = fields.Str()
            age = fields.Int()

        exc = load_public(MySchema(), {"name": 123, "age": "nope"})
        assert exc.messages == {
            "issues": [
                {"path": ["name"], "code": "field"},
                {"path": ["age"], "code": "field"},
            ]
        }
        # The diagnostic is plain JSON-serializable data.
        json.dumps(exc.messages)

    def test_validate_returns_same_diagnostic(self):
        class MySchema(Schema):
            name = fields.Str()
            age = fields.Int()

        data = {"name": 123, "age": "nope"}
        result = MySchema().validate(data, public_errors=True)
        assert result == {
            "issues": [
                {"path": ["name"], "code": "field"},
                {"path": ["age"], "code": "field"},
            ]
        }

    def test_validate_success_returns_empty_dict(self):
        class MySchema(Schema):
            name = fields.Str()

        assert MySchema().validate({"name": "Ada"}, public_errors=True) == {}

    def test_public_exception_contract(self):
        secret = "SUPER_SECRET_VALIDATOR_MESSAGE"

        class MySchema(Schema):
            age = fields.Int()

            @validates("age")
            def check_age(self, value):
                raise ValidationError(secret)

        exc = load_public(MySchema(), {"age": -1})
        # messages and args contain only the public diagnostic
        assert set(exc.messages) == {"issues"}
        assert exc.args == (exc.messages,)
        assert exc.messages["issues"] == [{"path": ["age"], "code": "field"}]
        # No raw input or converted data on the raised exception
        assert exc.data is None
        assert exc.valid_data is None
        # The original detailed error is not reachable through the chain
        assert exc.__cause__ is None
        assert exc.__context__ is None
        chain = []
        current = exc
        while current is not None:
            chain.append(current)
            current = current.__cause__ or current.__context__
        assert all(secret not in str(item) for item in chain)
        assert secret not in str(exc)
        assert secret not in repr(exc)

    def test_validator_text_is_not_leaked(self):
        class MySchema(Schema):
            name = fields.Str()

            @validates("name")
            def check_name(self, value):
                raise ValidationError("the validator wrote a private message")

        exc = load_public(MySchema(), {"name": "x"})
        assert exc.messages == {"issues": [{"path": ["name"], "code": "field"}]}
        assert "private message" not in str(exc.messages)
        assert "private message" not in str(exc)


class TestPaths:
    def test_data_key_takes_precedence_over_field_name(self):
        class MySchema(Schema):
            name = fields.Str(data_key="userName")

        exc = load_public(MySchema(), {"userName": 42})
        assert issue_pairs(exc.messages) == {
            (("userName",), "field"),
        }

    def test_many_uses_zero_based_indices(self):
        class MySchema(Schema):
            name = fields.Str()

        schema = MySchema(many=True)
        exc = load_public(
            schema,
            [{"name": "ok"}, {"name": 1}, {"name": "ok"}, {"name": 2}],
        )
        assert issue_pairs(exc.messages) == {
            ((1, "name"), "field"),
            ((3, "name"), "field"),
        }

    def test_indices_present_when_index_errors_disabled(self):
        class MySchema(Schema):
            name = fields.Int()

            class Meta:
                index_errors = False

        exc = load_public(
            MySchema(many=True),
            [{"name": 1}, {"name": "bad"}, {"name": "also-bad"}],
        )
        assert issue_pairs(exc.messages) == {
            ((1, "name"), "field"),
            ((2, "name"), "field"),
        }

    def test_list_scalar_elements_use_indices(self):
        class MySchema(Schema):
            tags = fields.List(fields.Str())

        exc = load_public(MySchema(), {"tags": ["a", 2, "c", 3]})
        assert issue_pairs(exc.messages) == {
            (("tags", 1), "field"),
            (("tags", 3), "field"),
        }

    def test_list_wrong_container_type_records_field_at_list(self):
        class MySchema(Schema):
            tags = fields.List(fields.Str())

        exc = load_public(MySchema(), {"tags": "not-a-list"})
        assert issue_pairs(exc.messages) == {(("tags",), "field")}

    def test_list_of_nested_uses_indices_and_nested_paths(self):
        class Child(Schema):
            name = fields.Str()

        class Parent(Schema):
            children = fields.List(fields.Nested(Child))

        exc = load_public(
            Parent(),
            {
                "children": [
                    {"name": "ok"},
                    {"name": 1},
                    {"name": "ok"},
                ]
            },
        )
        assert issue_pairs(exc.messages) == {
            (("children", 1, "name"), "field"),
        }

    def test_nested_field_paths(self):
        class Child(Schema):
            name = fields.Str()
            age = fields.Int(data_key="ageNum")

        class Parent(Schema):
            child = fields.Nested(Child)

        exc = load_public(Parent(), {"child": {"name": 1, "ageNum": "x"}})
        assert issue_pairs(exc.messages) == {
            (("child", "name"), "field"),
            (("child", "ageNum"), "field"),
        }

    def test_nested_data_key(self):
        class Child(Schema):
            name = fields.Str()

        class Parent(Schema):
            kid = fields.Nested(Child, data_key="child")

        exc = load_public(Parent(), {"child": {"name": 1}})
        assert issue_pairs(exc.messages) == {
            (("child", "name"), "field"),
        }

    def test_nested_many_paths(self):
        class Child(Schema):
            name = fields.Str()

        class Parent(Schema):
            children = fields.Nested(Child, many=True)

        exc = load_public(Parent(), {"children": [{"name": 1}, {"name": 2}]})
        assert issue_pairs(exc.messages) == {
            (("children", 0, "name"), "field"),
            (("children", 1, "name"), "field"),
        }

    def test_many_root_with_nested(self):
        class Child(Schema):
            name = fields.Str()

        class Parent(Schema):
            child = fields.Nested(Child)

        exc = load_public(
            Parent(many=True),
            [{"child": {"name": "ok"}}, {"child": {"name": 1}}],
        )
        assert issue_pairs(exc.messages) == {
            ((1, "child", "name"), "field"),
        }

    def test_nested_list_of_nested_deep_paths(self):
        class GrandChild(Schema):
            value = fields.Int()

        class Child(Schema):
            items = fields.List(fields.Nested(GrandChild))

        class Root(Schema):
            child = fields.Nested(Child)

        exc = load_public(Root(), {"child": {"items": [{"value": 1}, {"value": "x"}]}})
        assert issue_pairs(exc.messages) == {
            (("child", "items", 1, "value"), "field"),
        }


class TestUnknownAndTypeErrors:
    def test_multiple_unknown_keys_collapse_to_one_unknown_at_object(self):
        class MySchema(Schema):
            name = fields.Str()

        exc = load_public(
            MySchema(unknown=RAISE),
            {"name": "ok", "extra_one": 1, "extra_two": 2},
        )
        assert exc.messages == {"issues": [{"path": [], "code": "unknown"}]}

    def test_unknown_inside_nested_records_at_nested_object_without_key(self):
        class Child(Schema):
            name = fields.Str()

        class Parent(Schema):
            child = fields.Nested(Child, unknown=RAISE)

        exc = load_public(Parent(), {"child": {"name": "ok", "mystery": 1}})
        assert exc.messages == {"issues": [{"path": ["child"], "code": "unknown"}]}

    def test_unknown_in_many_element_uses_index(self):
        class MySchema(Schema):
            name = fields.Str()

            class Meta:
                unknown = RAISE

        exc = load_public(
            MySchema(many=True),
            [{"name": "ok"}, {"name": "ok", "bogus": 1}],
        )
        assert exc.messages == {"issues": [{"path": [1], "code": "unknown"}]}

    def test_unknown_in_list_nested_uses_element_index(self):
        class Child(Schema):
            name = fields.Str()

        class Parent(Schema):
            children = fields.List(fields.Nested(Child, unknown=RAISE))

        exc = load_public(
            Parent(),
            {"children": [{"name": "ok"}, {"name": "ok", "x": 1}]},
        )
        assert exc.messages == {
            "issues": [{"path": ["children", 1], "code": "unknown"}]
        }

    def test_root_object_type_error(self):
        class MySchema(Schema):
            name = fields.Str()

        exc = load_public(MySchema(), [1, 2, 3])
        assert exc.messages == {"issues": [{"path": [], "code": "schema"}]}

    def test_many_root_receiving_mapping_is_schema_at_root(self):
        class MySchema(Schema):
            name = fields.Str()

        exc = load_public(MySchema(many=True), {"name": "ok"})
        assert exc.messages == {"issues": [{"path": [], "code": "schema"}]}

    def test_non_mapping_many_element_is_schema_at_index(self):
        class MySchema(Schema):
            name = fields.Str()

        exc = load_public(MySchema(many=True), [1, {"name": "ok"}, "x"])
        assert issue_pairs(exc.messages) == {
            ((0,), "schema"),
            ((2,), "schema"),
        }

    def test_nested_scalar_type_error_is_schema_at_field_path(self):
        class Child(Schema):
            name = fields.Str()

        class Parent(Schema):
            child = fields.Nested(Child)

        exc = load_public(Parent(), {"child": 42})
        assert exc.messages == {"issues": [{"path": ["child"], "code": "schema"}]}

    def test_nested_many_wrong_collection_type_is_field_at_key(self):
        class Child(Schema):
            name = fields.Str()

        class Parent(Schema):
            children = fields.Nested(Child, many=True)

        exc = load_public(Parent(), {"children": "nope"})
        assert exc.messages == {"issues": [{"path": ["children"], "code": "field"}]}


class TestContainerCollapse:
    def test_dict_errors_recorded_only_at_field(self):
        class MySchema(Schema):
            meta = fields.Dict(keys=fields.Str(), values=fields.Int())

        exc = load_public(MySchema(), {"meta": {"a": "not-an-int"}})
        assert exc.messages == {"issues": [{"path": ["meta"], "code": "field"}]}

    def test_dict_without_inner_fields_still_collapses(self):
        class MySchema(Schema):
            meta = fields.Dict()

        exc = load_public(MySchema(), {"meta": 42})
        assert exc.messages == {"issues": [{"path": ["meta"], "code": "field"}]}

    def test_dict_inside_list_collapses_to_element_index(self):
        class MySchema(Schema):
            items = fields.List(fields.Dict(keys=fields.Str(), values=fields.Int()))

        exc = load_public(MySchema(), {"items": [{"a": 1}, {"b": "bad"}]})
        assert exc.messages == {"issues": [{"path": ["items", 1], "code": "field"}]}

    def test_custom_field_error_collapses_to_field(self):
        class DeepCustomField(fields.Field):
            def _deserialize(self, value, attr, data, **kwargs):
                raise ValidationError({"deep": {"path": ["private"]}})

        class MySchema(Schema):
            custom = DeepCustomField()
            plain = fields.Str()

        exc = load_public(MySchema(), {"custom": 1, "plain": 2})
        assert issue_pairs(exc.messages) == {
            (("custom",), "field"),
            (("plain",), "field"),
        }


class TestCallbacks:
    def test_pre_load_single_object_records_schema_at_root(self):
        class MySchema(Schema):
            name = fields.Str()

            @pre_load
            def prep(self, data, **kwargs):
                if data.get("name") == "boom":
                    raise ValidationError("pre-load secret", field_name="name")
                return data

        exc = load_public(MySchema(), {"name": "boom"})
        assert exc.messages == {"issues": [{"path": [], "code": "schema"}]}
        assert "pre-load secret" not in str(exc.messages)

    def test_pre_load_per_item_many_uses_index(self):
        class MySchema(Schema):
            name = fields.Str()

            @pre_load
            def prep(self, item, many, **kwargs):
                if item.get("name") == "boom":
                    raise ValidationError("pre-load item secret")
                return item

        exc = load_public(
            MySchema(many=True),
            [{"name": "ok"}, {"name": "boom"}, {"name": "ok"}],
        )
        assert exc.messages == {"issues": [{"path": [1], "code": "schema"}]}

    def test_pre_load_pass_many_records_at_collection_root(self):
        class MySchema(Schema):
            name = fields.Str()

            @pre_load(pass_many=True)
            def prep_all(self, data, **kwargs):
                raise ValidationError({"self_reported": ["ignored"]})

        exc = load_public(MySchema(many=True), [{"name": "ok"}])
        assert exc.messages == {"issues": [{"path": [], "code": "schema"}]}

    def test_paths_follow_data_returned_by_pre_load(self):
        class MySchema(Schema):
            name = fields.Str()

            @pre_load(pass_many=True)
            def unwrap_envelope(self, data, **kwargs):
                # The validated data is the unwrapped payload, not the
                # envelope the caller originally sent.
                return data["payload"]

        exc = load_public(MySchema(), {"payload": {"name": 1}})
        assert exc.messages == {"issues": [{"path": ["name"], "code": "field"}]}

    def test_post_load_single_records_schema_at_root(self):
        class MySchema(Schema):
            n = fields.Int()

            @post_load
            def after(self, item, **kwargs):
                if item["n"] == 999:
                    raise ValidationError("post-load secret")
                return item

        exc = load_public(MySchema(), {"n": 999})
        assert exc.messages == {"issues": [{"path": [], "code": "schema"}]}
        assert "post-load secret" not in str(exc.messages)

    def test_post_load_per_item_many_uses_index(self):
        class MySchema(Schema):
            n = fields.Int()

            @post_load
            def after(self, item, many, **kwargs):
                if item["n"] == 7:
                    raise ValidationError("post-load item secret")
                return item

        exc = load_public(MySchema(many=True), [{"n": 1}, {"n": 7}])
        assert exc.messages == {"issues": [{"path": [1], "code": "schema"}]}

    def test_validates_schema_single_ignores_self_reported_paths(self):
        class MySchema(Schema):
            n = fields.Int()

            @validates_schema
            def check(self, data, **kwargs):
                raise ValidationError(
                    {"bogus": ["validator text"]}, field_name="some_field"
                )

        exc = load_public(MySchema(), {"n": 1})
        assert exc.messages == {"issues": [{"path": [], "code": "schema"}]}
        assert "validator text" not in str(exc.messages)

    def test_validates_schema_many_per_item_uses_index(self):
        class MySchema(Schema):
            n = fields.Int()

            @validates_schema
            def check(self, data, **kwargs):
                if data["n"] < 0:
                    raise ValidationError("bad")

        exc = load_public(
            MySchema(many=True),
            [{"n": 1}, {"n": -1}, {"n": -2}],
        )
        assert issue_pairs(exc.messages) == {
            ((1,), "schema"),
            ((2,), "schema"),
        }

    def test_validates_schema_pass_many_records_at_collection(self):
        class MySchema(Schema):
            n = fields.Int()

            @validates_schema(pass_many=True)
            def check_all(self, data, **kwargs):
                if len(data) > 1:
                    raise ValidationError("bad collection")

        exc = load_public(MySchema(many=True), [{"n": 1}, {"n": 2}])
        assert exc.messages == {"issues": [{"path": [], "code": "schema"}]}

    def test_validates_field_method_records_field_path(self):
        class MySchema(Schema):
            n = fields.Int()

            @validates("n")
            def check_n(self, value):
                if value < 0:
                    raise ValidationError("too small secret")

        exc = load_public(MySchema(), {"n": -1})
        assert exc.messages == {"issues": [{"path": ["n"], "code": "field"}]}
        assert "too small secret" not in str(exc.messages)

    def test_validates_field_method_many_uses_index(self):
        class MySchema(Schema):
            n = fields.Int()

            @validates("n")
            def check_n(self, value):
                if value < 0:
                    raise ValidationError("too small")

        exc = load_public(MySchema(many=True), [{"n": 1}, {"n": -1}])
        assert exc.messages == {"issues": [{"path": [1, "n"], "code": "field"}]}

    def test_duplicate_position_and_code_deduped(self):
        class MySchema(Schema):
            n = fields.Int()

            @validates_schema
            def first(self, data, **kwargs):
                raise ValidationError("one")

            @validates_schema
            def second(self, data, **kwargs):
                raise ValidationError("two")

        exc = load_public(MySchema(), {"n": 1})
        assert exc.messages == {"issues": [{"path": [], "code": "schema"}]}


class TestBehaviorPreservation:
    def test_successful_load_result_unchanged(self):
        class Child(Schema):
            name = fields.Str(data_key="userName")
            age = fields.Int()

        class Parent(Schema):
            child = fields.Nested(Child)
            tags = fields.List(fields.Str())

        data = {
            "child": {"userName": "Ada", "age": 36},
            "tags": ["a", "b"],
        }
        schema = Parent()
        assert schema.load(data) == schema.load(data, public_errors=True)
        assert schema.load(data, public_errors=False) == {
            "child": {"name": "Ada", "age": 36},
            "tags": ["a", "b"],
        }
        assert schema.validate(data, public_errors=True) == {}

    def test_loads_supports_public_errors(self):
        class MySchema(Schema):
            n = fields.Int()

        with pytest.raises(ValidationError) as excinfo:
            MySchema().loads(json.dumps({"n": "bad"}), public_errors=True)
        assert excinfo.value.messages == {"issues": [{"path": ["n"], "code": "field"}]}

    def test_handle_error_root_receives_public_exception_and_none_data(self):
        calls = []

        class MySchema(Schema):
            n = fields.Int()

            def handle_error(self, error, data, *, many, partial, **kwargs):
                calls.append(
                    {
                        "messages": error.messages,
                        "is_validation_error": isinstance(error, ValidationError),
                        "data": data,
                        "many": many,
                        "partial": partial,
                    }
                )

        with pytest.raises(ValidationError):
            MySchema(many=True).load([{"n": "bad"}], public_errors=True, partial=True)

        assert len(calls) == 1
        call = calls[0]
        assert call["is_validation_error"]
        assert call["messages"] == {"issues": [{"path": [0, "n"], "code": "field"}]}
        assert call["data"] is None
        assert call["many"] is True
        assert call["partial"] is True

    def test_handle_error_at_nested_level(self):
        child_calls = []
        parent_calls = []

        class Child(Schema):
            name = fields.Str()

            def handle_error(self, error, data, *, many, partial, **kwargs):
                child_calls.append((error.messages, data, many, partial))

        class Parent(Schema):
            child = fields.Nested(Child)

            def handle_error(self, error, data, *, many, partial, **kwargs):
                parent_calls.append((error.messages, data, many, partial))

        with pytest.raises(ValidationError) as excinfo:
            Parent().load(
                {"child": {"name": 1}},
                public_errors=True,
                partial=("child.name",),
            )

        assert excinfo.value.messages == {
            "issues": [{"path": ["child", "name"], "code": "field"}]
        }
        assert len(child_calls) == 1
        child_messages, child_data, child_many, child_partial = child_calls[0]
        assert child_messages == {
            "issues": [{"path": ["child", "name"], "code": "field"}]
        }
        assert child_data is None
        assert child_many is False
        assert child_partial == ["name"]

        assert len(parent_calls) == 1
        parent_messages, parent_data, parent_many, parent_partial = parent_calls[0]
        assert parent_messages == {
            "issues": [{"path": ["child", "name"], "code": "field"}]
        }
        assert parent_data is None
        assert parent_many is False
        assert parent_partial == ("child.name",)

    def test_handle_error_raising_custom_error_still_propagates(self):
        class CustomBoomError(Exception):
            pass

        class MySchema(Schema):
            n = fields.Int()

            def handle_error(self, error, data, *, many, partial, **kwargs):
                raise CustomBoomError("boom")

        with pytest.raises(CustomBoomError):
            MySchema().load({"n": "bad"}, public_errors=True)

        with pytest.raises(CustomBoomError):
            MySchema().validate({"n": "bad"}, public_errors=True)

    def test_skip_on_field_errors_false_sees_partial_nested_data(self):
        seen = {}

        class Child(Schema):
            name = fields.Str(required=True)
            age = fields.Int()

        class Parent(Schema):
            child = fields.Nested(Child)

            @validates_schema(skip_on_field_errors=False)
            def inspect(self, data, **kwargs):
                child = data.get("child")
                seen["child_age"] = (
                    child.get("age") if isinstance(child, dict) else None
                )

        with pytest.raises(ValidationError):
            Parent().load({"child": {"age": "3"}}, public_errors=True)

        assert seen["child_age"] == 3

    def test_skip_on_field_errors_false_sees_partial_list_nested_data(self):
        seen = {}

        class Child(Schema):
            name = fields.Str(required=True)
            age = fields.Int()

        class Parent(Schema):
            kids = fields.List(fields.Nested(Child))

            @validates_schema(skip_on_field_errors=False)
            def inspect(self, data, **kwargs):
                seen["ages"] = [kid.get("age") for kid in data.get("kids", [])]

        with pytest.raises(ValidationError):
            Parent().load(
                {"kids": [{"age": "4"}, {"name": "ok", "age": "5"}]},
                public_errors=True,
            )

        assert seen["ages"] == [4, 5]

    def test_concurrent_public_and_legacy_calls_share_schema(self):
        class MySchema(Schema):
            n = fields.Int()

        schema = MySchema()
        barrier = threading.Barrier(8)

        def public_worker():
            barrier.wait()
            try:
                schema.load({"n": "bad"}, public_errors=True)
            except ValidationError as exc:
                return ("public", issue_pairs(exc.messages))
            else:
                return ("public", None)

        def legacy_worker():
            barrier.wait()
            try:
                schema.load({"n": "bad"})
            except ValidationError as exc:
                return ("legacy", exc.messages)
            else:
                return ("legacy", None)

        with ThreadPoolExecutor(max_workers=8) as pool:
            futures = [
                pool.submit(public_worker) if i % 2 == 0 else pool.submit(legacy_worker)
                for i in range(64)
            ]
            results = [future.result() for future in futures]

        public_results = [payload for kind, payload in results if kind == "public"]
        legacy_results = [payload for kind, payload in results if kind == "legacy"]
        assert public_results
        assert legacy_results
        assert all(payload == {(("n",), "field")} for payload in public_results)
        assert all(
            payload == {"n": ["Not a valid integer."]} for payload in legacy_results
        )

    def test_reentrant_legacy_call_from_public_callback_keeps_detailed_errors(self):
        seen_legacy = []

        class MySchema(Schema):
            n = fields.Int()
            reentering = False

            @validates_schema
            def reenter(self, data, **kwargs):
                if not self.reentering and data.get("n") == 1:
                    self.reentering = True
                    try:
                        try:
                            self.load({"n": "not-an-int"})
                        except ValidationError as exc:
                            seen_legacy.append(exc.messages)
                    finally:
                        self.reentering = False

        schema = MySchema()
        assert schema.load({"n": 1}, public_errors=True) == {"n": 1}
        assert seen_legacy == [{"n": ["Not a valid integer."]}]

    def test_reentrant_legacy_nested_call_from_public_callback_is_detailed(self):
        seen_legacy = []

        class Inner(Schema):
            x = fields.Int()

        class Outer(Schema):
            child = fields.Nested(Inner)

            @validates_schema
            def reenter(self, data, **kwargs):
                try:
                    self.load({"child": {"x": "bad"}})
                except ValidationError as exc:
                    seen_legacy.append(exc.messages)

        # The outer payload is valid, so the public call succeeds; the
        # re-entered legacy call must still report the detailed nested tree.
        assert Outer().load({"child": {"x": 1}}, public_errors=True) == {
            "child": {"x": 1}
        }
        assert seen_legacy == [{"child": {"x": ["Not a valid integer."]}}]

    def test_public_call_does_not_store_mode_on_schema(self):
        class MySchema(Schema):
            n = fields.Int()

        schema = MySchema()
        before = dict(schema.__dict__)
        with pytest.raises(ValidationError):
            schema.load({"n": "bad"}, public_errors=True)
        after = dict(schema.__dict__)
        assert before == after
