import copy
import json
import math

from jsonschema import Draft202012Validator


def reject_constant(value):
    raise ValueError("Nonfinite JSON number")


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON key")
        result[key] = value
    return result


def finite_float(value):
    parsed = float(value)
    if not math.isfinite(parsed):
        raise ValueError("Nonfinite JSON number")
    return parsed


def parse_json(text):
    return json.loads(
        text,
        parse_constant=reject_constant,
        parse_float=finite_float,
        object_pairs_hook=unique_object,
    )


def build_schemas(declaration):
    fields = declaration.get("fields", [])
    if declaration["type"] == "note":
        fields = [{"key": "note", "label": "Clinical note", "type": "string"}]
    elif declaration["type"] != "form" or not fields:
        raise ValueError("Unsupported output declaration")
    properties = {}
    for field in fields:
        kind = field["type"]
        field_type = {"single_select": "string", "multi_select": "array"}.get(
            kind, kind
        )
        prop = {"type": [field_type, "null"]}
        description = field.get("description", "")
        if not description.strip():
            label = field.get("label", "")
            description = label if label.strip() else field["key"]
        parts = [description]
        if kind == "number":
            for bound in ("minimum", "maximum"):
                if bound in field:
                    parts.append(f"{bound.capitalize()}: {field[bound]}")
        context = declaration.get("context", {}).get(field["key"])
        if context is not None and context != "" and context != [] and context != {}:
            if not isinstance(context, str) or context.strip():
                rendered = (
                    context
                    if isinstance(context, str)
                    else json.dumps(context, ensure_ascii=False)
                )
                parts.append(f"Context: {rendered}")
        prop["description"] = "; ".join(parts)
        if kind == "single_select":
            prop["enum"] = list(dict.fromkeys([*field["enum"], None]))
        elif kind == "multi_select":
            prop["items"] = {"type": "string", "enum": field["enum"]}
        if kind == "number":
            for bound in ("minimum", "maximum"):
                if bound in field:
                    prop[bound] = field[bound]
        properties[field["key"]] = prop
    validation = {
        "type": "object",
        "properties": properties,
        "additionalProperties": False,
        "required": [],
    }
    Draft202012Validator.check_schema(validation)
    model = copy.deepcopy(validation)
    model["required"] = list(properties)
    for prop in model["properties"].values():
        for bound in ("minimum", "maximum"):
            if bound in prop:
                prop.pop(bound)
    return model, validation


def validate_output(data, schema):
    errors = [
        {
            "code": "schema_validation_failed",
            "path": list(error.absolute_path),
            "rule": error.validator,
        }
        for error in Draft202012Validator(schema).iter_errors(data)
    ]
    for key, value in data.items():
        if isinstance(value, str) and value.lstrip().startswith(("{", "[")):
            try:
                parse_json(value)
            except ValueError:
                errors.append({"code": "malformed_embedded_json", "path": [key]})
    return errors
