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


def choices(values):
    return ", ".join(json.dumps(value) for value in dict.fromkeys(values))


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
        # A provider without native structured outputs (Bedrock, for most
        # models) gets the schema as a tool definition and does not hold the
        # answer to its enum, so the choices are spelt out, like the bounds.
        # Filly's yes/no questions take "true"/"false", which a model
        # otherwise answers "yes".
        if kind == "single_select":
            parts.append(f"Allowed values: {choices([*field['enum'], None])}")
        elif kind == "multi_select":
            parts.append(f"Allowed items: {choices(field['enum'])}")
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


def problems(data, schema):
    """Each way `data` breaks `schema`: the error that is stored, and what the
    repair request tells the model about it.

    Neither repeats a value from the answer, which is clinical data: the error
    names the field and the rule, the hint what the schema allows there.
    """
    for error in Draft202012Validator(schema).iter_errors(data):
        stored = {
            "code": "schema_validation_failed",
            "path": list(error.absolute_path),
            "rule": error.validator,
        }
        yield stored, repair_hint(error)
    for key, value in data.items():
        if isinstance(value, str) and value.lstrip().startswith(("{", "[")):
            try:
                parse_json(value)
            except ValueError:
                yield (
                    {"code": "malformed_embedded_json", "path": [key]},
                    f"{json.dumps(key)}: JSON that does not parse (cut off or "
                    "escaped twice); send it complete and escaped once",
                )


def repair_hint(error):
    path = list(error.absolute_path)
    where = json.dumps(path[0]) if path else "The answer"
    if len(path) > 1:
        where += f" item {path[1]}"
    rule, allowed = error.validator, error.validator_value
    if rule == "enum":
        return f"{where}: must be one of [{choices(allowed)}]"
    if rule == "type":
        types = allowed if isinstance(allowed, list) else [allowed]
        names = {"null": "null", "array": "a list", "object": "an object"}
        named = [names.get(name, f"a {name}") for name in types]
        return f"{where}: must be {' or '.join(named)}"
    if rule in ("minimum", "maximum"):
        return f"{where}: the {rule} is {allowed}"
    if rule == "additionalProperties":
        unknown = [
            key for key in error.instance if key not in error.schema["properties"]
        ]
        return "; ".join(
            f"{json.dumps(key)}: not a field of this form, leave it out"
            for key in unknown
        )
    return f"{where}: breaks the schema's {rule!r} rule"


def validate_output(data, schema):
    return [stored for stored, hint in problems(data, schema)]


def repair_hints(data, schema):
    return [hint for stored, hint in problems(data, schema)]
