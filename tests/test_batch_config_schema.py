import json

import jsonschema

from ramappy.pipeline.configuration import batch_config_json_schema


def _core_schema():
    # Round-trip through JSON, as a schema served over HTTP would be.
    return json.loads(json.dumps(batch_config_json_schema(include_plugins=False), sort_keys=True))


def test_schema_is_valid_and_validates_configs():
    schema = _core_schema()
    jsonschema.Draft202012Validator.check_schema(schema)
    validator = jsonschema.Draft202012Validator(schema)

    ok = {"input": {"format": "csv"}, "pipeline": [{"name": "normalize", "params": {}}]}
    assert list(validator.iter_errors(ok)) == []

    bad = {"input": {"format": "nope"}, "pipeline": [{"name": "nope"}]}
    assert list(validator.iter_errors(bad))
