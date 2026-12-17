#!/usr/bin/env python3
import contextlib
import importlib.util
import io
import json
from pathlib import Path
from unittest import TestCase, main, mock

spec = importlib.util.spec_from_file_location("canary", Path(__file__).with_name("check-vendor-contracts.py"))
canary = importlib.util.module_from_spec(spec)
spec.loader.exec_module(canary)

class CanaryTests(TestCase):
    def test_google_rest_checks_scoped_properties_even_if_old_sdk_fields_remain(self):
        schemas = {}
        for path, expected in canary.GOOGLE_REST_FIELDS.items():
            name, field = path.split(".")
            schemas.setdefault(name, {"properties": {}})["properties"][field] = dict(expected)
        def missing():
            return canary.missing_required_fields("google_rest", json.dumps({"schemas": schemas}))
        mime = schemas["TextResponseFormat"]["properties"]["mimeType"]
        mime["enum"] = ["TEXT_PLAIN"]
        self.assertEqual(missing(), ["TextResponseFormat.mimeType"])
        mime["enum"].append("APPLICATION_JSON")
        self.assertEqual(missing(), [])
        generation = schemas["GenerationConfig"]["properties"]
        generation["responseSchema"] = {"$ref": "Schema"}
        generation["responseFormat"]["deprecated"] = True
        self.assertEqual(missing(), ["GenerationConfig.responseFormat"])
        generation["responseFormat"] = {"$ref": "Other"}
        self.assertEqual(missing(), ["GenerationConfig.responseFormat"])
        self.assertTrue(canary.missing_required_fields("google_rest", "[]"))
        self.assertTrue(canary.missing_required_fields("google_rest", "invalid JSON"))

    def test_openai_schema_metadata_is_not_a_wire_property(self):
        source = '''    ChatCompletionResponseMessage:
      examples:
        - content: hello
      properties:
        content:
          type: string
          examples:
            - hello
        nested:
          type: object
          properties:
            examples:
              type: array
            type:
              type: string
    Unrelated:
      properties:
        unrelated:
          type: string
'''
        self.assertEqual(canary.unmodelled_fields("openai", source, {"content"}),
                         ["examples", "nested", "type"])
        without_wire_examples = source.replace('            examples:\n              type: array\n', '')
        self.assertEqual(canary.unmodelled_fields("openai", without_wire_examples, {"content"}),
                         ["nested", "type"])

    def test_unreachable_contract_is_not_success(self):
        with mock.patch.object(canary, "fetch", return_value=None), mock.patch("sys.argv", ["canary"]), contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(canary.main(), 1)

    def test_promotion_removes_a_field_from_unmodelled_not_from_vendor(self):
        source = 'type Part struct {\nText string `json:"text,omitempty"`\n}\n'
        self.assertIn("text", canary.unmodelled_fields("google", source, set()))
        self.assertNotIn("text", canary.unmodelled_fields("google", source, {"text"}))

    def test_vllm_scope_ignores_requests_and_method_locals(self):
        source = ('class ChatCompletionRequest(Base):\n    request_only: str\n\n'
                  'class ChatMessage(Base):\n    reasoning: str | None\n'
                  '    response_extra: str\n    def method(self):\n'
                  '        method_local: str\n\n'
                  'class DeltaMessage(Base):\n    delta_extra: str\n\n'
                  'class Unrelated(Base):\n    unrelated: str\n')
        self.assertEqual(canary.unmodelled_fields("vllm", source, set()),
                         ["delta_extra", "response_extra"])

    def test_google_requires_wire_tags_at_the_reviewed_native_types(self):
        source = '''type Candidate struct {
    Reason string `json:"finishReason,omitempty"`
}
type GenerateContentResponse struct {
    Usage *Usage `json:"usageMetadata,omitempty"`
}
type GenerateContentResponseUsageMetadata struct {
    Prompt int `json:"promptTokenCount,omitempty"`
    Count int `json:"candidatesTokenCount,omitempty"`
}
'''
        self.assertEqual(canary.missing_required_fields("google", source), [])
        moved = source.replace('    Count int', '    // Count int')
        moved += 'type Other struct {\n    Count int `json:"candidatesTokenCount,omitempty"`\n}\n'
        self.assertEqual(canary.missing_required_fields("google", moved),
                         ["GenerateContentResponseUsageMetadata.candidatesTokenCount"])

    def test_vllm_missing_scope_is_reported(self):
        with contextlib.redirect_stderr(io.StringIO()) as stderr:
            self.assertEqual(canary.slice_document("vllm", "class Unrelated: pass"), "")
        self.assertIn("none of the expected response types", stderr.getvalue())

    def test_vllm_reasoning_is_required_on_message_and_delta_independently(self):
        fields = " ".join(canary.REQUIRED["vllm"])
        message = "class ChatMessage(Base):\n    reasoning: str | None\n"
        delta = "class DeltaMessage(Base):\n    reasoning: str | None\n"
        self.assertEqual(canary.missing_required_fields("vllm", fields + "\n" + message + delta), [])
        self.assertIn("DeltaMessage.reasoning", canary.missing_required_fields("vllm", fields + "\n" + message))
        self.assertIn("ChatMessage.reasoning", canary.missing_required_fields("vllm", fields + "\n" + delta))

    def test_sdk_members_are_compared_by_name_and_type(self):
        def read(members):
            source = f"ResponseOutputItem: TypeAlias = Annotated[Union[{members}], Info()]"
            return {"Items": canary.sdk_fields("openai", "ResponseOutputItem", source)}
        self.assertEqual(canary.sdk_findings("openai", read("A, B"), read("B, C")),
                         ["openai_sdk:removed:Items.A", "openai_sdk:added:Items.C"])
        self.assertFalse(canary.sdk_findings("openai", read("A, B"), read("B, A")))
        old = 'class ToolResultBlockParam(TypedDict):\n    status: Literal["completed"]'
        new = old.replace('"completed"', '"completed", "running"')
        before, after = [{"Result": canary.sdk_fields("anthropic", "ToolResultBlockParam", source)}
                         for source in (old, new)]
        change, = canary.sdk_findings("anthropic", before, after)
        self.assertRegex(change, r"^anthropic_sdk:changed:Result\.status@[0-9a-f]{16}$")
        latest = {"Result": {"status": "str"}}
        self.assertNotEqual([change], canary.sdk_findings("anthropic", before, latest))
        self.assertEqual([change], canary.sdk_findings("anthropic", before, after))

    def test_sdk_declarations_stay_on_their_own_types(self):
        go = ('type ToolCall struct {\n    ID string `json:"id,omitempty"`\n}\n'
              'type Other struct {\n    Name string `json:"name"`\n}\n')
        self.assertEqual(canary.sdk_fields("ollama", "ToolCall", go), {"id": "string,omitempty"})
        table = '| `stream` | *Optional[bool]* | optional | description |'
        self.assertEqual(canary.sdk_fields("mistral", "ChatCompletionRequest", table),
                         {"stream": "*Optional[bool]* optional"})
        self.assertEqual(canary.sdk_fields("mistral", "RequestedServiceTier", '- `"auto"`'),
                         {"auto": "member"})
        with self.assertRaises(ValueError):
            canary.sdk_fields("google", "FunctionResponse", go)

    def test_failed_sdk_extract_does_not_update_the_baseline(self):
        import json
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            baseline, report = Path(tmp) / "baseline", Path(tmp) / "report"
            baseline.write_text("{}")
            with mock.patch.object(canary, "BASELINE", baseline), \
                 mock.patch.object(canary, "SOURCES", {}), \
                 mock.patch.object(canary, "SDK_SCOPES", {"openai": {"sdk": ["ResponseOutputItem"]}}), \
                 mock.patch.object(canary, "fetch", return_value="renamed = True"), \
                 mock.patch("sys.argv", ["canary", "--update-baseline", "--report", str(report)]), \
                 contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(canary.main(), 1)
            self.assertEqual(json.loads(report.read_text())["findings"], ["openai_sdk:unparseable:ResponseOutputItem"])
            self.assertEqual(baseline.read_text(), "{}")

if __name__ == "__main__":
    main()
