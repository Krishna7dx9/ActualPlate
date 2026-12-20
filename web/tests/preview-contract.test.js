import test from "node:test";
import assert from "node:assert/strict";

import { buildPreviewDataUri } from "../preview-contract.js";


test("depth preview is exposed as a PNG data URI", () => {
  assert.equal(
    buildPreviewDataUri("depth", "iVBORw0KGgo="),
    "data:image/png;base64,iVBORw0KGgo=",
  );
});


test("DINO and SAM2 previews are exposed as JPEG data URIs", () => {
  assert.equal(
    buildPreviewDataUri("dino", "/9j/4AAQ"),
    "data:image/jpeg;base64,/9j/4AAQ",
  );
  assert.equal(
    buildPreviewDataUri("sam2", "/9j/4AAQ"),
    "data:image/jpeg;base64,/9j/4AAQ",
  );
});


test("unsupported steps and malformed bare Base64 are rejected", () => {
  assert.equal(buildPreviewDataUri("volume", "YWJj"), null);
  assert.equal(buildPreviewDataUri("depth", ""), null);
  assert.equal(buildPreviewDataUri("depth", "not base64"), null);
  assert.equal(
    buildPreviewDataUri("depth", "data:image/png;base64,AAAA"),
    null,
  );
  assert.equal(buildPreviewDataUri("depth", "/9j/4AAQ"), null);
  assert.equal(buildPreviewDataUri("dino", "iVBORw0KGgo="), null);
});
