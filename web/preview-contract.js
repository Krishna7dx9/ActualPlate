const BASE64_PATTERN =
  /^(?:[A-Za-z0-9+/]{4})*(?:[A-Za-z0-9+/]{2}==|[A-Za-z0-9+/]{3}=)?$/;

const PREVIEW_MEDIA_TYPES = Object.freeze({
  dino: "image/jpeg",
  sam2: "image/jpeg",
  depth: "image/png",
});

export function buildPreviewDataUri(step, base64Payload) {
  const mediaType = PREVIEW_MEDIA_TYPES[step];

  if (
    !mediaType ||
    typeof base64Payload !== "string" ||
    base64Payload.length === 0 ||
    !BASE64_PATTERN.test(base64Payload) ||
    (step === "depth" && !base64Payload.startsWith("iVBORw0KGgo")) ||
    ((step === "dino" || step === "sam2") && !base64Payload.startsWith("/9j/"))
  ) {
    return null;
  }

  return "data:" + mediaType + ";base64," + base64Payload;
}
