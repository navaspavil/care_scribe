// Contract test for the care_filly_fe Scribe client (src/lib/medispeak-api.ts).
// Bundles the sibling frontend's client and checks the calls it makes to
// /api/scribe/ against mocked responses. Run: node --test scripts/test-care-client.mjs
import assert from "node:assert/strict";
import { createRequire } from "node:module";
import { resolve } from "node:path";
import { fileURLToPath } from "node:url";
import test from "node:test";

const frontend = resolve(
    fileURLToPath(new URL("../../..", import.meta.url)),
    "care_filly_fe",
);
const require = createRequire(resolve(frontend, "package.json"));
const { build } = require("esbuild");
const bundled = await build({
    absWorkingDir: frontend,
    entryPoints: ["src/lib/medispeak-api.ts"],
    bundle: true,
    write: false,
    platform: "node",
    format: "esm",
    define: { "import.meta.env": "{}" },
    alias: { "@": resolve(frontend, "src") },
});

// care_fe keeps the access token in localStorage and refreshes it in the
// background; the client reads it afresh on every call.
let accessToken = "synthetic-token-1";
globalThis.window = { CARE_API_URL: "https://care.example/" };
globalThis.localStorage = { getItem: () => accessToken };
const api = await import(
    `data:text/javascript;base64,${Buffer.from(bundled.outputFiles[0].text).toString("base64")}`
);

const BASE = "https://care.example/api/scribe";
const handle = { sessionId: "6f1c2a4e-0000-4000-8000-000000000001" };
const json = (value, status = 200) =>
    new Response(JSON.stringify(value), { status });
const bearer = (init) => new Headers(init.headers).get("Authorization");

test.beforeEach(() => {
    accessToken = "synthetic-token-1";
});

test("availability check reads config/ and fails closed", async () => {
    globalThis.fetch = async (url, init) => {
        assert.equal(url, `${BASE}/config/`);
        assert.equal(bearer(init), "Bearer synthetic-token-1");
        return json({ enabled: true });
    };
    assert.deepEqual(await api.ensureFillyBackendAvailable(), { ok: true });
    for (const failure of [
        async () => json({ enabled: false }),
        async () => json({ detail: "Not found." }, 404),
        async () => json({}, 500),
        async () => {
            throw new TypeError("Failed to fetch");
        },
    ]) {
        globalThis.fetch = failure;
        await assert.rejects(api.ensureFillyBackendAvailable(), {
            code: "backend_unavailable",
        });
    }
});

test("create posts to sessions/ with the CARE token and returns the session id", async () => {
    globalThis.fetch = async (url, init) => {
        assert.equal(url, `${BASE}/sessions/`);
        assert.equal(init.method, "POST");
        assert.equal(bearer(init), "Bearer synthetic-token-1");
        assert.equal(new Headers(init.headers).get("Content-Type"), "application/json");
        assert.deepEqual(JSON.parse(init.body), {
            facility_id: "facility",
            fields: [{ key: "symptom", type: "string" }],
            language: ["ml"],
        });
        return json({ id: handle.sessionId, status: "created" }, 201);
    };
    assert.deepEqual(
        await api.createMedispeakSession({
            facilityId: "facility",
            fields: [{ key: "symptom", type: "string" }],
            language: ["ml"],
        }),
        handle,
    );
});

test("segment upload is multipart and retries once on an expired token", async () => {
    let requests = 0;
    globalThis.fetch = async (url, init) => {
        requests += 1;
        assert.equal(url, `${BASE}/sessions/${handle.sessionId}/audio/segments/`);
        assert.equal(init.method, "POST");
        // The browser sets the multipart boundary itself.
        assert.equal(new Headers(init.headers).get("Content-Type"), null);
        assert.equal(init.body.get("seq"), "0");
        assert.equal(await init.body.get("segment").text(), "synthetic audio");
        if (requests === 1) {
            assert.equal(bearer(init), "Bearer synthetic-token-1");
            accessToken = "synthetic-token-2"; // care_fe refreshed it meanwhile
            return json(
                { detail: "Given token not valid for any token type", code: "token_not_valid" },
                403,
            );
        }
        assert.equal(bearer(init), "Bearer synthetic-token-2");
        return json({ received: 0 }, 201);
    };
    await api.uploadMedispeakSegment(
        handle,
        0,
        new Blob(["synthetic audio"], { type: "audio/wav" }),
    );
    assert.equal(requests, 2);
});

test("a 401 is retried once; a permission 403 is not", async () => {
    let requests = 0;
    globalThis.fetch = async () => {
        requests += 1;
        return requests === 1
            ? new Response(null, { status: 401 })
            : json({ status: "processing" }, 202);
    };
    await api.commitMedispeakSession(handle);
    assert.equal(requests, 2);

    requests = 0;
    globalThis.fetch = async () => {
        requests += 1;
        return json(
            { detail: "You do not have permission to perform this action." },
            403,
        );
    };
    await assert.rejects(api.commitMedispeakSession(handle), {
        message: "You do not have permission to perform this action.",
    });
    assert.equal(requests, 1);
});

test("errors carry the backend's detail and code", async () => {
    globalThis.fetch = async () =>
        json({ detail: "No audio uploaded for this session", code: "audio_upload_failed" }, 400);
    await assert.rejects(api.commitMedispeakSession(handle), {
        message: "No audio uploaded for this session",
        code: "audio_upload_failed",
    });
    globalThis.fetch = async () =>
        json({ facility_id: ["This field is required."] }, 400);
    await assert.rejects(api.createMedispeakSession({}), {
        message: "This field is required.",
        code: undefined,
    });
});

test("edited transcript retry and polling keep the result contract", async () => {
    const transcript = "Corrected synthetic symptom";
    globalThis.fetch = async (url, init) => {
        assert.equal(bearer(init), "Bearer synthetic-token-1");
        if (url.endsWith("/retry/")) {
            assert.equal(url, `${BASE}/sessions/${handle.sessionId}/retry/`);
            assert.equal(init.method, "POST");
            assert.deepEqual(JSON.parse(init.body), { scope: "structuring", transcript });
            return json({ status: "processing" }, 202);
        }
        assert.equal(url, `${BASE}/sessions/${handle.sessionId}/`);
        return json({
            status: "completed",
            transcript: { text: transcript, language: "en", edited: true },
            outputs: [{ type: "form", result: { symptom: "corrected" }, errors: [] }],
        });
    };
    await api.retryMedispeakSession(handle, { scope: "structuring", transcript });
    const result = await api.pollMedispeakResult(handle, { maxAttempts: 1 });
    assert.equal(result.transcript, transcript);
    assert.deepEqual(result.structuredData, { symptom: "corrected" });
});

test("commit, transcription retry and a partial result", async () => {
    globalThis.fetch = async (url, init) => {
        if (url.endsWith("/commit/")) {
            assert.equal(url, `${BASE}/sessions/${handle.sessionId}/commit/`);
            return json({ status: "processing" }, 202);
        }
        if (url.endsWith("/retry/")) {
            assert.deepEqual(JSON.parse(init.body), { scope: "transcription" });
            return json({ status: "processing" }, 202);
        }
        return json(
            {
                status: "partial",
                transcript: { text: "Synthetic transcript", language: "en" },
                outputs: [
                    { type: "transcript", result: { text: "Synthetic transcript" }, errors: [] },
                    {
                        type: "form",
                        result: { symptom: "cough" },
                        errors: ["Output processing failed"],
                    },
                ],
            },
            206,
        );
    };
    await api.commitMedispeakSession(handle);
    await api.retryMedispeakSession(handle, { scope: "transcription" });
    const seen = [];
    const result = await api.pollMedispeakResult(handle, {
        maxAttempts: 1,
        onTranscript: (text) => seen.push(text),
    });
    assert.deepEqual(seen, ["Synthetic transcript"]);
    assert.equal(result.status, "partial");
    assert.equal(result.transcript, "Synthetic transcript");
    assert.deepEqual(result.structuredData, { symptom: "cough" });
    assert.deepEqual(result.errors, ["Output processing failed"]);
});
