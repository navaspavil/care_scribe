// Contract test for the care_filly_fe client (src/lib/medispeak-api.ts) with
// FILLY_BACKEND=scribe. Bundles the sibling frontend's client and checks the
// calls it makes to /api/scribe/ against mocked responses, and that without
// the setting Filly keeps using care_filly and Medispeak.
// Run: node --test scripts/test-care-client.mjs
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
// The plugin config care_fe publishes; FILLY_BACKEND is read on every call.
const runtime = (config) => ({ meta: { care_filly_fe: { config } } });
globalThis.window = { CARE_API_URL: "https://care.example/" };
globalThis.localStorage = { getItem: () => accessToken };
const api = await import(
    `data:text/javascript;base64,${Buffer.from(bundled.outputFiles[0].text).toString("base64")}`
);

const BASE = "https://care.example/api/scribe";
const handle = { backend: "scribe", sessionId: "6f1c2a4e-0000-4000-8000-000000000001" };
const json = (value, status = 200) =>
    new Response(JSON.stringify(value), { status });
const bearer = (init) => new Headers(init.headers).get("Authorization");

test.beforeEach(() => {
    accessToken = "synthetic-token-1";
    globalThis.window.__CARE_PLUGIN_RUNTIME__ = runtime({ FILLY_BACKEND: "scribe" });
});

test("availability check reads healthz/ and fails closed", async () => {
    globalThis.fetch = async (url, init) => {
        assert.equal(url, `${BASE}/healthz/`);
        assert.equal(bearer(init), "Bearer synthetic-token-1");
        return json({ ok: true });
    };
    assert.deepEqual(await api.ensureFillyBackendAvailable(), { ok: true });
    for (const failure of [
        async () => json({ ok: false }),
        async () => json({ error: { code: "not_found", message: "Not found." } }, 404),
        async () => json({}, 500),
    ]) {
        globalThis.fetch = failure;
        await assert.rejects(api.ensureFillyBackendAvailable(), {
            message: /Verify that the Scribe plugin is installed/,
        });
    }
    globalThis.fetch = async () => {
        throw new TypeError("Failed to fetch");
    };
    await assert.rejects(api.ensureFillyBackendAvailable(), TypeError);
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

test("segment upload is multipart and reads the CARE token on every call", async () => {
    const seen = [];
    globalThis.fetch = async (url, init) => {
        assert.equal(url, `${BASE}/sessions/${handle.sessionId}/audio/segments/`);
        assert.equal(init.method, "POST");
        // The browser sets the multipart boundary itself.
        assert.equal(new Headers(init.headers).get("Content-Type"), null);
        assert.equal(await init.body.get("segment").text(), "synthetic audio");
        seen.push([init.body.get("seq"), bearer(init)]);
        return json({ received: Number(init.body.get("seq")) });
    };
    const audio = new Blob(["synthetic audio"], { type: "audio/wav" });
    await api.uploadMedispeakSegment(handle, 0, audio);
    accessToken = "synthetic-token-2"; // care_fe refreshed it meanwhile
    await api.uploadMedispeakSegment(handle, 1, audio);
    assert.deepEqual(seen, [
        ["0", "Bearer synthetic-token-1"],
        ["1", "Bearer synthetic-token-2"],
    ]);
});

test("errors carry the envelope's message and code, without retrying", async () => {
    let requests = 0;
    globalThis.fetch = async () => {
        requests += 1;
        return json(
            {
                error: {
                    code: "token_not_valid",
                    message: "Given token not valid for any token type",
                },
            },
            403,
        );
    };
    await assert.rejects(api.commitMedispeakSession(handle), {
        message: "Given token not valid for any token type",
        code: "token_not_valid",
    });
    assert.equal(requests, 1);

    globalThis.fetch = async () =>
        json(
            {
                error: {
                    code: "audio_upload_failed",
                    message: "No audio uploaded for this session",
                },
            },
            400,
        );
    await assert.rejects(api.commitMedispeakSession(handle), {
        message: "No audio uploaded for this session",
        code: "audio_upload_failed",
    });

    const noFields = "Open a form with questions Filly can fill before recording.";
    globalThis.fetch = async () =>
        json(
            {
                error: {
                    code: "validation_error",
                    message: noFields,
                    details: { fields: [noFields] },
                },
            },
            400,
        );
    await assert.rejects(api.createMedispeakSession({ facilityId: "facility" }), {
        message: noFields,
        code: "validation_error",
    });

    globalThis.fetch = async () => new Response("<h1>Bad gateway</h1>", { status: 502 });
    await assert.rejects(api.pollMedispeakResult(handle, { maxAttempts: 1 }), {
        message: "Request failed with status 502",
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

test("without FILLY_BACKEND, Filly keeps using care_filly and Medispeak", async () => {
    const MEDISPEAK = "https://medispeak.example/api/v2";
    const CARE_FILLY = "https://care.example/api/care_filly/v1";
    globalThis.window.__CARE_PLUGIN_RUNTIME__ = runtime({ MEDISPEAK_API_URL: MEDISPEAK });
    const calls = [];
    let scopedToken = "scoped-token-1";
    globalThis.fetch = async (url, init = {}) => {
        calls.push([url, bearer(init)]);
        if (url === `${CARE_FILLY}/../healthz`) return json({ ok: true });
        if (url === `${CARE_FILLY}/medispeak/sessions`) {
            return json(
                { session_id: "row-1", medispeak_session_id: "ms-1", token: scopedToken },
                201,
            );
        }
        if (url === `${CARE_FILLY}/medispeak/sessions/row-1/token`) {
            scopedToken = "scoped-token-2";
            return json({ token: scopedToken });
        }
        // Medispeak answers 401 to an expired scoped token.
        if (bearer(init) !== `Bearer ${scopedToken}`) return new Response(null, { status: 401 });
        if (url === `${MEDISPEAK}/scribe_sessions/ms-1/audio/segments`) {
            return json({ received: 0 });
        }
        assert.equal(url, `${MEDISPEAK}/scribe_sessions/ms-1`);
        return json({ status: "completed", transcript: "Synthetic", outputs: [] });
    };
    assert.deepEqual(await api.ensureFillyBackendAvailable(), { ok: true });
    const created = await api.createMedispeakSession({ facilityId: "facility" });
    assert.deepEqual(created, {
        backend: "care_filly",
        sessionId: "row-1",
        medispeakSessionId: "ms-1",
        token: "scoped-token-1",
    });
    scopedToken = "scoped-token-expired";
    await api.uploadMedispeakSegment(created, 0, new Blob(["synthetic audio"]));
    const result = await api.pollMedispeakResult(created, { maxAttempts: 1 });
    assert.equal(result.transcript, "Synthetic");
    assert.deepEqual(calls, [
        [`${CARE_FILLY}/../healthz`, null],
        [`${CARE_FILLY}/medispeak/sessions`, "Bearer synthetic-token-1"],
        [`${MEDISPEAK}/scribe_sessions/ms-1/audio/segments`, "Bearer scoped-token-1"],
        [`${CARE_FILLY}/medispeak/sessions/row-1/token`, "Bearer synthetic-token-1"],
        [`${MEDISPEAK}/scribe_sessions/ms-1/audio/segments`, "Bearer scoped-token-2"],
        [`${MEDISPEAK}/scribe_sessions/ms-1`, "Bearer scoped-token-2"],
    ]);

    globalThis.fetch = async () => json({}, 404);
    await assert.rejects(api.ensureFillyBackendAvailable(), {
        message: /Verify that the care_filly BE plugin is enabled/,
    });
});
