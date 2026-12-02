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
globalThis.window = { CARE_API_URL: "https://care.example" };
globalThis.localStorage = { getItem: () => "synthetic-care-access-token" };
const api = await import(
    `data:text/javascript;base64,${Buffer.from(bundled.outputFiles[0].text).toString("base64")}`
);
window.__CARE_PLUGIN_RUNTIME__ = {
    meta: {
        care_filly_fe: {
            config: { MEDISPEAK_API_URL: "https://scribe.example/api/v1/" },
        },
    },
};

const json = (value, status = 200) =>
    new Response(JSON.stringify(value), { status });

test("availability check calls Scribe health and fails closed", async () => {
    globalThis.fetch = async (url) => {
        assert.equal(url, "https://scribe.example/api/v1/healthz");
        return json({ ok: true });
    };
    assert.deepEqual(await api.ensureFillyBackendAvailable(), { ok: true });
    for (const failure of [
        async () => json({ ok: false }),
        async () => json({}, 503),
        async () => {
            throw new TypeError("Failed to fetch");
        },
    ]) {
        globalThis.fetch = failure;
        await assert.rejects(api.ensureFillyBackendAvailable(), {
            name: "Error",
            code: "backend_unavailable",
        });
    }
});

test("runtime Scribe configuration routes creation with CARE credentials", async () => {
    globalThis.fetch = async (url, init) => {
        assert.equal(url, "https://scribe.example/api/v1/scribe/sessions");
        assert.equal(
            new Headers(init.headers).get("Authorization"),
            "Bearer synthetic-care-access-token",
        );
        assert.deepEqual(JSON.parse(init.body), {
            facility_id: "facility",
            fields: [{ key: "symptom", type: "string" }],
            language: ["en"],
        });
        return json(
            {
                session_id: "binding",
                medispeak_session_id: "42",
                token: "mss_scoped",
            },
            201,
        );
    };
    assert.deepEqual(
        await api.createMedispeakSession({
            facilityId: "facility",
            fields: [{ key: "symptom", type: "string" }],
            language: ["en"],
        }),
        {
            sessionId: "binding",
            medispeakSessionId: "42",
            token: "mss_scoped",
        },
    );
});

test("segment upload refreshes expired scoped tokens through Scribe", async () => {
    const handle = {
        sessionId: "binding",
        medispeakSessionId: "42",
        token: "mss_old",
    };
    let requests = 0;
    globalThis.fetch = async (url, init) => {
        requests += 1;
        if (requests === 2) {
            assert.equal(
                url,
                "https://scribe.example/api/v1/scribe/sessions/binding/token",
            );
            assert.equal(
                new Headers(init.headers).get("Authorization"),
                "Bearer synthetic-care-access-token",
            );
            return json({ token: "mss_new" });
        }
        assert.equal(
            url,
            "https://scribe.example/api/v1/scribe_sessions/42/audio/segments",
        );
        assert.equal(
            new Headers(init.headers).get("Authorization"),
            requests === 1 ? "Bearer mss_old" : "Bearer mss_new",
        );
        assert.equal(init.body.get("seq"), "0");
        assert.equal(await init.body.get("segment").text(), "synthetic audio");
        return requests === 1
            ? new Response(null, { status: 401 })
            : json({ received: 0 });
    };
    await api.uploadMedispeakSegment(
        handle,
        0,
        new Blob(["synthetic audio"], { type: "audio/wav" }),
    );
    assert.equal(requests, 3);
    assert.equal(handle.token, "mss_new");
});

test("edited transcript extraction uses the existing retry and polling contract", async () => {
    const handle = {
        sessionId: "binding",
        medispeakSessionId: "42",
        token: "mss_scoped",
    };
    const transcript = "Corrected synthetic symptom";
    globalThis.fetch = async (url, init) => {
        assert.equal(
            new Headers(init.headers).get("Authorization"),
            "Bearer mss_scoped",
        );
        if (url.endsWith("/retry")) {
            assert.equal(
                url,
                "https://scribe.example/api/v1/scribe_sessions/42/retry",
            );
            assert.equal(init.method, "POST");
            assert.deepEqual(JSON.parse(init.body), {
                scope: "structuring",
                transcript,
            });
            return json(
                {
                    status: "processing",
                    transcript: { text: transcript, edited: true },
                },
                202,
            );
        }
        assert.equal(url, "https://scribe.example/api/v1/scribe_sessions/42");
        return json({
            status: "completed",
            transcript: { text: transcript, language: "en", edited: true },
            outputs: [
                { type: "form", result: { symptom: "corrected" }, errors: [] },
            ],
        });
    };
    await api.retryMedispeakSession(handle, {
        scope: "structuring",
        transcript,
    });
    const result = await api.pollMedispeakResult(handle, { maxAttempts: 1 });
    assert.equal(result.transcript, transcript);
    assert.deepEqual(result.structuredData, { symptom: "corrected" });
});

test("commit, full transcription retry, and result polling retain the client contract", async () => {
    const handle = {
        sessionId: "binding",
        medispeakSessionId: "42",
        token: "mss_scoped",
    };
    globalThis.fetch = async (url, init) => {
        assert.equal(
            new Headers(init.headers).get("Authorization"),
            "Bearer mss_scoped",
        );
        if (url.endsWith("/commit")) return json({ status: "processing" }, 202);
        if (url.endsWith("/retry")) {
            assert.deepEqual(JSON.parse(init.body), { scope: "transcription" });
            return json({ status: "processing" }, 202);
        }
        assert.equal(url, "https://scribe.example/api/v1/scribe_sessions/42");
        return json(
            {
                status: "partial",
                transcript: { text: "Synthetic transcript" },
                outputs: [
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
    const result = await api.pollMedispeakResult(handle, { maxAttempts: 1 });
    assert.equal(result.transcript, "Synthetic transcript");
    assert.deepEqual(result.structuredData, { symptom: "cough" });
    assert.deepEqual(result.errors, ["Output processing failed"]);
});
