// Play a recording into Filly as if it were the microphone, for testing in a
// browser with no microphone (such as the desktop app's browser pane).
//
// 1. Serve the WAV with CORS for the care_fe origin, e.g. on 127.0.0.1:8765.
// 2. Open the questionnaire in care_fe and paste this into the console.
// 3. Click Filly to start recording, then run: await __fakeMic.play()
// 4. When __fakeMic.ended is true, click "Stop & Process".
//
// Filly's other microphone calls (device list, level meter) get silence.
(() => {
  const AUDIO_URL = "http://127.0.0.1:8765/consultation.wav";
  const ctx = new AudioContext();
  const state = (window.__fakeMic = { calls: [], started: false, ended: false });
  const loaded = fetch(AUDIO_URL)
    .then((r) => r.arrayBuffer())
    .then((b) => ctx.decodeAudioData(b));
  loaded.then((b) => (state.seconds = b.duration)).catch((e) => (state.loadError = String(e)));

  const silent = () => {
    const dest = ctx.createMediaStreamDestination();
    const zero = ctx.createConstantSource();
    zero.offset.value = 0;
    zero.connect(dest);
    zero.start();
    return dest.stream;
  };

  let recorderDest = null;
  navigator.mediaDevices.getUserMedia = async (constraints) => {
    try {
      await ctx.resume();
    } catch {}
    const audio = constraints && constraints.audio;
    // Filly's recorder asks for echo cancellation; its other calls do not.
    const recorder = !!audio && typeof audio === "object" && "echoCancellation" in audio;
    state.calls.push({ recorder, at: new Date().toISOString(), ctx: ctx.state });
    if (!recorder) return silent();
    recorderDest = ctx.createMediaStreamDestination();
    return recorderDest.stream;
  };
  navigator.mediaDevices.enumerateDevices = async () => [
    {
      deviceId: "consultation",
      groupId: "test",
      kind: "audioinput",
      label: "Consultation recording",
      toJSON() {
        return this;
      },
    },
  ];

  state.play = async () => {
    if (!recorderDest) return "recorder has not opened the microphone yet";
    await ctx.resume();
    const src = ctx.createBufferSource();
    src.buffer = await loaded;
    src.connect(recorderDest);
    src.onended = () => {
      state.ended = true;
      state.endedAt = new Date().toISOString();
    };
    src.start();
    state.started = true;
    state.startedAt = new Date().toISOString();
    return `playing ${src.buffer.duration.toFixed(0)} s, context ${ctx.state}`;
  };
  state.ctx = ctx;
})();
