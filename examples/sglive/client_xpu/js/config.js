// What the gateway reports about its model servers, and the requests of gateway/xpu.py.

async function request(path, options) {
  const reply = await fetch(path, options);
  const body = await reply.json().catch(() => ({}));
  if (!reply.ok) throw new Error(body.detail || `HTTP ${reply.status}`);
  return body;
}

export const loadConfig = () => request("config");
export const selectVoice = (voice) => request(`voice?voice=${encodeURIComponent(voice)}`, { method: "POST" });
export const uploadRecording = (name, wav) => request(`recording?name=${encodeURIComponent(name)}`, { method: "POST", body: wav });
export const loadSample = async (voice) => {
  const reply = await fetch(`sample?voice=${encodeURIComponent(voice)}`);
  if (!reply.ok) throw new Error(`HTTP ${reply.status}`);
  return reply.blob();
};
export const clearSession = () => request("clear", { method: "POST" });
export const captionSpeech = (pcm) => request("caption", { method: "POST", body: pcm });

// The router's SGLang server is the only one that reports its device; nothing is guessed for the others.
export function describeBackend(backend) {
  if (!backend) return { text: "Backend: device not reported", state: "busy" };
  const cards = backend.cards === 1 ? "1 card" : `${backend.cards} cards`;
  const text = `Router on ${backend.device}, ${cards}, ${backend.attention} attention`;
  return { text, state: backend.device === "xpu" ? "good" : "bad" };
}

export function describeVoice(config) {
  if (!config.front) return "Spoken replies are off. Start the gateway with --front-ws.";
  if (!config.selectable) return "The gateway's default voice. To choose one here, start the gateway with --front-hooks gateway.front_voice:VoiceFront.";
  return `Speaking as: ${config.voice || "model default"}.`;
}
