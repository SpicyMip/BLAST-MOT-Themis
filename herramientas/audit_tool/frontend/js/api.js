const jsonHeaders = { "Content-Type": "application/json" };

async function request(url, options) {
  const response = await fetch(url, options);
  if (!response.ok) {
    const body = await response.text();
    throw new Error(`${response.status} ${response.statusText}: ${body.slice(0, 200)}`);
  }
  return response.json();
}

export const api = {
  listRuns: () => request("/api/runs"),
  listVideos: () => request("/api/resources/videos"),
  listSamples: (videoId) =>
    request(`/api/resources/videos/${encodeURIComponent(videoId)}/samples`),
  startEvaluation: (payload) =>
    request("/api/evaluations", {
      method: "POST",
      headers: jsonHeaders,
      body: JSON.stringify(payload),
    }),
  getEvaluation: (jobId) => request(`/api/evaluations/${encodeURIComponent(jobId)}`),
  getRun: (runId) => request(`/api/runs/${encodeURIComponent(runId)}`),
  getLabels: (runId) => request(`/api/runs/${encodeURIComponent(runId)}/labels`),
  getConfusion: (runId) => request(`/api/runs/${encodeURIComponent(runId)}/confusion`),

  putLabel: (runId, trackId, payload) =>
    request(`/api/runs/${encodeURIComponent(runId)}/labels/${trackId}`, {
      method: "PUT",
      headers: jsonHeaders,
      body: JSON.stringify(payload),
    }),

  videoUrl: (runId) => `/api/runs/${encodeURIComponent(runId)}/video`,
  exportUrl: (runId, format) =>
    `/api/runs/${encodeURIComponent(runId)}/export?format=${format}`,
};
