async function readResponse(response) {
  const payload = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(payload.detail || "The request failed.");
  return payload;
}

export async function listPapers() {
  return readResponse(await fetch("/api/papers"));
}

export async function uploadPaper(file) {
  const body = new FormData();
  body.append("file", file);
  return readResponse(await fetch("/api/papers/upload", { method: "POST", body }));
}

export async function getPaperStatus(paperId) {
  return readResponse(await fetch(`/api/papers/${paperId}/status`));
}

export async function askQuestion(question, paperId) {
  return readResponse(
    await fetch("/api/query", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        question,
        mode: "hybrid-rerank",
        top_k: 5,
        paper_ids: [paperId],
        generate: true,
      }),
    }),
  );
}
