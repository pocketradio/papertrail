import { useEffect, useMemo, useState } from "react";
import { askQuestion, getPaperStatus, listPapers, uploadPaper } from "./api.js";

const MAX_FILE_BYTES = 25 * 1024 * 1024;
const ACTIVE_STATUSES = ["queued", "downloading", "parsing", "chunking", "embedding", "indexing"];

function validateFile(file) {
  if (!file) return "Choose a PDF first.";
  if (!file.name.toLowerCase().endsWith(".pdf")) return "Only PDF files are supported.";
  if (file.size > MAX_FILE_BYTES) return "PDF files must be 25 MB or smaller.";
  return "";
}

function formatTiming(milliseconds) {
  if (typeof milliseconds !== "number") return "";
  return `${Math.round(milliseconds)} ms`;
}

export default function App() {
  const [papers, setPapers] = useState([]);
  const [selectedPaperId, setSelectedPaperId] = useState("");
  const [file, setFile] = useState(null);
  const [status, setStatus] = useState("");
  const [uploading, setUploading] = useState(false);
  const [question, setQuestion] = useState("");
  const [asking, setAsking] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");

  const selectedPaper = useMemo(
    () => papers.find((paper) => paper.paper_id === selectedPaperId),
    [papers, selectedPaperId],
  );

  useEffect(() => {
    listPapers()
      .then((loaded) => {
        setPapers(loaded);
        if (loaded.length > 0) setSelectedPaperId(loaded[0].paper_id);
      })
      .catch((requestError) => setError(requestError.message));
  }, []);

  useEffect(() => {
    if (!selectedPaperId || !ACTIVE_STATUSES.includes(status)) return undefined;
    const timer = window.setInterval(async () => {
      try {
        const nextStatus = await getPaperStatus(selectedPaperId);
        setStatus(nextStatus.status);
        if (nextStatus.status === "done") {
          const loaded = await listPapers();
          setPapers(loaded);
        }
        if (nextStatus.status === "failed") setError(nextStatus.error || "Ingestion failed.");
      } catch (requestError) {
        setError(requestError.message);
      }
    }, 1500);
    return () => window.clearInterval(timer);
  }, [selectedPaperId, status]);

  function handleFileChange(event) {
    const nextFile = event.target.files?.[0] || null;
    setError(validateFile(nextFile));
    setFile(nextFile);
    setResult(null);
  }

  async function handleUpload() {
    const validationError = validateFile(file);
    if (validationError) {
      setError(validationError);
      return;
    }
    setUploading(true);
    setError("");
    setResult(null);
    try {
      const uploaded = await uploadPaper(file);
      setSelectedPaperId(uploaded.paper_id);
      setStatus(uploaded.status);
      setPapers((current) => [
        ...current.filter((paper) => paper.paper_id !== uploaded.paper_id),
        { paper_id: uploaded.paper_id, paper_title: uploaded.title, chunk_count: 0 },
      ]);
    } catch (requestError) {
      setError(requestError.message);
    } finally {
      setUploading(false);
    }
  }

  async function handleAsk(event) {
    event.preventDefault();
    if (!selectedPaperId || !question.trim()) return;
    setAsking(true);
    setError("");
    try {
      setResult(await askQuestion(question.trim(), selectedPaperId));
    } catch (requestError) {
      setError(requestError.message);
    } finally {
      setAsking(false);
    }
  }

  return (
    <main className="shell">
      <header className="topbar">
        <div>
          <h1>PaperTrail</h1>
        </div>
      </header>

      <section className="panel upload-panel">
        <div>
          <p className="section-label">paper</p>
          <h2>Upload a PDF</h2>
          <p className="muted">One file at a time, up to 25 MB.</p>
        </div>
        <div className="upload-actions">
          <label className="button secondary">
            Choose PDF
            <input aria-label="Choose PDF" type="file" accept=".pdf,application/pdf" onChange={handleFileChange} />
          </label>
          <button className="button primary" onClick={handleUpload} disabled={!file || uploading}>
            {uploading ? "Uploading…" : "Upload"}
          </button>
        </div>
        {file && <p className="file-name">{file.name}</p>}
        {status && <p className="status-line">status: {status}</p>}
      </section>

      <section className="panel">
        <p className="section-label">paper</p>
        <h2>Choose an indexed paper</h2>
        <select
          aria-label="Choose an indexed paper"
          value={selectedPaperId}
          onChange={(event) => {
            setSelectedPaperId(event.target.value);
            setResult(null);
          }}
          disabled={papers.length === 0}
        >
          <option value="">No indexed papers</option>
          {papers.map((paper) => (
            <option key={paper.paper_id} value={paper.paper_id}>
              {paper.paper_title} · {paper.chunk_count} chunks
            </option>
          ))}
        </select>
        {selectedPaper && <p className="muted">{selectedPaper.paper_id}</p>}
      </section>

      <section className="panel">
        <p className="section-label">question</p>
        <h2>Ask about the paper</h2>
        <form onSubmit={handleAsk}>
          <textarea
            aria-label="Question"
            value={question}
            onChange={(event) => setQuestion(event.target.value)}
            placeholder="What does the paper explain?"
            rows="3"
          />
          <button className="button primary ask-button" type="submit" disabled={!selectedPaperId || !question.trim() || asking}>
            {asking ? "Thinking…" : "Ask"}
          </button>
        </form>
      </section>

      {error && <p className="error" role="alert">{error}</p>}

      {result && (
        <section className="panel result-panel">
          <p className="section-label">answer</p>
          {result.answer === "NOT_FOUND" ? (
            <p className="refusal">The indexed paper does not provide enough evidence for that question.</p>
          ) : (
            <p className="answer">{result.answer}</p>
          )}
          {result.citations?.length > 0 && (
            <div className="evidence">
              <p className="section-label">citations</p>
              <ul>
                {result.citations.map((citation) => (
                  <li key={citation.chunk_id}>
                    <span>page {citation.page_start}</span>
                    <span>{citation.section}</span>
                  </li>
                ))}
              </ul>
            </div>
          )}
          {result.chunks?.length > 0 && (
            <details className="evidence">
              <summary>Retrieved sections</summary>
              <ul>
                {result.chunks.map((chunk) => (
                  <li key={chunk.chunk_id}>
                    <span>{chunk.section}</span>
                    <span>page {chunk.page_start}</span>
                  </li>
                ))}
              </ul>
            </details>
          )}
          {result.timings_ms && (
            <p className="timing">retrieval {formatTiming(result.timings_ms.total)} · generation {formatTiming(result.timings_ms.generation)}</p>
          )}
        </section>
      )}
    </main>
  );
}

export { MAX_FILE_BYTES, validateFile };
