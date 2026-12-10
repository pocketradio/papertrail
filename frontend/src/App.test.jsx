import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import App, { MAX_FILE_BYTES, validateFile } from "./App.jsx";
import * as api from "./api.js";

vi.mock("./api.js", () => ({
  askQuestion: vi.fn(),
  getPaperStatus: vi.fn(),
  listPapers: vi.fn().mockResolvedValue([]),
  uploadPaper: vi.fn(),
}));

describe("PaperTrail frontend", () => {
  beforeEach(() => vi.clearAllMocks());

  it("validates PDF type and size before upload", () => {
    expect(validateFile(new File(["text"], "notes.txt"))).toBe("Only PDF files are supported.");
    expect(validateFile(new File([new Uint8Array(MAX_FILE_BYTES + 1)], "large.pdf"))).toBe(
      "PDF files must be 25 MB or smaller.",
    );
  });

  it("renders the minimal upload and query controls", async () => {
    render(<App />);
    expect(screen.getByRole("heading", { name: "PaperTrail" })).toBeInTheDocument();
    expect(screen.getByLabelText("Choose PDF")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Ask" })).toBeInTheDocument();
    await waitFor(() => expect(screen.getByText("No indexed papers")).toBeInTheDocument());
  });

  it("shows the upload validation error", async () => {
    render(<App />);
    const input = screen.getByLabelText("Choose PDF");
    fireEvent.change(input, { target: { files: [new File(["text"], "notes.txt")] } });
    expect(await screen.findByRole("alert")).toHaveTextContent("Only PDF files are supported.");
  });

  it("renders an answer with page and section citations", async () => {
    api.listPapers.mockResolvedValue([
      { paper_id: "paper-1", paper_title: "A paper", chunk_count: 3 },
    ]);
    api.askQuestion.mockResolvedValue({
      answer: "The paper describes a useful method.",
      citations: [{ chunk_id: "chunk-1", page_start: 4, section: "Method" }],
      chunks: [{ chunk_id: "chunk-1", page_start: 4, section: "Method" }],
      timings_ms: { total: 81, generation: 22 },
    });

    render(<App />);
    await waitFor(() => expect(screen.getByRole("option", { name: /A paper/ })).toBeInTheDocument());
    fireEvent.change(screen.getByLabelText("Question"), { target: { value: "What method is used?" } });
    fireEvent.click(screen.getByRole("button", { name: "Ask" }));

    expect(await screen.findByText("The paper describes a useful method.")).toBeInTheDocument();
    expect(screen.getAllByText("page 4")).toHaveLength(2);
    expect(screen.getAllByText("Method")).toHaveLength(2);
  });
});
