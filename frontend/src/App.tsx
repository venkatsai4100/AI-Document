import { FormEvent, useMemo, useState } from "react";
import "./App.css";

type Prediction = {
  label: string;
  confidence: number;
  explanation_hint: string;
};

type ModelScore = {
  name: string;
  f1_micro: number;
  latency_ms: number;
  notes: string;
};

type ExplanationKeyword = {
  keyword: string;
  contribution: number;
};

const API_BASE = import.meta.env.VITE_API_BASE_URL ?? "http://localhost:8001";

async function parseResponse<T>(response: Response): Promise<T> {
  if (!response.ok) {
    const body = await response.text();
    throw new Error(body || `Request failed: ${response.status}`);
  }
  return (await response.json()) as T;
}

export default function App() {
  const [activeTab, setActiveTab] = useState<"classify" | "evaluate" | "explain">("classify");
  const [documentText, setDocumentText] = useState("");
  const [filename, setFilename] = useState("");
  const [predictions, setPredictions] = useState<Prediction[]>([]);
  const [crossVal, setCrossVal] = useState<{ mean_f1_micro: number; fold_scores: number[] } | null>(null);
  const [modelScores, setModelScores] = useState<ModelScore[]>([]);
  const [explainLabel, setExplainLabel] = useState("finance");
  const [keywords, setKeywords] = useState<ExplanationKeyword[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const confidenceAverage = useMemo(() => {
    if (!predictions.length) return 0;
    return predictions.reduce((total, item) => total + item.confidence, 0) / predictions.length;
  }, [predictions]);

  const uploadFile = async (file: File) => {
    setError("");
    const formData = new FormData();
    formData.append("file", file);
    setLoading(true);
    try {
      const data = await parseResponse<{ text: string; filename: string }>(
        await fetch(`${API_BASE}/documents/extract`, { method: "POST", body: formData }),
      );
      setDocumentText(data.text);
      setFilename(data.filename);
    } catch (uploadError) {
      setError((uploadError as Error).message);
    } finally {
      setLoading(false);
    }
  };

  const classifyDocument = async (event: FormEvent) => {
    event.preventDefault();
    setError("");
    setLoading(true);
    try {
      const data = await parseResponse<{ predictions: Prediction[] }>(
        await fetch(`${API_BASE}/documents/classify`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ text: documentText, filename }),
        }),
      );
      setPredictions(data.predictions);
      setActiveTab("classify");
    } catch (classificationError) {
      setError((classificationError as Error).message);
    } finally {
      setLoading(false);
    }
  };

  const runEvaluation = async () => {
    setError("");
    setLoading(true);
    try {
      const [cvData, comparisonData] = await Promise.all([
        parseResponse<{ mean_f1_micro: number; fold_scores: number[] }>(
          await fetch(`${API_BASE}/evaluation/cross-validate`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ k_folds: 5 }),
          }),
        ),
        parseResponse<{ models: ModelScore[] }>(
          await fetch(`${API_BASE}/models/compare`, {
            method: "POST",
          }),
        ),
      ]);

      setCrossVal(cvData);
      setModelScores(comparisonData.models);
      setActiveTab("evaluate");
    } catch (evaluationError) {
      setError((evaluationError as Error).message);
    } finally {
      setLoading(false);
    }
  };

  const explainPrediction = async () => {
    setError("");
    setLoading(true);
    try {
      const data = await parseResponse<{ top_keywords: ExplanationKeyword[] }>(
        await fetch(`${API_BASE}/explanations/keywords`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ text: documentText, label: explainLabel }),
        }),
      );
      setKeywords(data.top_keywords);
      setActiveTab("explain");
    } catch (explainError) {
      setError((explainError as Error).message);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="layout">
      <header className="hero">
        <div>
          <p className="eyebrow">Flagship AI/ML Project</p>
          <h1>AI Document Intelligence System</h1>
          <p>
            Classify multi-label documents, compare model quality, and inspect explainability signals in a single
            product-style dashboard.
          </p>
        </div>
        <div className="hero-stats">
          <div>
            <span>Predictions</span>
            <strong>{predictions.length || "-"}</strong>
          </div>
          <div>
            <span>Avg confidence</span>
            <strong>{(confidenceAverage * 100).toFixed(1)}%</strong>
          </div>
          <div>
            <span>Cross-val F1</span>
            <strong>{crossVal ? (crossVal.mean_f1_micro * 100).toFixed(1) : "--"}%</strong>
          </div>
        </div>
      </header>

      <main className="content-grid">
        <section className="card">
          <h2>1) Upload + Classify</h2>
          <form onSubmit={classifyDocument} className="stack">
            <label className="file-input">
              Upload PDF/TXT
              <input
                type="file"
                accept=".pdf,.txt"
                onChange={(event) => {
                  const nextFile = event.target.files?.[0];
                  if (nextFile) {
                    void uploadFile(nextFile);
                  }
                }}
              />
            </label>

            <label>
              File name
              <input value={filename} onChange={(event) => setFilename(event.target.value)} placeholder="document.pdf" />
            </label>

            <label>
              Document text
              <textarea
                value={documentText}
                onChange={(event) => setDocumentText(event.target.value)}
                rows={8}
                placeholder="Paste document text or upload file..."
              />
            </label>

            <div className="row">
              <button type="submit" disabled={loading || documentText.length < 20}>
                {loading ? "Running..." : "Classify document"}
              </button>
              <button type="button" className="secondary" onClick={runEvaluation} disabled={loading}>
                Run model evaluation
              </button>
              <button type="button" className="secondary" onClick={explainPrediction} disabled={loading || !documentText}>
                Explain prediction
              </button>
            </div>
          </form>
          {error && <p className="error">{error}</p>}
        </section>

        <section className="card">
          <div className="tabs">
            <button className={activeTab === "classify" ? "active" : ""} onClick={() => setActiveTab("classify")}>
              Classification
            </button>
            <button className={activeTab === "evaluate" ? "active" : ""} onClick={() => setActiveTab("evaluate")}>
              Evaluation
            </button>
            <button className={activeTab === "explain" ? "active" : ""} onClick={() => setActiveTab("explain")}>
              Explainability
            </button>
          </div>

          {activeTab === "classify" && (
            <div className="stack">
              <h3>Predicted labels</h3>
              {!predictions.length && <p className="muted">No predictions yet. Run classification first.</p>}
              {predictions.map((prediction) => (
                <article key={prediction.label} className="result-chip">
                  <div>
                    <strong>{prediction.label}</strong>
                    <p>{prediction.explanation_hint}</p>
                  </div>
                  <span>{(prediction.confidence * 100).toFixed(1)}%</span>
                </article>
              ))}
            </div>
          )}

          {activeTab === "evaluate" && (
            <div className="stack">
              <h3>Model benchmark</h3>
              {crossVal ? (
                <p>
                  5-fold F1 micro: <strong>{(crossVal.mean_f1_micro * 100).toFixed(2)}%</strong> (
                  {crossVal.fold_scores.join(", ")})
                </p>
              ) : (
                <p className="muted">Run model evaluation to populate scores.</p>
              )}
              {modelScores.map((model) => (
                <article key={model.name} className="model-row">
                  <div>
                    <strong>{model.name}</strong>
                    <p>{model.notes}</p>
                  </div>
                  <div className="metric-block">
                    <span>{(model.f1_micro * 100).toFixed(1)}% F1</span>
                    <span>{model.latency_ms} ms</span>
                  </div>
                </article>
              ))}
            </div>
          )}

          {activeTab === "explain" && (
            <div className="stack">
              <h3>Keyword attribution</h3>
              <label>
                Label
                <input value={explainLabel} onChange={(event) => setExplainLabel(event.target.value)} />
              </label>
              {!keywords.length && <p className="muted">Run explainability for extracted keywords.</p>}
              <div className="keyword-grid">
              <div className="keyword-grid">
  {[...keywords]
    .sort((a, b) => Math.abs(b.contribution) - Math.abs(a.contribution))
    .slice(0, 6)
    .map((keyword) => (
      <div key={keyword.keyword} className="keyword-row">
        <span className="word">{keyword.keyword}</span>

        <div className="bar-container">
          <div
            className="bar"
            style={{ width: `${Math.min(Math.abs(keyword.contribution) * 300, 100)}%` }}
          />
        </div>

        <span className="value">
        +{(keyword.contribution * 10).toFixed(2)}
        </span>
      </div>
    ))}
</div>
              </div>
            </div>
          )}
        </section>
      </main>
    </div>
  );
}
