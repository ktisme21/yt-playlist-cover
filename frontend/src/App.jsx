import { useState } from "react";
import "./App.css";

export default function App() {
  const [text, setText] = useState("");          // the tracklist textarea
  const [job, setJob] = useState(null);          // the latest answer from the API
  const [feedback, setFeedback] = useState("");  // the "what should change?" box
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [url, setUrl] = useState("");

  // one helper for every POST request
  async function post(url, body) {
    setLoading(true);
    setError("");
    try {
      const res = await fetch(url, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Request failed");
      setJob(data);
      setFeedback("");
    } catch (e) {
      setError(e.message);
    } finally {
      setLoading(false);
    }
  }

  const start = () => post("/api/covers", { playlist_url: url, tracklist_text: text });
  const review = (approved) =>
    post(`/api/covers/${job.job_id}/review`, { approved, feedback });

  return (
    <main className="app">
      <h1>🎵 Playlist Cover Agent</h1>

      <input
        type="url"
        placeholder="YouTube playlist URL"
        value={url}
        onChange={(e) => setUrl(e.target.value)}
      />
      <textarea
        rows={8}
        placeholder="Paste a tracklist, one 'Artist - Song' per line"
        value={text}
        onChange={(e) => setText(e.target.value)}
      />
      <button onClick={start} disabled={loading || (!text.trim() && !url.trim())}>
        Generate cover
      </button>

      {loading && <p>Working on your cover… (this can take a little while)</p>}
      {error && <p className="error">{error}</p>}

      {job?.stage === "review" && (
        <section>
          <h2>
            Attempt {job.attempt} of {job.max_attempts}: {job.vibe.title}
          </h2>
          <img src={job.cover_url} alt="cover attempt" />
          <p className="caption">
            {job.vibe.genre} · {job.vibe.mood.join(", ")} · {job.vibe.subject}
          </p>
          <button onClick={() => review(true)} disabled={loading}>👍 Approve</button>
          <input
            placeholder="What should change? e.g. warmer colours"
            value={feedback}
            onChange={(e) => setFeedback(e.target.value)}
          />
          <button onClick={() => review(false)} disabled={loading}>👎 Try again</button>
        </section>
      )}

      {job?.stage === "approved" && (
        <section>
          <h2>Cover approved!</h2>
          <img src={job.final_url} alt="final cover" />
          <a href={job.final_url} download="cover.jpg">⬇️ Download cover</a>
        </section>
      )}

      {job?.stage === "gave_up" && (
        <p className="error">No cover approved after {job.max_attempts} attempts.</p>
      )}
      {job?.stage === "empty" && <p className="error">No tracks found.</p>}

      {job?.feedback_history?.length > 0 && (
        <details>
          <summary>Feedback the agent used</summary>
          <ul>{job.feedback_history.map((f, i) => <li key={i}>{f}</li>)}</ul>
        </details>
      )}
    </main>
  );
}