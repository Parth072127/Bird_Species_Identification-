
import { useEffect, useRef, useState } from "react";
import "./App.css";

const speciesNames = {
  thrnig1: "Thrush Nightingale",
  barswa: "Barn Swallow",
  eaywag1: "Western Yellow Wagtail",
  comsan: "Common Sandpiper",
  wlwwar: "Willow Warbler",
  woosan: "Wood Sandpiper",
  combuz1: "Common Buzzard",
  eubeat1: "European Bee-eater",
  hoopoe: "Eurasian Hoopoe",
  cohmar1: "Common House-Martin",
  litegr: "Little Egret",
  combul2: "Common Bulbul",
  rbsrob1: "Red-backed Scrub-Robin",
  blakit1: "Black Kite",
  greegr: "Great Egret",
  gnbcam2: "Gray-backed Camaroptera",
  rerswa1: "Red-rumped Swallow",
  somgre1: "Sombre Greenbul",
  colsun2: "Collared Sunbird",
  ratcis1: "Rattling Cisticola"
};

const API_URL = "http://127.0.0.1:8000";


function GradCamHeatmap({ heatmap }) {
  const canvasRef = useRef(null);

  useEffect(() => {
    if (!heatmap || !canvasRef.current) return;

    const size = 448;
    const rows = heatmap.length;
    const cols = heatmap[0].length;

    const smallCanvas = document.createElement("canvas");
    smallCanvas.width = cols;
    smallCanvas.height = rows;

    const smallCtx = smallCanvas.getContext("2d");
    const imageData = smallCtx.createImageData(cols, rows);

    function clamp(value) {
      return Math.max(0, Math.min(1, value));
    }

    // Jet-style color mapping: blue to cyan, green,
    // yellow, orange and red.
    for (let y = 0; y < rows; y++) {
      for (let x = 0; x < cols; x++) {
        const value = clamp(heatmap[y][x]);
        const index = (y * cols + x) * 4;

        const red = clamp(1.5 - Math.abs(4 * value - 3));
        const green = clamp(1.5 - Math.abs(4 * value - 2));
        const blue = clamp(1.5 - Math.abs(4 * value - 1));

        imageData.data[index] = red * 255;
        imageData.data[index + 1] = green * 255;
        imageData.data[index + 2] = blue * 255;
        imageData.data[index + 3] = 255;
      }
    }

    smallCtx.putImageData(imageData, 0, 0);

    const canvas = canvasRef.current;
    canvas.width = size;
    canvas.height = size;

    const ctx = canvas.getContext("2d");
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = "high";

    ctx.drawImage(
      smallCanvas,
      0,
      0,
      size,
      size
    );

  }, [heatmap]);

  return (
    <canvas
      ref={canvasRef}
      className="gradcam-canvas"
      aria-label="Smooth Grad-CAM activation heatmap"
    />
  );
}


function App() {
  const [activePage, setActivePage] = useState("Dashboard");
  const [file, setFile] = useState(null);
  const [audioUrl, setAudioUrl] = useState("");
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const navigation = [
    { name: "Dashboard", icon: "⌂" },
    { name: "Identify Bird", icon: "♫" },
    { name: "Predictions", icon: "◷" },
    { name: "Grad-CAM", icon: "◉" },
    { name: "About Project", icon: "ⓘ" },
  ];

  useEffect(() => {
    return () => {
      if (audioUrl) URL.revokeObjectURL(audioUrl);
    };
  }, [audioUrl]);

  function handleFileChange(event) {
    const selectedFile = event.target.files?.[0];

    if (!selectedFile) return;

    const extension = selectedFile.name.split(".").pop().toLowerCase();

    if (!["wav", "mp3", "ogg"].includes(extension)) {
      setError("Please select a WAV, MP3, or OGG audio file.");
      setFile(null);
      setAudioUrl("");
      return;
    }

    setFile(selectedFile);
    setAudioUrl(URL.createObjectURL(selectedFile));
    setResult(null);
    setError("");
  }

  async function handlePrediction() {
    if (!file) {
      setError("Please select an audio file first.");
      return;
    }

    setLoading(true);
    setError("");
    setResult(null);

    const formData = new FormData();
    formData.append("file", file);

    try {
      const response = await fetch(`${API_URL}/predict`, {
        method: "POST",
        body: formData,
      });

      const data = await response.json();

      if (!response.ok) {
        throw new Error(data.detail || "Prediction failed.");
      }

      setResult(data);
    } catch (err) {
      setError(
        err.message || "Unable to connect to the prediction server."
      );
    } finally {
      setLoading(false);
    }
  }

  const confidence = result
    ? (result.confidence * 100).toFixed(2)
    : "0.00";

  const gradcam = result?.gradcam;

  return (
    <div className="app">
      <aside className="sidebar">
        <div className="brand">
          <span className="brand-icon">♧</span>
          <div>
            <h2>BirdScope</h2>
            <p>AI Bird Identification</p>
          </div>
        </div>

        <p className="nav-label">MAIN MENU</p>

        <nav>
          {navigation.map((item) => (
            <button
              key={item.name}
              className={
                activePage === item.name ? "nav-item active" : "nav-item"
              }
              onClick={() => setActivePage(item.name)}
            >
              <span>{item.icon}</span>
              {item.name}
            </button>
          ))}
        </nav>

      </aside>

      <main className="main">
        <header className="topbar">
          <div>
            <p className="breadcrumb">BirdScope / {activePage}</p>
            <h2>{activePage}</h2>
          </div>
          <div className="profile">
            <span>🌿</span>
            <span>Bird Research Dashboard</span>
          </div>
        </header>

        {activePage === "Dashboard" && (
          <>
            <section className="welcome">
              <div>
                <p className="eyebrow">
                  AI-POWERED BIOACOUSTIC ANALYSIS
                </p>
                <h1>
                  Discover the birds
                  <br />
                  around you.
                </h1>
                <p>
                  Identify bird species through audio using deep learning
                  and understand predictions with Grad-CAM.
                </p>
                <button
                  className="primary-btn"
                  onClick={() => setActivePage("Identify Bird")}
                >
                  Identify a Bird →
                </button>
              </div>
              <div className="welcome-art">🐦</div>
            </section>

            <section className="stats">
              <div className="stat-card">
                <span>Species Supported</span>
                <h2>20</h2>
                <p>Bird categories</p>
              </div>

              <div className="stat-card">
                <span>Model Architecture</span>
                <h2>MobileNetV2</h2>
                <p>CNN with transfer learning</p>
              </div>

              <div className="stat-card">
                <span>Test Accuracy</span>
                <h2>73.27%</h2>
                <p>Test-segment accuracy</p>
              </div>
            </section>

            <section className="content-card">
              <div className="section-heading">
                <div>
                  <h2>How it works</h2>
                  <p>
                    From audio recording to explainable prediction.
                  </p>
                </div>
              </div>

              <div className="steps">
                <div>
                  <span>01</span>
                  <h3>Upload Audio</h3>
                  <p>Choose a bird recording.</p>
                </div>
                <div>
                  <span>02</span>
                  <h3>AI Analysis</h3>
                  <p>Mel-spectrogram and CNN.</p>
                </div>
                <div>
                  <span>03</span>
                  <h3>Prediction</h3>
                  <p>Identify the bird species.</p>
                </div>
                <div>
                  <span>04</span>
                  <h3>Explanation</h3>
                  <p>Visualize with Grad-CAM.</p>
                </div>
              </div>
            </section>
          </>
        )}

        {activePage === "Identify Bird" && (
          <section className="content-card upload-section">
            <h2>Upload Bird Audio</h2>
            <p>Select an audio recording for species identification.</p>

            <label className="upload-box">
              <span className="upload-icon">♫</span>
              <h3>{file ? file.name : "Choose an audio file"}</h3>
              <p>Supported formats: WAV, MP3, OGG</p>

              <input
                type="file"
                accept=".wav,.mp3,.ogg,audio/wav,audio/mpeg,audio/ogg"
                onChange={handleFileChange}
              />

              <span className="primary-btn">Browse Files</span>
            </label>

            {audioUrl && (
              <div className="audio-preview">
                <h3>Audio Preview</h3>
                <audio controls src={audioUrl} />
              </div>
            )}

            <button
              className="primary-btn predict-btn"
              onClick={handlePrediction}
              disabled={!file || loading}
            >
              {loading ? "Analyzing Audio..." : "Identify Bird"}
            </button>

            {loading && (
              <p className="notice">
                Processing audio segments and generating Grad-CAM.
                Please wait.
              </p>
            )}

            {error && (
              <p className="error-message">{error}</p>
            )}

            {result && (
              <div className="result-card">
                <p className="eyebrow">PREDICTION RESULT</p>
                <h2>{result.predicted_species}</h2>

                <div className="result-stats">
                  <div>
                    <h3>{confidence}%</h3>
                    <p>Overall confidence</p>
                  </div>
                  <div>
                    <h3>{result.segment_count}</h3>
                    <p>Audio segments</p>
                  </div>
                </div>

                <p>
                  File: {result.filename}
                </p>

                <button
                  className="secondary-btn"
                  onClick={() => setActivePage("Grad-CAM")}
                >
                  View Grad-CAM →
                </button>
              </div>
            )}
          </section>
        )}

        {activePage === "Predictions" && (
          <section className="content-card">
            <h2>Prediction Results</h2>

            {result ? (
              <div className="result-card">
                <p className="eyebrow">LATEST PREDICTION</p>
                <h2>{result.predicted_species}</h2>
                <p>Audio: {result.filename}</p>
                <p>Confidence: {confidence}%</p>
                <p>Segments: {result.segment_count}</p>
              </div>
            ) : (
              <p>No predictions available. Upload a bird recording first.</p>
            )}
          </section>
        )}

        {activePage === "Grad-CAM" && (
          <section className="content-card">
            <h2>Grad-CAM Visualization</h2>
            <p>
              Visual explanation of the model's important
              time-frequency regions.
            </p>

            {gradcam?.heatmap ? (
              <>
                <div className="gradcam-info">
                  <h3>{speciesNames[result.predicted_species] || result.predicted_species}</h3>
                  <p>
                    Selected segment: {gradcam.segment_index}
                  </p>
                  <p>
                    Segment confidence:{" "}
                    {(gradcam.confidence * 100).toFixed(2)}%
                  </p>
                </div>

                <h3 className="heatmap-title">Grad-CAM Heatmap</h3>

                <GradCamHeatmap heatmap={gradcam.heatmap} />

                <p className="heatmap-caption">
                  Brighter regions represent stronger model activation.
                </p>

                <p className="heatmap-caption">
                  Grad-CAM activation heatmap (7 × 7).
                  Brighter regions indicate stronger model activation.
                </p>
              </>
            ) : (
              <p>
                No Grad-CAM visualization available. Upload an audio
                recording and generate a prediction first.
              </p>
            )}
          </section>
        )}

        {activePage === "About Project" && (
          <section className="content-card">
            <h2>About the Project</h2>
            <p>
              Bird Species Identification from Audio Using
              Mel-Spectrogram-Based Deep Learning with Grad-CAM.
            </p>
            <div className="steps">
              <div>
                <span>01</span>
                <h3>Audio Processing</h3>
                <p>32 kHz audio and 5-second segments.</p>
              </div>
              <div>
                <span>02</span>
                <h3>Mel-Spectrogram</h3>
                <p>128 Mel bands for audio representation.</p>
              </div>
              <div>
                <span>03</span>
                <h3>Classification</h3>
                <p>20 bird species categories.</p>
              </div>
              <div>
                <span>04</span>
                <h3>Explainability</h3>
                <p>Grad-CAM visualization.</p>
              </div>
            </div>
          </section>
        )}
      </main>
    </div>
  );
}

export default App;
