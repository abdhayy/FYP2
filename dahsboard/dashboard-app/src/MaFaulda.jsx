import React, { useEffect, useMemo, useState } from "react";
import { CartesianGrid, ReferenceLine, ResponsiveContainer, Scatter, ScatterChart, Tooltip, XAxis, YAxis, ZAxis, Legend } from "recharts";
import { GREEN, RED, fmt } from "./common.js";
import Window1 from "./Window1.jsx";
import Window2 from "./Window2.jsx";
import Window3 from "./Window3.jsx";

const CLASSES = ["normal", "imbalance", "cage_fault", "outer_race", "ball_fault", "inner_race"];
const NAMES = { normal: "Normal", imbalance: "Imbalance only (healthy bearing)", cage_fault: "Cage (FTF)", outer_race: "Outer race (BPFO)",
  ball_fault: "Ball (BSF)", inner_race: "Inner race (BPFI)" };
const COLORS = { normal: "#2ca02c", imbalance: "#17becf", cage_fault: "#d62728", outer_race: "#ff7f0e", ball_fault: "#9467bd", inner_race: "#8c564b" };
const FOLDER = { cage_fault: "cage_fault", outer_race: "outer_race", ball_fault: "ball_fault" };
const pct = (v) => (v === undefined || v === null ? "–" : `${Math.round(v * 100)} %`);

// Tab with the results of mafaulda_analysis.py (public MaFaulDa dataset, UFRJ).
export default function MaFaulda() {
  const [d, setD] = useState(null);
  const [missing, setMissing] = useState(false);
  const [zKey, setZKey] = useState("cage_fault");
  const [sc, setSc] = useState(null);
  const [lab, setLab] = useState("folder");
  const [ts, setTs] = useState("all");
  const [mk, setMk] = useState("masked");

  useEffect(() => {
    fetch("./data/mafaulda.json")
      .then((r) => (r.ok ? r.json() : Promise.reject()))
      .then((j) => {
        setD(j);
        if (j.default && j.default.includes("|")) {
          const [a, b, c] = j.default.split("|");
          setLab(a); setTs(b); setMk(c);
        } else setSc(j.default || null);
      })
      .catch(() => setMissing(true));
  }, []);

  const key = d && d.default && d.default.includes("|") ? `${lab}|${ts}|${mk}` : sc;
  const B = d && d.scenarios && key && d.scenarios[key] ? d.scenarios[key] : d;
  const scatter = useMemo(() => {
    if (!B) return {};
    const out = {};
    for (const c of CLASSES) out[c] = B.files_detail.filter((f) => f.cls === c && f.split === "test" && f.z[zKey] !== null && f.z[zKey] !== undefined).map((f) => ({ fr: f.fr, z: f.z[zKey], file: f.file }));
    return out;
  }, [B, zKey]);

  if (missing)
    return (
      <div className="window">
        <div className="panel">
          <div className="panel-title bold">MaFaulDa — no results yet</div>
          <p>Run the analysis on your laptop (where the dataset is), from the <code>dahsboard</code> folder:</p>
          <pre className="rulebox">python mafaulda_analysis.py --root "C:\Users\User\Desktop\python fyp"</pre>
          <p className="muted small">It writes <code>dashboard-app/public/data/mafaulda.json</code>, which this tab reads.</p>
        </div>
      </div>
    );
  if (!d) return <div className="card loading">Loading MaFaulDa results…</div>;

  const E = B.envelope_choice, N = B.entropy_choice;
  return (
    <div className="window">
      <div className="banner-wrap">
        <div className="win-title">
          MaFaulDa — the FYP method tested on a public dataset (UFRJ Machinery Fault Database, 50 kHz, 8-ball bearings)
        </div>
        <div className="sub">
          {Object.entries(d.files).map(([c, n]) => `${NAMES[c]}: ${n}`).join(" · ")} files · healthy range from the {d.settings.k_neighbours} reference files with the closest shaft speed (normal or same-mass imbalance) · settings chosen on the <b>tune</b> half, results below on the <b>test</b> half · exported {d.generated}
        </div>
      </div>

      {d.scenarios && d.test_sets && (
        <div className="panel">
          <div className="controls" style={{ justifyContent: "center", gap: 14 }}>
            <b>Fault labels:</b>
            <button className={lab === "folder" ? "tab on" : "tab"} onClick={() => setLab("folder")}>folder names</button>
            <button className={lab === "website" ? "tab on" : "tab"} onClick={() => setLab("website")}>dataset web page</button>
            <b>Test set:</b>
            {Object.entries(d.test_sets).map(([k, v]) => (
              <button key={k} className={ts === k ? "tab on" : "tab"} onClick={() => setTs(k)} title={v}>{k === "0g" ? "0 g" : k === "weighted" ? "6/20/35 g" : "all"}</button>
            ))}
            <b>Shaft harmonics:</b>
            <button className={mk === "masked" ? "tab on" : "tab"} onClick={() => setMk("masked")}>masked</button>
            <button className={mk === "unmasked" ? "tab on" : "tab"} onClick={() => setMk("unmasked")}>kept</button>
          </div>
          <p className="small" style={{ textAlign: "center", margin: "8px 0 0" }}><b>{B.label}</b>{d.scenarios[key] ? "" : " — this combination has no data"}</p>
          <p className="muted small" style={{ textAlign: "center", margin: "4px 0 0" }}>
            {lab === "website"
              ? "Web-page reading: folder cage_fault = outer race, outer_race = ball, ball_fault = inner race (the file counts on the page match in this order)."
              : "Folder reading: the fault is what the folder name says (cage / outer race / ball)."}{" "}
            Healthy reference: 0 g files → normal files; 6/20/35 g files → imbalance files with the same mass
            {d.weighted_reference_ok ? "" : <b style={{ color: RED }}> (imbalance folder not found — normal files used instead)</b>}.
            Masked = fault lines within ±{d.settings.mask_hz} Hz of a shaft harmonic are ignored.
          </p>
        </div>
      )}

      {d.separability && <Separability sep={d.separability} />}

      <div className="grid2">
        <div className="panel">
          <div className="panel-title bold">Detection on the TEST half</div>
          <table className="tbl wide">
            <thead>
              <tr><th>Class</th><th>Files</th><th>A · Envelope: fault / normal correct</th><th>B · Right fault type (of the detected)</th><th>Entropy: correct</th></tr>
            </thead>
            <tbody>
              {CLASSES.filter((c) => B.test[c]).map((c) => {
                const v = B.test[c];
                return (
                  <tr key={c}>
                    <td style={{ color: COLORS[c], fontWeight: 700 }}>{NAMES[c]}</td>
                    <td>{v.n}</td>
                    <td><Bar v={v.env_correct} /></td>
                    <td>{c === "normal" || c === "imbalance" ? "–" : v.type_possible === false ? <span className="muted small">not possible — all lines on shaft harmonics</span> : v.type_given_detected === null || v.type_given_detected === undefined ? <Bar v={v.env_type_correct} /> : <Bar v={v.type_given_detected} />}</td>
                    <td><Bar v={v.ent_correct} /></td>
                  </tr>
                );
              })}
            </tbody>
          </table>
          <p className="muted small">For healthy bearings (normal, imbalance only) "correct" means no false alarm. Rule: a fault is declared when its z-score against the healthy range is ≥ {d.settings.z_clear} (entropy: |z| ≥ {d.settings.z_clear}).</p>
        </div>

        <div className="panel">
          <div className="panel-title bold">Settings chosen automatically (tune half)</div>
          <table className="tbl wide">
            <thead><tr><th>Detector</th><th>Sensor</th><th>Band / measure</th><th>Tune hit</th><th>Tune false alarm</th></tr></thead>
            <tbody>
              {Object.entries(E).map(([c, e]) => !e ? (
                <tr key={c}>
                  <td style={{ color: COLORS[c], fontWeight: 700 }}>{NAMES[c]}</td>
                  <td colSpan={4} className="muted">no detector — every {c === "outer_race" ? "BPFO" : "fault"} line sits on a shaft harmonic</td>
                </tr>
              ) : (
                <tr key={c}>
                  <td style={{ color: COLORS[c], fontWeight: 700 }}>{NAMES[c]}</td>
                  <td>{e.sensor}</td>
                  <td>{e.band[0]}–{e.band[1]} Hz, {e.line} lines</td>
                  <td>{pct(e.tune_hit)}</td>
                  <td>{pct(e.tune_false_alarm)}</td>
                </tr>
              ))}
              <tr>
                <td style={{ fontWeight: 700 }}>Entropy (any fault)</td>
                <td>{N.sensor}</td>
                <td>{N.name}</td>
                <td>{pct(N.tune_hit)}</td>
                <td>{pct(N.tune_false_alarm)}</td>
              </tr>
            </tbody>
          </table>

          <div className="panel-title bold" style={{ marginTop: 12 }}>Confusion matrix — envelope method, test half</div>
          <table className="tbl wide">
            <thead><tr><th>true ↓ / found →</th>{(B.found_classes || CLASSES).map((c) => <th key={c}>{c === "normal" ? "No fault" : NAMES[c]}</th>)}</tr></thead>
            <tbody>
              {(B.classes || CLASSES).map((a) => (
                <tr key={a}>
                  <td style={{ color: COLORS[a], fontWeight: 700 }}>{NAMES[a]}</td>
                  {(B.found_classes || CLASSES).map((b) => {
                    const ok = a === b || ((a === "normal" || a === "imbalance") && b === "normal");
                    return (
                    <td key={b} style={{ fontWeight: ok ? 700 : 400, background: ok ? "#eaf6ea" : B.confusion_test[a][b] ? "#fdeaea" : undefined }}>
                      {B.confusion_test[a][b]}
                    </td>
                    );
                  })}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      <div className="panel">
        <div className="panel-title bold">
          z-score of the{" "}
          <select value={zKey} onChange={(e) => setZKey(e.target.value)}>
            {Object.keys(E).filter((c) => E[c]).map((c) => <option key={c} value={c}>{NAMES[c]} detector</option>)}
          </select>{" "}
          against shaft speed (test files) — above the red line = fault declared
        </div>
        <ResponsiveContainer width="100%" height={320}>
          <ScatterChart margin={{ top: 10, right: 20, bottom: 24, left: 8 }}>
            <CartesianGrid strokeOpacity={0.3} />
            <XAxis dataKey="fr" type="number" name="shaft speed" unit=" Hz" domain={["dataMin - 1", "dataMax + 1"]} label={{ value: "Shaft speed (Hz)", position: "insideBottom", offset: -12 }} />
            <YAxis dataKey="z" type="number" name="z" width={50} />
            <ZAxis range={[36, 36]} />
            <Tooltip formatter={(v) => fmt(v, 2)} cursor={{ strokeDasharray: "3 3" }} />
            <ReferenceLine y={d.settings.z_clear} stroke={RED} strokeDasharray="5 3" />
            <Legend verticalAlign="top" height={24} />
            {CLASSES.map((c) => <Scatter key={c} name={NAMES[c]} data={scatter[c]} fill={COLORS[c]} fillOpacity={0.75} />)}
          </ScatterChart>
        </ResponsiveContainer>
      </div>

      <div className="panel">
        <div className="panel-title bold">By bearing and imbalance weight (test half)</div>
        <table className="tbl wide">
          <thead><tr><th>Bearing</th><th>Weight</th><th>Fault</th><th>Folder</th><th>Reference</th><th>Files</th><th>Envelope detected</th><th>Right type</th><th>Entropy detected</th></tr></thead>
          <tbody>
            {B.by_group_test.map((g, i) => (
              <tr key={i}>
                <td>{g.bearing}</td><td>{g.weight}</td>
                <td style={{ color: COLORS[g.cls], fontWeight: 600 }}>{NAMES[g.cls]}</td>
                <td className="muted">{g.folder}</td><td className="muted">{g.reference}</td>
                <td>{g.n}</td><td>{pct(g.env_detected)}</td><td>{pct(g.env_type_correct)}</td><td>{pct(g.ent_detected)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <FileViewer />
      <p className="howto">
        Fault lines from the MaFaulDa bearing factors (× shaft speed): FTF {d.settings.fault_factors.FTF}, BSF {d.settings.fault_factors.BSF},
        BPFO {d.settings.fault_factors.BPFO}, BPFI {d.settings.fault_factors.BPFI}. Shaft speed from the tachometer of every file.
        Analysis functions from <code>{d.script}</code>.
      </p>
    </div>
  );
}

function Bar({ v }) {
  const c = v >= 0.9 ? GREEN : v >= 0.6 ? "#c98a00" : RED;
  return (
    <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
      <div style={{ width: 120, height: 10, background: "#eee", borderRadius: 5, overflow: "hidden" }}>
        <div style={{ width: `${Math.round(v * 100)}%`, height: "100%", background: c }} />
      </div>
      <b style={{ color: c }}>{pct(v)}</b>
    </div>
  );
}

// Which fault lines coincide with a shaft harmonic for the MaFaulDa bearing (BPFO = 2.998 x fr, BPFI = 5.002 x fr ...).
function Separability({ sep }) {
  const nm = { FTF: "cage_fault", BSF: "ball_fault", BPFO: "outer_race", BPFI: "inner_race" };
  return (
    <div className="panel">
      <div className="panel-title bold">Can each fault be told apart from shaft vibration? (fault lines vs shaft harmonics k × fr, at 25 Hz)</div>
      <table className="tbl wide">
        <thead><tr><th>Fault</th><th>Lines (× shaft speed)</th><th>Verdict</th></tr></thead>
        <tbody>
          {Object.entries(sep).map(([f, ls]) => {
            const all = ls.every((l) => l.masked);
            return (
              <tr key={f}>
                <td style={{ color: nm[f] ? COLORS[nm[f]] : "#555", fontWeight: 700 }}>{f}</td>
                <td>
                  {ls.map((l) => (
                    <span key={l.name} style={{ marginRight: 12, color: l.masked ? RED : undefined }} title={`nearest shaft harmonic ${l.nearest}, ${l.gap_hz} Hz away`}>
                      {l.name} {l.ratio}×{l.masked ? ` ≈ ${l.nearest}` : ""}
                    </span>
                  ))}
                </td>
                <td style={{ color: all ? RED : GREEN, fontWeight: 600 }}>{all ? "NOT separable — every line is a shaft harmonic" : "separable"}</td>
              </tr>
            );
          })}
        </tbody>
      </table>
      <p className="muted small">
        On this bearing BPFO ≈ 3 × fr and BPFI ≈ 5 × fr, so imbalance, misalignment or coupling vibration appears at exactly the same frequencies.
        That is why many cage and ball files were called "outer race". With masking these lines are ignored, so an outer-race fault can still
        be <i>detected</i> (by the other detectors or entropy) but not <i>named</i> from its frequency.
      </p>
    </div>
  );
}

// One MaFaulDa file shown in the same three windows as your own recordings (exported by mafaulda_analysis.py).
function FileViewer() {
  const [list, setList] = useState(null);
  const [id, setId] = useState(null);
  const [view, setView] = useState(null);
  const [win, setWin] = useState("w1");

  useEffect(() => {
    fetch("./data/mafaulda_views/index.json")
      .then((r) => (r.ok ? r.json() : Promise.reject()))
      .then((l) => { setList(l); if (l.length) setId(l[0].id); })
      .catch(() => setList([]));
  }, []);
  useEffect(() => {
    if (!id) return;
    setView(null);
    fetch(`./data/mafaulda_views/${id}.json`).then((r) => r.json()).then(setView);
  }, [id]);

  if (!list) return null;
  if (!list.length)
    return (
      <div className="panel">
        <div className="panel-title bold">Single file — live monitor, entropy and VMD</div>
        <p className="muted small">No file views exported yet. Run <code>mafaulda_analysis.py</code> again (without <code>--no-views</code>).</p>
      </div>
    );
  const mf = view && view.s.mafaulda;
  return (
    <div className="panel">
      <div className="panel-title bold">Single file — the same three windows as your own recordings</div>
      <div className="controls" style={{ justifyContent: "center", margin: "6px 0 10px" }}>
        <label>
          File
          <select value={id || ""} onChange={(e) => setId(e.target.value)}>
            {list.map((v) => (
              <option key={v.id} value={v.id}>
                {NAMES[v.cls]} · {v.bearing === "-" ? "" : v.bearing + " · " + v.weight + " · "}{fmt(v.fr, 1)} Hz — {v.file}
              </option>
            ))}
          </select>
        </label>
        {[["w1", "1 · Live monitor"], ["w2", "2 · Entropy"], ["w3", "3 · VMD"]].map(([k, l]) => (
          <button key={k} className={win === k ? "tab on" : "tab"} onClick={() => setWin(k)}>{l}</button>
        ))}
      </div>
      {!view ? (
        <div className="loading">Loading…</div>
      ) : (
        <>
          <p className="muted small" style={{ textAlign: "center", margin: "0 0 8px" }}>
            Folder: <b style={{ color: COLORS[mf.cls] }}>{NAMES[mf.cls]}</b>
            {mf.website && mf.website !== mf.cls ? <> (web page: <b style={{ color: COLORS[mf.website] }}>{NAMES[mf.website]}</b>)</> : null} · shaft {fmt(mf.fr, 2)} Hz · envelope on {mf.envSensor},{" "}
            {view.s.band[0]}–{view.s.band[1]} Hz (the band of the {NAMES[mf.detector]} detector) · entropy on {mf.entSensor} · healthy reference:{" "}
            {view.s.entropy.source}, threshold {fmt(view.s.faultDb, 1)} dB · {mf.split} half
          </p>
          {win === "w1" ? <Window1 s={view.s} w={view.w} /> : win === "w2" ? <Window2 s={view.s} w={view.w} /> : <Window3 s={view.s} w={view.w} />}
        </>
      )}
    </div>
  );
}
