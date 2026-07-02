"use client";

/**
 * page.tsx — Phase 4: the single-page CO2 dashboard.
 *
 * Three pieces of UI, all driven by the FastAPI backend at localhost:8000:
 *   1. Country + category dropdowns (from GET /countries).
 *   2. A line chart of historical emissions + the model's forecast
 *      (GET /emissions + GET /predict), forecast drawn as a dashed line.
 *   3. A pie chart breaking down all 5 categories for a chosen year
 *      (GET /emissions with no category, filtered client-side by year).
 *
 * It's a Client Component ("use client") because Recharts and all the
 * dropdown state/effects need to run in the browser.
 */

import { useEffect, useState } from "react";
import {
  CartesianGrid,
  Cell,
  Legend,
  Line,
  LineChart,
  Pie,
  PieChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

const API = "http://127.0.0.1:8000";
const HORIZON = 10; // years to forecast

// Consistent colors for the 5 categories (matches the pie slices).
const COLORS: Record<string, string> = {
  coal: "#4c78a8",
  oil: "#f58518",
  gas: "#54a24b",
  other: "#b279a2", // cement + flaring, lumped together
};

type Series = { year: number; value: number };
type BreakdownRow = { year: number; category: string; value: number };
type LinePoint = { year: number; historical?: number; predicted?: number };

export default function Home() {
  const [countries, setCountries] = useState<string[]>([]);
  const [categories, setCategories] = useState<string[]>([]);
  const [country, setCountry] = useState("");
  const [category, setCategory] = useState("");

  const [lineData, setLineData] = useState<LinePoint[]>([]);
  const [breakdown, setBreakdown] = useState<BreakdownRow[]>([]);
  const [years, setYears] = useState<number[]>([]);
  const [selectedYear, setSelectedYear] = useState<number | null>(null);

  // 1) On mount: load the dropdown options and pick sensible defaults.
  useEffect(() => {
    fetch(`${API}/countries`)
      .then((r) => r.json())
      .then((d) => {
        setCountries(d.countries);
        setCategories(d.categories);
        setCountry(d.countries.includes("United States") ? "United States" : d.countries[0]);
        setCategory("total"); // default to the overall (all-sources) view
      })
      .catch(() => setCountries([]));
  }, []);

  // 2) When country or category changes: load history + forecast for the line chart.
  useEffect(() => {
    if (!country || !category) return;
    Promise.all([
      fetch(`${API}/emissions?country=${encodeURIComponent(country)}&category=${category}`).then((r) => r.json()),
      fetch(`${API}/predict?country=${encodeURIComponent(country)}&category=${category}&horizon=${HORIZON}`).then((r) => r.json()),
    ]).then(([emissions, prediction]) => {
      const hist: Series[] = emissions.data ?? [];
      const pred: Series[] = prediction.predictions ?? [];
      setLineData(mergeLine(hist, pred));
    });
  }, [country, category]);

  // 3) When country changes: load the full category breakdown (all years).
  useEffect(() => {
    if (!country) return;
    fetch(`${API}/emissions?country=${encodeURIComponent(country)}`)
      .then((r) => r.json())
      .then((d) => {
        const rows: BreakdownRow[] = d.data ?? [];
        setBreakdown(rows);
        const uniqueYears = Array.from(new Set(rows.map((r) => r.year))).sort((a, b) => a - b);
        setYears(uniqueYears);
        setSelectedYear(uniqueYears[uniqueYears.length - 1] ?? null); // latest year
      });
  }, [country]);

  // Slice the breakdown down to the selected year for the pie chart.
  const pieData =
    selectedYear === null
      ? []
      : breakdown
          .filter((r) => r.year === selectedYear)
          .map((r) => ({ name: r.category, value: r.value }));

  if (!countries.length) {
    return (
      <main className="container">
        <p className="status">Loading… (is the API running on port 8000?)</p>
      </main>
    );
  }

  return (
    <main className="container">
      <h1>CO2 Impact Predictor</h1>
      <p className="subtitle">Historical emissions by fuel source, with a PyTorch forecast.</p>

      {/* Dropdowns */}
      <div className="controls">
        <div className="control">
          <label htmlFor="country">Country</label>
          <select id="country" value={country} onChange={(e) => setCountry(e.target.value)}>
            {countries.map((c) => (
              <option key={c} value={c}>{c}</option>
            ))}
          </select>
        </div>
        <div className="control">
          <label htmlFor="category">Category</label>
          <select id="category" value={category} onChange={(e) => setCategory(e.target.value)}>
            <option value="total">Total (all sources)</option>
            {categories.map((c) => (
              <option key={c} value={c}>{c}</option>
            ))}
          </select>
        </div>
      </div>

      {/* Line chart: history + forecast */}
      <section className="panel">
        <h2>{country} — {category}: history &amp; {HORIZON}-year forecast</h2>
        <ResponsiveContainer width="100%" height={360}>
          <LineChart data={lineData} margin={{ top: 8, right: 24, bottom: 8, left: 8 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="#eef0f3" />
            <XAxis dataKey="year" tick={{ fontSize: 12 }} />
            <YAxis tick={{ fontSize: 12 }} width={64} label={{ value: "Mt CO2", angle: -90, position: "insideLeft", style: { fontSize: 12 } }} />
            <Tooltip formatter={(v) => `${Number(v).toFixed(1)} Mt`} />
            <Legend />
            <Line type="monotone" dataKey="historical" name="Historical" stroke="#4c78a8" dot={false} strokeWidth={2} connectNulls isAnimationActive={false} />
            <Line type="monotone" dataKey="predicted" name="Forecast" stroke="#e45756" strokeDasharray="6 4" dot={false} strokeWidth={2} connectNulls isAnimationActive={false} />
          </LineChart>
        </ResponsiveContainer>
      </section>

      {/* Pie chart: category breakdown for a year */}
      <section className="panel">
        <div className="controls">
          <div className="control">
            <label htmlFor="year">Breakdown year</label>
            <select
              id="year"
              value={selectedYear ?? ""}
              onChange={(e) => setSelectedYear(Number(e.target.value))}
            >
              {years.map((y) => (
                <option key={y} value={y}>{y}</option>
              ))}
            </select>
          </div>
        </div>
        <h2>{country} emissions by category, {selectedYear}</h2>
        <ResponsiveContainer width="100%" height={320}>
          <PieChart>
            <Pie
              data={pieData}
              dataKey="value"
              nameKey="name"
              cx="50%"
              cy="50%"
              outerRadius={110}
              label={(entry) => entry.name}
              isAnimationActive={false}
            >
              {pieData.map((entry) => (
                <Cell key={entry.name} fill={COLORS[entry.name] ?? "#999"} />
              ))}
            </Pie>
            <Tooltip formatter={(v) => `${Number(v).toFixed(1)} Mt`} />
          </PieChart>
        </ResponsiveContainer>
      </section>
    </main>
  );
}

/**
 * Merge the historical and predicted series into one array keyed by year.
 * The last historical point is also copied into `predicted` so the dashed
 * forecast line visually connects to the solid history line.
 */
function mergeLine(hist: Series[], pred: Series[]): LinePoint[] {
  const map = new Map<number, LinePoint>();
  hist.forEach((d) => map.set(d.year, { year: d.year, historical: d.value }));

  if (hist.length) {
    const last = hist[hist.length - 1];
    const point = map.get(last.year);
    if (point) point.predicted = last.value; // bridge point
  }

  pred.forEach((d) => {
    const existing = map.get(d.year) ?? { year: d.year };
    existing.predicted = d.value;
    map.set(d.year, existing);
  });

  return Array.from(map.values()).sort((a, b) => a.year - b.year);
}
