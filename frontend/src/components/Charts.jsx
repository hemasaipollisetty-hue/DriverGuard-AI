import React from 'react';
import {
  ArcElement,
  BarElement,
  CategoryScale,
  Chart as ChartJS,
  Filler,
  Legend,
  LinearScale,
  LineElement,
  PointElement,
  Title,
  Tooltip,
} from 'chart.js';
import { Bar, Doughnut, Line } from 'react-chartjs-2';

ChartJS.register(
  CategoryScale,
  LinearScale,
  PointElement,
  LineElement,
  BarElement,
  ArcElement,
  Title,
  Tooltip,
  Legend,
  Filler
);

const BASE_GRID = { color: 'rgba(148, 163, 184, 0.12)' };
const BASE_TICK = { color: '#94a3b8', font: { size: 11 } };

export function RiskTimelineChart({ history }) {
  const labels = history.map((h) => h.label);
  const data = {
    labels,
    datasets: [
      {
        label: 'Composite Risk',
        data: history.map((h) => h.overall),
        borderColor: '#38bdf8',
        backgroundColor: 'rgba(56, 189, 248, 0.14)',
        fill: true,
        tension: 0.3,
        pointRadius: 1.5,
      },
      {
        label: 'Drowsiness',
        data: history.map((h) => h.drowsiness),
        borderColor: '#818cf8',
        borderDash: [4, 4],
        tension: 0.3,
        pointRadius: 0,
      },
      {
        label: 'Alcohol Risk',
        data: history.map((h) => h.alcohol),
        borderColor: '#f59e0b',
        borderDash: [4, 4],
        tension: 0.3,
        pointRadius: 0,
      },
      {
        label: 'Distress',
        data: history.map((h) => h.distress),
        borderColor: '#f43f5e',
        borderDash: [4, 4],
        tension: 0.3,
        pointRadius: 0,
      },
    ],
  };

  const options = {
    responsive: true,
    maintainAspectRatio: false,
    animation: false,
    scales: {
      x: { grid: BASE_GRID, ticks: BASE_TICK },
      y: { min: 0, max: 100, grid: BASE_GRID, ticks: BASE_TICK },
    },
    plugins: {
      legend: { labels: { color: '#cbd5e1', boxWidth: 12, font: { size: 11 } } },
    },
  };

  return (
    <div className="h-56 w-full">
      {history.length === 0 ? (
        <div className="flex h-full items-center justify-center text-xs text-slate-500">
          Start monitoring to plot live risk telemetry.
        </div>
      ) : (
        <Line data={data} options={options} />
      )}
    </div>
  );
}

export function CategoryBreakdownChart({ byCategory }) {
  const entries = [
    { label: 'Drowsiness', value: byCategory?.drowsiness || 0, color: '#38bdf8' },
    { label: 'Alcohol Risk', value: byCategory?.alcohol_risk || 0, color: '#f59e0b' },
    { label: 'Cardiac Distress', value: byCategory?.cardiac_distress || 0, color: '#f43f5e' },
  ];
  const total = entries.reduce((sum, e) => sum + e.value, 0);

  if (total === 0) {
    return (
      <div className="flex h-56 items-center justify-center text-xs text-slate-500">
        No incidents recorded yet.
      </div>
    );
  }

  return (
    <div className="h-56 w-full">
      <Doughnut
        data={{
          labels: entries.map((e) => e.label),
          datasets: [
            {
              data: entries.map((e) => e.value),
              backgroundColor: entries.map((e) => e.color),
              borderColor: '#0d1424',
              borderWidth: 3,
            },
          ],
        }}
        options={{
          responsive: true,
          maintainAspectRatio: false,
          plugins: {
            legend: { position: 'bottom', labels: { color: '#cbd5e1', font: { size: 11 } } },
          },
        }}
      />
    </div>
  );
}

export function DailyIncidentsBarChart({ timeline }) {
  if (!timeline || timeline.length === 0) {
    return (
      <div className="flex h-56 items-center justify-center text-xs text-slate-500">
        Daily incident trends will appear once real alerts are logged.
      </div>
    );
  }

  return (
    <div className="h-56 w-full">
      <Bar
        data={{
          labels: timeline.map((t) => t.date),
          datasets: [
            {
              label: 'Incidents',
              data: timeline.map((t) => t.count),
              backgroundColor: 'rgba(56, 189, 248, 0.7)',
              borderColor: '#38bdf8',
              borderWidth: 1,
              borderRadius: 6,
            },
          ],
        }}
        options={{
          responsive: true,
          maintainAspectRatio: false,
          scales: {
            x: { grid: BASE_GRID, ticks: BASE_TICK },
            y: { beginAtZero: true, grid: BASE_GRID, ticks: { ...BASE_TICK, precision: 0 } },
          },
          plugins: {
            legend: { display: false },
          },
        }}
      />
    </div>
  );
}
