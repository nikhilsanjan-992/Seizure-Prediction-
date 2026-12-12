import { useEffect, useRef, useState } from 'react';

const HEIGHT = 190;
const MARGIN = { top: 12, right: 12, bottom: 26, left: 34 };
const TICK_STEPS = [1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 900, 1800, 3600, 7200];

export function formatTime(seconds) {
  const s = Math.round(seconds);
  const pad = (n) => String(n).padStart(2, '0');
  return `${Math.floor(s / 3600)}:${pad(Math.floor((s % 3600) / 60))}:${pad(s % 60)}`;
}

// Plots the model's score for every analyzed window of the uploaded recording.
// All points come from the /predict response; nothing is smoothed or simulated.
export default function ProbabilityTimeline({
  starts, probabilities, windowSeconds, duration, threshold, detections,
}) {
  const box = useRef(null);
  const [width, setWidth] = useState(600);
  const [hover, setHover] = useState(null);

  useEffect(() => {
    const observer = new ResizeObserver(([entry]) => {
      setWidth(Math.max(260, entry.contentRect.width));
    });
    observer.observe(box.current);
    return () => observer.disconnect();
  }, []);

  const plotWidth = width - MARGIN.left - MARGIN.right;
  const plotHeight = HEIGHT - MARGIN.top - MARGIN.bottom;
  const x = (t) => MARGIN.left + (t / duration) * plotWidth;
  const y = (p) => MARGIN.top + (1 - p) * plotHeight;
  const centre = (i) => starts[i] + windowSeconds / 2;

  const path = starts
    .map((_, i) => `${i ? 'L' : 'M'}${x(centre(i)).toFixed(1)} ${y(probabilities[i]).toFixed(1)}`)
    .join('');

  const maxTicks = Math.max(2, Math.floor(plotWidth / 80));
  const step = TICK_STEPS.find((s) => duration / s <= maxTicks) || 14400;
  const ticks = [];
  for (let t = 0; t <= duration; t += step) ticks.push(t);

  function onMove(event) {
    const left = event.currentTarget.getBoundingClientRect().left;
    const t = ((event.clientX - left - MARGIN.left) / plotWidth) * duration;
    let best = 0;
    starts.forEach((_, i) => {
      if (Math.abs(centre(i) - t) < Math.abs(centre(best) - t)) best = i;
    });
    setHover(best);
  }

  return (
    <div className="timeline" ref={box}>
      <div className="timeline-title">
        Model score per {windowSeconds} s window
      </div>
      <svg
        width={width}
        height={HEIGHT}
        role="img"
        aria-label={`Model score over ${formatTime(duration)}. ${detections.length} detection(s) at or above ${threshold}.`}
        onMouseMove={onMove}
        onMouseLeave={() => setHover(null)}
      >
        {[0, 0.5, 1].map((p) => (
          <g key={p}>
            <line className="timeline-grid" x1={MARGIN.left} x2={width - MARGIN.right} y1={y(p)} y2={y(p)} />
            <text className="timeline-tick" x={MARGIN.left - 6} y={y(p) + 4} textAnchor="end">{p}</text>
          </g>
        ))}
        {ticks.map((t) => (
          <text
            key={t}
            className="timeline-tick"
            x={x(t)}
            y={HEIGHT - 8}
            textAnchor={t === 0 ? 'start' : 'middle'}
          >
            {formatTime(t)}
          </text>
        ))}
        {detections.map((d) => (
          <rect
            key={d.start}
            className="timeline-detection"
            x={x(d.start)}
            y={MARGIN.top}
            width={Math.max(2, x(Math.min(d.end, duration)) - x(d.start))}
            height={plotHeight}
          />
        ))}
        <line className="timeline-threshold" x1={MARGIN.left} x2={width - MARGIN.right} y1={y(threshold)} y2={y(threshold)} />
        <path className="timeline-line" d={path} />
        {hover !== null && (
          <g>
            <line className="timeline-crosshair" x1={x(centre(hover))} x2={x(centre(hover))} y1={MARGIN.top} y2={MARGIN.top + plotHeight} />
            <circle className="timeline-dot" cx={x(centre(hover))} cy={y(probabilities[hover])} r="4" />
          </g>
        )}
      </svg>
      <div className="timeline-readout">
        {hover === null
          ? `Dashed line: detection threshold ${threshold}. Shaded: detections.`
          : `${formatTime(starts[hover])} – ${formatTime(starts[hover] + windowSeconds)}: score ${probabilities[hover].toFixed(3)}`}
      </div>
    </div>
  );
}
