import { Group } from "@visx/group";
import { scaleLinear, scaleBand } from "@visx/scale";
import { Bar } from "@visx/shape";
import { AxisBottom, AxisLeft } from "@visx/axis";

interface Props {
  weights: Record<string, number>;
  color?: string;
  width?: number;
  height?: number;
}

export function AllocationBars({ weights, color = "#94a3b8", width = 360, height = 200 }: Props) {
  const margin = { top: 8, right: 8, bottom: 24, left: 64 };
  const entries = Object.entries(weights).filter(([, v]) => Math.abs(v) > 1e-6);
  const innerW = width - margin.left - margin.right;
  const innerH = height - margin.top - margin.bottom;

  const yScale = scaleBand({
    domain: entries.map(([k]) => k),
    range: [0, innerH],
    padding: 0.3,
  });
  const maxV = Math.max(...entries.map(([, v]) => v), 0.1);
  const xScale = scaleLinear({ domain: [0, maxV], range: [0, innerW] });

  return (
    <svg width={width} height={height}>
      <Group left={margin.left} top={margin.top}>
        {entries.map(([k, v]) => (
          <Bar
            key={k}
            x={0}
            y={yScale(k) ?? 0}
            width={xScale(v)}
            height={yScale.bandwidth()}
            fill={color}
          />
        ))}
        <AxisLeft scale={yScale} stroke="#94a3b8" tickStroke="#94a3b8" />
        <AxisBottom
          top={innerH}
          scale={xScale}
          stroke="#94a3b8"
          tickStroke="#94a3b8"
          tickFormat={(v) => `${(Number(v) * 100).toFixed(0)}%`}
        />
      </Group>
    </svg>
  );
}
