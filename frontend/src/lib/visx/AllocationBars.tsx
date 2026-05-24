import { Group } from "@visx/group";
import { scaleLinear, scaleBand } from "@visx/scale";
import { Bar } from "@visx/shape";
import { AxisBottom, AxisLeft } from "@visx/axis";

interface Props {
  weights: Record<string, number>;
  color?: string;
  width?: number;
  height?: number;
  // If provided, use this domain (in order) for the y axis. Missing keys render as 0.
  // Lets sibling charts share row alignment.
  keys?: string[];
  // If provided, use this max for the x axis. Lets sibling charts share scale.
  maxV?: number;
}

export function AllocationBars({
  weights,
  color = "#94a3b8",
  width = 360,
  height = 200,
  keys,
  maxV: maxVProp,
}: Props) {
  const margin = { top: 8, right: 8, bottom: 24, left: 64 };
  const domainKeys =
    keys ?? Object.entries(weights).filter(([, v]) => Math.abs(v) > 1e-6).map(([k]) => k);
  const innerW = width - margin.left - margin.right;
  const innerH = height - margin.top - margin.bottom;

  const yScale = scaleBand({
    domain: domainKeys,
    range: [0, innerH],
    padding: 0.3,
  });
  const maxV = maxVProp ?? Math.max(...domainKeys.map((k) => weights[k] ?? 0), 0.1);
  const xScale = scaleLinear({ domain: [0, maxV], range: [0, innerW] });

  return (
    <svg width={width} height={height}>
      <Group left={margin.left} top={margin.top}>
        {domainKeys.map((k) => {
          const v = weights[k] ?? 0;
          return (
            <Bar
              key={k}
              x={0}
              y={yScale(k) ?? 0}
              width={xScale(Math.max(0, v))}
              height={yScale.bandwidth()}
              fill={color}
            />
          );
        })}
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
