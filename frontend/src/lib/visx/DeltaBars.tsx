import { AxisBottom, AxisLeft } from "@visx/axis";
import { Group } from "@visx/group";
import { scaleBand, scaleLinear } from "@visx/scale";
import { Bar, Line } from "@visx/shape";

interface Props {
  delta: Record<string, number>;
  width?: number;
  height?: number;
  keys?: string[];
  maxAbs?: number;
}

export function DeltaBars({ delta, width = 360, height = 200, keys, maxAbs: maxAbsProp }: Props) {
  const margin = { top: 8, right: 8, bottom: 24, left: 64 };
  const domainKeys = keys ?? Object.keys(delta);
  const innerW = width - margin.left - margin.right;
  const innerH = height - margin.top - margin.bottom;

  const yScale = scaleBand({
    domain: domainKeys,
    range: [0, innerH],
    padding: 0.3,
  });
  const maxAbs =
    maxAbsProp ?? Math.max(0.01, ...domainKeys.map((k) => Math.abs(delta[k] ?? 0)));
  const xScale = scaleLinear({ domain: [-maxAbs, maxAbs], range: [0, innerW] });
  const zeroX = xScale(0);

  return (
    <svg width={width} height={height}>
      <Group left={margin.left} top={margin.top}>
        {domainKeys.map((k) => {
          const v = delta[k] ?? 0;
          const xLeft = xScale(Math.min(0, v));
          const w = Math.abs(xScale(v) - zeroX);
          const fill = v >= 0 ? "#16a34a" : "#dc2626";
          return (
            <Bar
              key={k}
              x={xLeft}
              y={yScale(k) ?? 0}
              width={w}
              height={yScale.bandwidth()}
              fill={fill}
            />
          );
        })}
        <Line
          from={{ x: zeroX, y: 0 }}
          to={{ x: zeroX, y: innerH }}
          stroke="#475569"
          strokeWidth={1}
        />
        <AxisLeft scale={yScale} stroke="#94a3b8" tickStroke="#94a3b8" />
        <AxisBottom
          top={innerH}
          scale={xScale}
          stroke="#94a3b8"
          tickStroke="#94a3b8"
          tickFormat={(v) => {
            const n = Number(v);
            const sign = n > 0 ? "+" : "";
            return `${sign}${(n * 100).toFixed(0)}%`;
          }}
          numTicks={5}
        />
      </Group>
    </svg>
  );
}
