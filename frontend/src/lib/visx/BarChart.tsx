import { AxisBottom, AxisLeft } from "@visx/axis";
import { Group } from "@visx/group";
import { scaleBand, scaleLinear } from "@visx/scale";
import { Bar } from "@visx/shape";

export interface BarDatum {
  label: string;
  groups: { name: string; value: number; color: string }[];
}

interface Props {
  data: BarDatum[];
  width?: number;
  height?: number;
}

export function GroupedBarChart({ data, width = 480, height = 220 }: Props) {
  const margin = { top: 12, right: 12, bottom: 30, left: 60 };
  const innerW = width - margin.left - margin.right;
  const innerH = height - margin.top - margin.bottom;

  const yScale = scaleBand({
    domain: data.map((d) => d.label),
    range: [0, innerH],
    padding: 0.2,
  });
  const allValues = data.flatMap((d) => d.groups.map((g) => g.value));
  const maxAbs = Math.max(0.01, ...allValues.map(Math.abs));
  const xScale = scaleLinear({ domain: [-maxAbs, maxAbs], range: [0, innerW] });

  return (
    <svg width={width} height={height}>
      <Group left={margin.left} top={margin.top}>
        {data.map((d) => {
          const bandY = yScale(d.label) ?? 0;
          const groupH = (yScale.bandwidth() / d.groups.length);
          return d.groups.map((g, i) => {
            const x = xScale(Math.min(0, g.value));
            const w = Math.abs(xScale(g.value) - xScale(0));
            return (
              <Bar
                key={`${d.label}-${g.name}`}
                x={x}
                y={bandY + i * groupH}
                width={w}
                height={groupH - 2}
                fill={g.color}
              />
            );
          });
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
