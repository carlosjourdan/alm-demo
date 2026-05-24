import { useEffect, useState } from "react";

interface Props {
  value: number;            // decimal in storage (0.05 for 5%)
  onChange: (val: number) => void;
  step?: number;            // step in PERCENT POINTS (default 0.5)
  min?: number;             // in percent
  max?: number;             // in percent
  className?: string;
  decimals?: number;        // display precision in percent (default 1)
}

export function PercentInput({
  value,
  onChange,
  step = 0.5,
  min,
  max,
  className,
  decimals = 1,
}: Props) {
  const pct = value * 100;
  const [text, setText] = useState(pct.toFixed(decimals));

  // Re-sync local text when the prop value moves significantly from the displayed text
  useEffect(() => {
    const current = parseFloat(text);
    if (isNaN(current) || Math.abs(current - pct) > 1e-9) {
      setText(pct.toFixed(decimals));
    }
    // We intentionally omit `text` and `decimals` from deps to avoid resetting while user types
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [value]);

  function handleChange(e: React.ChangeEvent<HTMLInputElement>) {
    const raw = e.target.value;
    setText(raw);
    const num = parseFloat(raw);
    if (!isNaN(num)) {
      onChange(num / 100);
    }
  }

  function handleBlur() {
    const num = parseFloat(text);
    if (isNaN(num)) {
      setText((value * 100).toFixed(decimals));
    } else {
      setText(num.toFixed(decimals));
    }
  }

  return (
    <div className="inline-flex items-center">
      <input
        type="number"
        step={step}
        min={min}
        max={max}
        value={text}
        onChange={handleChange}
        onBlur={handleBlur}
        className={className}
      />
      <span className="text-xs text-slate-500 ml-1">%</span>
    </div>
  );
}
