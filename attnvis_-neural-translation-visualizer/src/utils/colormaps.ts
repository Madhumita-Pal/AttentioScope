import type { ColormapName } from '../types';

type RGB = [number, number, number];

// Calibrated for dark #141417 matrix wells so 0.00 blends smoothly into obsidian surface
const STOPS: Record<ColormapName, RGB[]> = {
  cobalt: [
    [20, 20, 23],   // #141417
    [23, 37, 84],   // #172554
    [29, 78, 216],  // #1d4ed8
    [59, 130, 246], // #3b82f6
    [147, 197, 253],// #93c5fd
  ],
  viridis: [
    [20, 20, 23],
    [49, 16, 104],
    [33, 145, 140],
    [53, 183, 121],
    [253, 231, 37],
  ],
  amber: [
    [20, 20, 23],
    [69, 26, 3],
    [180, 83, 9],
    [245, 158, 11],
    [254, 243, 199],
  ],
  slate: [
    [20, 20, 23],
    [39, 39, 42],
    [82, 82, 91],
    [161, 161, 170],
    [244, 244, 245],
  ],
};

function interpolateColor(stops: RGB[], t: number): RGB {
  const clamped = Math.max(0, Math.min(1, t));
  const scaled = clamped * (stops.length - 1);
  const idx = Math.floor(scaled);
  const frac = scaled - idx;
  if (idx >= stops.length - 1) return stops[stops.length - 1];
  const a = stops[idx];
  const b = stops[idx + 1];
  return [
    Math.round(a[0] + (b[0] - a[0]) * frac),
    Math.round(a[1] + (b[1] - a[1]) * frac),
    Math.round(a[2] + (b[2] - a[2]) * frac),
  ];
}

export function getAttentionCellColors(
  value: number,
  colormap: ColormapName
): { bg: string; fg: string } {
  const [r, g, b] = interpolateColor(STOPS[colormap], value);
  const luminance = (0.299 * r + 0.587 * g + 0.114 * b) / 255;
  // On near-zero dark cells use muted zinc ink; on bright high-weight cells switch to dark obsidian ink
  let fg = '#f4f4f5';
  if (value < 0.04) {
    fg = '#71717a';
  } else if (luminance > 0.56) {
    fg = '#09090b';
  }
  return {
    bg: `rgb(${r}, ${g}, ${b})`,
    fg,
  };
}

export function getLegendGradient(colormap: ColormapName): string {
  const stops = STOPS[colormap].map(([r, g, b]) => `rgb(${r}, ${g}, ${b})`).join(', ');
  return `linear-gradient(to right, ${stops})`;
}
