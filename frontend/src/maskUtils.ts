import type { CloudClassInfo, SceneStats } from "./types";

export interface Point {
  x: number;
  y: number;
}

export function paintCircle(
  mask: Uint8Array,
  width: number,
  height: number,
  cx: number,
  cy: number,
  radius: number,
  classId: number,
): void {
  const r = Math.max(1, Math.round(radius));
  const rSq = (r - 0.35) * (r - 0.35);
  const minX = Math.max(0, Math.floor(cx - r));
  const maxX = Math.min(width - 1, Math.ceil(cx + r));
  const minY = Math.max(0, Math.floor(cy - r));
  const maxY = Math.min(height - 1, Math.ceil(cy + r));

  for (let y = minY; y <= maxY; y++) {
    const dy = y - cy;
    const rowOffset = y * width;
    for (let x = minX; x <= maxX; x++) {
      const dx = x - cx;
      if (dx * dx + dy * dy <= rSq || r === 1) {
        if (r === 1 && (Math.round(cx) !== x || Math.round(cy) !== y)) continue;
        mask[rowOffset + x] = classId;
      }
    }
  }
}

export function paintLine(
  mask: Uint8Array,
  width: number,
  height: number,
  x0: number,
  y0: number,
  x1: number,
  y1: number,
  radius: number,
  classId: number,
): void {
  const dx = x1 - x0;
  const dy = y1 - y0;
  const dist = Math.hypot(dx, dy);
  const steps = Math.max(1, Math.ceil(dist * 1.5));
  for (let i = 0; i <= steps; i++) {
    const t = i / steps;
    paintCircle(mask, width, height, x0 + dx * t, y0 + dy * t, radius, classId);
  }
}

export function floodFillRegion(
  mask: Uint8Array,
  width: number,
  height: number,
  startX: number,
  startY: number,
  newClassId: number,
): boolean {
  const sx = Math.floor(startX);
  const sy = Math.floor(startY);
  if (sx < 0 || sx >= width || sy < 0 || sy >= height) return false;

  const oldClass = mask[sy * width + sx];
  if (oldClass === newClassId) return false;

  const visited = new Uint8Array(width * height);
  const queue = new Int32Array(width * height);
  let head = 0;
  let tail = 0;

  const startIdx = sy * width + sx;
  queue[tail++] = startIdx;
  visited[startIdx] = 1;

  while (head < tail) {
    const idx = queue[head++];
    mask[idx] = newClassId;
    const x = idx % width;
    const y = (idx - x) / width;

    if (x > 0) {
      const n = idx - 1;
      if (!visited[n] && mask[n] === oldClass) {
        visited[n] = 1;
        queue[tail++] = n;
      }
    }
    if (x < width - 1) {
      const n = idx + 1;
      if (!visited[n] && mask[n] === oldClass) {
        visited[n] = 1;
        queue[tail++] = n;
      }
    }
    if (y > 0) {
      const n = idx - width;
      if (!visited[n] && mask[n] === oldClass) {
        visited[n] = 1;
        queue[tail++] = n;
      }
    }
    if (y < height - 1) {
      const n = idx + width;
      if (!visited[n] && mask[n] === oldClass) {
        visited[n] = 1;
        queue[tail++] = n;
      }
    }
  }
  return true;
}

export function fillPolygonExact(
  mask: Uint8Array,
  width: number,
  height: number,
  points: Point[],
  classId: number,
): boolean {
  if (points.length < 3) return false;

  let minY = height - 1;
  let maxY = 0;
  for (const p of points) {
    minY = Math.min(minY, Math.floor(p.y));
    maxY = Math.max(maxY, Math.ceil(p.y));
  }
  minY = Math.max(0, minY);
  maxY = Math.min(height - 1, maxY);

  const nodes: number[] = [];
  for (let y = minY; y <= maxY; y++) {
    nodes.length = 0;
    const py = y + 0.5;
    let j = points.length - 1;
    for (let i = 0; i < points.length; i++) {
      const pi = points[i];
      const pj = points[j];
      if ((pi.y < py && pj.y >= py) || (pj.y < py && pi.y >= py)) {
        nodes.push(pi.x + ((py - pi.y) / (pj.y - pi.y)) * (pj.x - pi.x));
      }
      j = i;
    }
    nodes.sort((a, b) => a - b);
    const rowOffset = y * width;
    for (let i = 0; i < nodes.length - 1; i += 2) {
      const xStart = Math.max(0, Math.floor(nodes[i]));
      const xEnd = Math.min(width - 1, Math.floor(nodes[i + 1]));
      for (let x = xStart; x <= xEnd; x++) {
        mask[rowOffset + x] = classId;
      }
    }
  }
  return true;
}

export function computeLocalStats(mask: Uint8Array, classes: CloudClassInfo[]): SceneStats {
  const counts = [0, 0, 0, 0];
  for (let i = 0; i < mask.length; i++) {
    const v = mask[i];
    if (v >= 0 && v < 4) counts[v]++;
  }
  const total = mask.length;
  const occluded = total - counts[0];
  return {
    total_pixels: total,
    occluded_pixels: occluded,
    occluded_percent: total ? Number(((occluded / total) * 100).toFixed(2)) : 0,
    classes: classes.map((c) => ({
      id: c.id,
      key: c.key,
      name: c.name,
      color: c.color,
      pixels: counts[c.id],
      percent: total ? Number(((counts[c.id] / total) * 100).toFixed(2)) : 0,
    })),
  };
}

export function hexToRgb(hex: string): [number, number, number] {
  const clean = hex.replace("#", "");
  return [
    parseInt(clean.slice(0, 2), 16),
    parseInt(clean.slice(2, 4), 16),
    parseInt(clean.slice(4, 6), 16),
  ];
}
