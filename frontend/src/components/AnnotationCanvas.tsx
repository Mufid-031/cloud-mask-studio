import React, { useCallback, useEffect, useRef, useState } from "react";
import { fillPolygonExact, floodFillRegion, hexToRgb, paintLine, type Point } from "../maskUtils";
import type { CloudClassInfo, ToolId } from "../types";

interface AnnotationCanvasProps {
  imageUrl: string;
  width: number;
  height: number;
  mask: Uint8Array;
  classes: CloudClassInfo[];
  visibleClasses: Record<number, boolean>;
  showOverlay: boolean;
  opacity: number;
  activeTool: ToolId;
  activeClassId: number;
  brushSize: number;
  zoomSignal: number;
  resetSignal: number;
  onMaskCommit: (nextMask: Uint8Array) => void;
  onHoverPixel: (info: { x: number; y: number; classId: number } | null) => void;
  onZoomChange: (zoom: number) => void;
}

export const AnnotationCanvas: React.FC<AnnotationCanvasProps> = ({
  imageUrl,
  width,
  height,
  mask,
  classes,
  visibleClasses,
  showOverlay,
  opacity,
  activeTool,
  activeClassId,
  brushSize,
  zoomSignal,
  resetSignal,
  onMaskCommit,
  onHoverPixel,
  onZoomChange,
}) => {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const displayCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const baseImageRef = useRef<HTMLImageElement | null>(null);
  const maskCanvasRef = useRef<HTMLCanvasElement | null>(null);

  const [zoom, setZoom] = useState(1);
  const [pan, setPan] = useState({ x: 0, y: 0 });
  const [spacePressed, setSpacePressed] = useState(false);
  const [cursorImgPos, setCursorImgPos] = useState<Point | null>(null);
  const [polyPoints, setPolyPoints] = useState<Point[]>([]);

  const isPanningRef = useRef(false);
  const panStartRef = useRef({ x: 0, y: 0, panX: 0, panY: 0 });
  const isDrawingRef = useRef(false);
  const lastDrawPtRef = useRef<Point | null>(null);
  const draftMaskRef = useRef<Uint8Array | null>(null);

  const fitView = useCallback(() => {
    const el = containerRef.current;
    if (!el || !width || !height) return;
    const pad = 64;
    const scale = Math.min(
      (el.clientWidth - pad) / width,
      (el.clientHeight - pad) / height,
      4,
    );
    const z = Math.max(0.15, Number(scale.toFixed(2)));
    setZoom(z);
    setPan({
      x: (el.clientWidth - width * z) / 2,
      y: (el.clientHeight - height * z) / 2,
    });
    onZoomChange(z);
  }, [width, height, onZoomChange]);

  useEffect(() => {
    fitView();
  }, [width, height, resetSignal, fitView]);

  useEffect(() => {
    if (zoomSignal === 0) return;
    const factor = zoomSignal > 0 ? 1.25 : 0.8;
    const el = containerRef.current;
    if (!el) return;
    const cx = el.clientWidth / 2;
    const cy = el.clientHeight / 2;
    setZoom((prev) => {
      const next = Math.min(16, Math.max(0.15, Number((prev * factor).toFixed(3))));
      const ratio = next / prev;
      setPan((p) => ({
        x: cx - (cx - p.x) * ratio,
        y: cy - (cy - p.y) * ratio,
      }));
      onZoomChange(next);
      return next;
    });
  }, [zoomSignal, onZoomChange]);

  useEffect(() => {
    let cancelled = false;
    const img = new Image();
    img.onload = () => {
      if (cancelled) return;
      baseImageRef.current = img;
      drawComposite();
    };
    img.src = imageUrl;
    return () => {
      cancelled = true;
    };
  }, [imageUrl]);

  const rebuildMaskCanvas = useCallback(
    (sourceMask: Uint8Array) => {
      let off = maskCanvasRef.current;
      if (!off) {
        off = document.createElement("canvas");
        maskCanvasRef.current = off;
      }
      if (off.width !== width || off.height !== height) {
        off.width = width;
        off.height = height;
      }
      const ctx = off.getContext("2d");
      if (!ctx) return;

      const imgData = ctx.createImageData(width, height);
      const data = imgData.data;
      const palette: [number, number, number][] = [
        [16, 185, 129],
        [239, 68, 68],
        [245, 158, 11],
        [168, 85, 247],
      ];
      for (const c of classes) {
        if (c.id >= 0 && c.id < 4) {
          palette[c.id] = hexToRgb(c.color);
        }
      }

      for (let i = 0; i < sourceMask.length; i++) {
        const cid = sourceMask[i];
        const offIdx = i * 4;
        if (!visibleClasses[cid]) {
          data[offIdx + 3] = 0;
          continue;
        }
        const [r, g, b] = palette[cid] ?? [255, 255, 255];
        data[offIdx] = r;
        data[offIdx + 1] = g;
        data[offIdx + 2] = b;
        data[offIdx + 3] = cid === 0 ? 70 : 210;
      }
      ctx.putImageData(imgData, 0, 0);
    },
    [width, height, classes, visibleClasses],
  );

  const drawComposite = useCallback(() => {
    const canvas = displayCanvasRef.current;
    const container = containerRef.current;
    if (!canvas || !container) return;

    if (canvas.width !== container.clientWidth || canvas.height !== container.clientHeight) {
      canvas.width = container.clientWidth;
      canvas.height = container.clientHeight;
    }

    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.save();
    ctx.translate(pan.x, pan.y);
    ctx.scale(zoom, zoom);
    ctx.imageSmoothingEnabled = zoom < 2.5;

    if (baseImageRef.current) {
      ctx.drawImage(baseImageRef.current, 0, 0, width, height);
    }

    if (showOverlay && maskCanvasRef.current) {
      ctx.save();
      ctx.imageSmoothingEnabled = false;
      ctx.globalAlpha = opacity;
      ctx.drawImage(maskCanvasRef.current, 0, 0, width, height);
      ctx.restore();
    }

    // Crisp hairline border around raster canvas
    ctx.strokeStyle = "#d1d5db";
    ctx.lineWidth = 1 / zoom;
    ctx.strokeRect(0, 0, width, height);

    if (zoom >= 6) {
      ctx.strokeStyle = "rgba(0,0,0,0.08)";
      ctx.lineWidth = 1 / zoom;
      ctx.beginPath();
      for (let x = 0; x <= width; x++) {
        ctx.moveTo(x, 0);
        ctx.lineTo(x, height);
      }
      for (let y = 0; y <= height; y++) {
        ctx.moveTo(0, y);
        ctx.lineTo(width, y);
      }
      ctx.stroke();
    }

    if (activeTool === "polygon" && polyPoints.length > 0) {
      const clsColor = classes.find((c) => c.id === activeClassId)?.color ?? "#2563eb";
      ctx.save();
      ctx.beginPath();
      ctx.moveTo(polyPoints[0].x, polyPoints[0].y);
      for (let i = 1; i < polyPoints.length; i++) {
        ctx.lineTo(polyPoints[i].x, polyPoints[i].y);
      }
      if (cursorImgPos) {
        ctx.lineTo(cursorImgPos.x, cursorImgPos.y);
      }
      ctx.strokeStyle = clsColor;
      ctx.lineWidth = 2 / zoom;
      ctx.stroke();

      if (polyPoints.length >= 2) {
        ctx.closePath();
        ctx.fillStyle = `${clsColor}33`;
        ctx.fill();
      }

      for (let i = 0; i < polyPoints.length; i++) {
        const pt = polyPoints[i];
        ctx.beginPath();
        ctx.arc(pt.x, pt.y, (i === 0 ? 5 : 3.5) / zoom, 0, Math.PI * 2);
        ctx.fillStyle = i === 0 ? "#ffffff" : clsColor;
        ctx.fill();
        ctx.strokeStyle = "#111827";
        ctx.lineWidth = 1.5 / zoom;
        ctx.stroke();
      }
      ctx.restore();
    }

    if ((activeTool === "brush" || activeTool === "eraser") && !spacePressed && cursorImgPos) {
      const effectiveColor =
        activeTool === "eraser"
          ? "#10b981"
          : classes.find((c) => c.id === activeClassId)?.color ?? "#111827";
      ctx.save();
      ctx.beginPath();
      ctx.arc(cursorImgPos.x, cursorImgPos.y, Math.max(0.5, brushSize), 0, Math.PI * 2);
      ctx.strokeStyle = effectiveColor;
      ctx.lineWidth = 1.5 / zoom;
      ctx.stroke();
      ctx.restore();
    }

    ctx.restore();
  }, [
    pan,
    zoom,
    width,
    height,
    showOverlay,
    opacity,
    activeTool,
    activeClassId,
    brushSize,
    polyPoints,
    cursorImgPos,
    spacePressed,
    classes,
  ]);

  useEffect(() => {
    rebuildMaskCanvas(draftMaskRef.current ?? mask);
    drawComposite();
  }, [mask, rebuildMaskCanvas, drawComposite]);

  useEffect(() => {
    const onResize = () => drawComposite();
    window.addEventListener("resize", onResize);
    return () => window.removeEventListener("resize", onResize);
  }, [drawComposite]);

  const commitPolygon = useCallback(() => {
    if (polyPoints.length < 3) {
      setPolyPoints([]);
      return;
    }
    const next = new Uint8Array(mask);
    if (fillPolygonExact(next, width, height, polyPoints, activeClassId)) {
      onMaskCommit(next);
    }
    setPolyPoints([]);
  }, [polyPoints, mask, width, height, activeClassId, onMaskCommit]);

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.target instanceof HTMLInputElement || e.target instanceof HTMLSelectElement) return;
      if (e.code === "Space") {
        setSpacePressed(true);
      } else if (e.key === "Enter" && activeTool === "polygon" && polyPoints.length >= 3) {
        e.preventDefault();
        commitPolygon();
      } else if (e.key === "Escape" && activeTool === "polygon") {
        setPolyPoints([]);
      } else if (e.key === "Backspace" && activeTool === "polygon" && polyPoints.length > 0) {
        e.preventDefault();
        setPolyPoints((prev) => prev.slice(0, -1));
      }
    };
    const onKeyUp = (e: KeyboardEvent) => {
      if (e.code === "Space") setSpacePressed(false);
    };
    window.addEventListener("keydown", onKeyDown);
    window.addEventListener("keyup", onKeyUp);
    return () => {
      window.removeEventListener("keydown", onKeyDown);
      window.removeEventListener("keyup", onKeyUp);
    };
  }, [activeTool, polyPoints.length, commitPolygon]);

  useEffect(() => {
    if (activeTool !== "polygon") setPolyPoints([]);
  }, [activeTool]);

  const toImageCoords = (clientX: number, clientY: number): Point => {
    const canvas = displayCanvasRef.current!;
    const rect = canvas.getBoundingClientRect();
    return {
      x: (clientX - rect.left - pan.x) / zoom,
      y: (clientY - rect.top - pan.y) / zoom,
    };
  };

  const handlePointerDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
    e.currentTarget.setPointerCapture(e.pointerId);
    const pt = toImageCoords(e.clientX, e.clientY);

    if (e.button === 1 || activeTool === "pan" || spacePressed) {
      isPanningRef.current = true;
      panStartRef.current = { x: e.clientX, y: e.clientY, panX: pan.x, panY: pan.y };
      return;
    }

    if (activeTool === "brush" || activeTool === "eraser") {
      const targetClass = activeTool === "eraser" ? 0 : activeClassId;
      const working = new Uint8Array(mask);
      paintLine(working, width, height, pt.x, pt.y, pt.x, pt.y, brushSize, targetClass);
      draftMaskRef.current = working;
      isDrawingRef.current = true;
      lastDrawPtRef.current = pt;
      rebuildMaskCanvas(working);
      drawComposite();
      return;
    }

    if (activeTool === "fill") {
      const working = new Uint8Array(mask);
      if (floodFillRegion(working, width, height, pt.x, pt.y, activeClassId)) {
        onMaskCommit(working);
      }
      return;
    }

    if (activeTool === "polygon") {
      const clamped: Point = {
        x: Math.max(0, Math.min(width, pt.x)),
        y: Math.max(0, Math.min(height, pt.y)),
      };
      if (polyPoints.length >= 3) {
        const first = polyPoints[0];
        const distScreen = Math.hypot(clamped.x - first.x, clamped.y - first.y) * zoom;
        if (distScreen < 10) {
          commitPolygon();
          return;
        }
      }
      setPolyPoints((prev) => [...prev, clamped]);
    }
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (isPanningRef.current) {
      const dx = e.clientX - panStartRef.current.x;
      const dy = e.clientY - panStartRef.current.y;
      setPan({ x: panStartRef.current.panX + dx, y: panStartRef.current.panY + dy });
      return;
    }

    const pt = toImageCoords(e.clientX, e.clientY);
    setCursorImgPos(pt);

    const ix = Math.floor(pt.x);
    const iy = Math.floor(pt.y);
    if (ix >= 0 && ix < width && iy >= 0 && iy < height) {
      const currentMask = draftMaskRef.current ?? mask;
      onHoverPixel({ x: ix, y: iy, classId: currentMask[iy * width + ix] });
    } else {
      onHoverPixel(null);
    }

    if (isDrawingRef.current && draftMaskRef.current && lastDrawPtRef.current) {
      const targetClass = activeTool === "eraser" ? 0 : activeClassId;
      paintLine(
        draftMaskRef.current,
        width,
        height,
        lastDrawPtRef.current.x,
        lastDrawPtRef.current.y,
        pt.x,
        pt.y,
        brushSize,
        targetClass,
      );
      lastDrawPtRef.current = pt;
      rebuildMaskCanvas(draftMaskRef.current);
      drawComposite();
    }
  };

  const handlePointerUp = () => {
    if (isPanningRef.current) {
      isPanningRef.current = false;
      return;
    }
    if (isDrawingRef.current && draftMaskRef.current) {
      const committed = draftMaskRef.current;
      draftMaskRef.current = null;
      isDrawingRef.current = false;
      lastDrawPtRef.current = null;
      onMaskCommit(committed);
    }
  };

  const handleWheel = (e: React.WheelEvent<HTMLCanvasElement>) => {
    e.preventDefault();
    const canvas = displayCanvasRef.current;
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    const my = e.clientY - rect.top;
    const factor = e.deltaY < 0 ? 1.15 : 0.87;
    const nextZoom = Math.min(16, Math.max(0.15, Number((zoom * factor).toFixed(3))));
    const ratio = nextZoom / zoom;
    setPan({
      x: mx - (mx - pan.x) * ratio,
      y: my - (my - pan.y) * ratio,
    });
    setZoom(nextZoom);
    onZoomChange(nextZoom);
  };

  const cursorClass =
    spacePressed || activeTool === "pan"
      ? "cursor-grab active:cursor-grabbing"
      : activeTool === "fill" || activeTool === "polygon"
        ? "cursor-crosshair"
        : "cursor-none";

  return (
    <div ref={containerRef} className="relative h-full w-full overflow-hidden bg-neutral-100 select-none">
      <canvas
        ref={displayCanvasRef}
        className={`block h-full w-full ${cursorClass}`}
        onPointerDown={handlePointerDown}
        onPointerMove={handlePointerMove}
        onPointerUp={handlePointerUp}
        onPointerLeave={() => {
          setCursorImgPos(null);
          onHoverPixel(null);
          handlePointerUp();
        }}
        onDoubleClick={() => {
          if (activeTool === "polygon" && polyPoints.length >= 3) {
            commitPolygon();
          }
        }}
        onWheel={handleWheel}
      />

      {activeTool === "polygon" && polyPoints.length > 0 && (
        <div className="pointer-events-none absolute top-3 left-1/2 -translate-x-1/2 rounded-md border border-neutral-200 bg-white/95 px-3 py-1 text-xs text-neutral-700 shadow-sm">
          {polyPoints.length} titik · Double-click / Enter untuk tutup · Esc batal
        </div>
      )}
    </div>
  );
};
