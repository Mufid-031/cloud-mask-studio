import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  AlertCircle,
  Brush,
  Download,
  Eraser,
  Eye,
  EyeOff,
  Hand,
  Maximize2,
  PaintBucket,
  Pentagon,
  Plus,
  Redo2,
  RefreshCw,
  Save,
  Undo2,
  Upload,
  ZoomIn,
  ZoomOut,
} from "lucide-react";
import { api, base64ToUint8 } from "./api";
import { AnnotationCanvas } from "./components/AnnotationCanvas";
import { computeLocalStats } from "./maskUtils";
import type {
  CloudClassInfo,
  ModelStatus,
  SceneListItem,
  SceneMeta,
  ToolId,
} from "./types";

const MAX_HISTORY = 40;

export default function App() {
  const [classes, setClasses] = useState<CloudClassInfo[]>([]);
  const [presets, setPresets] = useState<Record<string, string>>({});
  const [modelStatus, setModelStatus] = useState<ModelStatus | null>(null);
  const [scenes, setScenes] = useState<SceneListItem[]>([]);

  const [sceneId, setSceneId] = useState<string | null>(null);
  const [sceneMeta, setSceneMeta] = useState<SceneMeta | null>(null);
  const [mask, setMask] = useState<Uint8Array>(new Uint8Array(0));
  const [history, setHistory] = useState<Uint8Array[]>([]);
  const [historyIdx, setHistoryIdx] = useState(-1);
  const [dirty, setDirty] = useState(false);

  const [activeTool, setActiveTool] = useState<ToolId>("brush");
  const [activeClassId, setActiveClassId] = useState<number>(1);
  const [brushSize, setBrushSize] = useState<number>(8);
  const [preset, setPreset] = useState<string>("true_color");
  const [showOverlay, setShowOverlay] = useState<boolean>(true);
  const [opacity, setOpacity] = useState<number>(0.65);
  const [visibleClasses, setVisibleClasses] = useState<Record<number, boolean>>({
    0: false,
    1: true,
    2: true,
    3: true,
  });

  const [zoomSignal, setZoomSignal] = useState<number>(0);
  const [resetSignal, setResetSignal] = useState<number>(0);
  const [displayZoom, setDisplayZoom] = useState<number>(1);
  const [hoverPixel, setHoverPixel] = useState<{ x: number; y: number; classId: number } | null>(null);

  const [busy, setBusy] = useState<boolean>(false);
  const [toast, setToast] = useState<{ type: "ok" | "err"; text: string } | null>(null);
  const [previewBust, setPreviewBust] = useState<number>(1);

  const sceneUploadRef = useRef<HTMLInputElement | null>(null);

  const notify = useCallback((type: "ok" | "err", text: string) => {
    setToast({ type, text });
    window.setTimeout(() => {
      setToast((curr) => (curr?.text === text ? null : curr));
    }, 4000);
  }, []);

  const loadSceneIntoEditor = useCallback(
    (data: { scene_id: string; meta: SceneMeta; mask_b64: string }) => {
      const arr = base64ToUint8(data.mask_b64);
      setSceneId(data.scene_id);
      setSceneMeta(data.meta);
      setMask(arr);
      setHistory([arr]);
      setHistoryIdx(0);
      setDirty(false);
      setPreviewBust(Date.now());
      setResetSignal((n) => n + 1);
    },
    [],
  );

  useEffect(() => {
    let mounted = true;
    (async () => {
      try {
        const [health, sceneList] = await Promise.all([api.health(), api.listScenes()]);
        if (!mounted) return;
        setClasses(health.classes);
        setPresets(health.presets);
        setModelStatus(health.model);
        setScenes(sceneList);

        if (sceneList.length > 0) {
          const first = await api.getScene(sceneList[0].scene_id);
          if (mounted) loadSceneIntoEditor(first);
        } else {
          const sample = await api.createSampleScene(256, 256, 42);
          if (!mounted) return;
          loadSceneIntoEditor(sample);
          const refreshed = await api.listScenes();
          if (mounted) setScenes(refreshed);
        }
      } catch (err) {
        if (mounted) {
          notify("err", err instanceof Error ? err.message : "Backend tidak dapat dihubungi");
        }
      }
    })();
    return () => {
      mounted = false;
    };
  }, [loadSceneIntoEditor, notify]);

  const commitMaskEdit = useCallback(
    (nextMask: Uint8Array) => {
      setMask(nextMask);
      setDirty(true);
      setHistory((prev) => {
        const truncated = prev.slice(0, historyIdx + 1);
        const updated = [...truncated, nextMask].slice(-MAX_HISTORY);
        setHistoryIdx(updated.length - 1);
        return updated;
      });
    },
    [historyIdx],
  );

  const canUndo = historyIdx > 0;
  const canRedo = historyIdx >= 0 && historyIdx < history.length - 1;

  const handleUndo = useCallback(() => {
    if (!canUndo) return;
    const nextIdx = historyIdx - 1;
    setHistoryIdx(nextIdx);
    setMask(history[nextIdx]);
    setDirty(true);
  }, [canUndo, historyIdx, history]);

  const handleRedo = useCallback(() => {
    if (!canRedo) return;
    const nextIdx = historyIdx + 1;
    setHistoryIdx(nextIdx);
    setMask(history[nextIdx]);
    setDirty(true);
  }, [canRedo, historyIdx, history]);

  const handleSaveMask = useCallback(async () => {
    if (!sceneId) return;
    setBusy(true);
    try {
      const updated = await api.saveMask(sceneId, mask);
      setSceneMeta(updated.meta);
      setDirty(false);
      setScenes(await api.listScenes());
      notify("ok", "Masker tersimpan");
    } catch (err) {
      notify("err", err instanceof Error ? err.message : "Gagal menyimpan");
    } finally {
      setBusy(false);
    }
  }, [sceneId, mask, notify]);

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.target instanceof HTMLInputElement || e.target instanceof HTMLSelectElement) return;
      const key = e.key.toLowerCase();

      if ((e.ctrlKey || e.metaKey) && key === "z" && !e.shiftKey) {
        e.preventDefault();
        handleUndo();
        return;
      }
      if ((e.ctrlKey || e.metaKey) && (key === "y" || (key === "z" && e.shiftKey))) {
        e.preventDefault();
        handleRedo();
        return;
      }
      if ((e.ctrlKey || e.metaKey) && key === "s") {
        e.preventDefault();
        void handleSaveMask();
        return;
      }

      if (key === "v") setActiveTool("pan");
      else if (key === "b") setActiveTool("brush");
      else if (key === "e") setActiveTool("eraser");
      else if (key === "p") setActiveTool("polygon");
      else if (key === "g") setActiveTool("fill");
      else if (key === "m") setShowOverlay((s) => !s);
      else if (key === "[") setBrushSize((b) => Math.max(1, b - 2));
      else if (key === "]") setBrushSize((b) => Math.min(64, b + 2));
      else if (["1", "2", "3", "4"].includes(key)) {
        const cid = Number(key) - 1;
        setActiveClassId(cid);
        setVisibleClasses((prev) => ({ ...prev, [cid]: true }));
        if (activeTool === "pan" || activeTool === "eraser") {
          setActiveTool("brush");
        }
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [handleUndo, handleRedo, handleSaveMask, activeTool]);

  const handleSelectScene = async (id: string) => {
    setBusy(true);
    try {
      const s = await api.getScene(id);
      loadSceneIntoEditor(s);
    } catch (err) {
      notify("err", err instanceof Error ? err.message : "Gagal memuat scene");
    } finally {
      setBusy(false);
    }
  };

  const handleCreateSample = async () => {
    setBusy(true);
    try {
      const seed = Math.floor(Math.random() * 900) + 10;
      const sample = await api.createSampleScene(256, 256, seed);
      loadSceneIntoEditor(sample);
      setScenes(await api.listScenes());
      if (sample.meta.inference_error) {
        notify("err", sample.meta.inference_error);
      }
    } catch (err) {
      notify("err", err instanceof Error ? err.message : "Gagal membuat sample");
    } finally {
      setBusy(false);
    }
  };

  const handleUploadScene = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    e.target.value = "";
    if (!file) return;
    setBusy(true);
    try {
      const res = await api.uploadScene(file);
      loadSceneIntoEditor(res);
      setScenes(await api.listScenes());
      if (res.meta.inference_error) {
        notify("err", res.meta.inference_error);
      }
    } catch (err) {
      notify("err", err instanceof Error ? err.message : "Upload gagal");
    } finally {
      setBusy(false);
    }
  };

  const handleReloadModel = async () => {
    setBusy(true);
    try {
      const res = await api.reloadModel();
      setModelStatus(res.model);
      if (res.model.ready) {
        notify("ok", `Model siap: ${res.model.checkpoint_name}`);
      } else {
        notify("err", res.model.error ?? "Model belum tersedia di backend");
      }
    } catch (err) {
      notify("err", err instanceof Error ? err.message : "Gagal memeriksa model");
    } finally {
      setBusy(false);
    }
  };

  const handleRerunPrediction = async () => {
    if (!sceneId) return;
    setBusy(true);
    try {
      const res = await api.rerunPrediction(sceneId);
      loadSceneIntoEditor(res);
      setScenes(await api.listScenes());
      notify("ok", "Segmentasi U-Net diperbarui");
    } catch (err) {
      notify("err", err instanceof Error ? err.message : "Model U-Net tidak tersedia");
    } finally {
      setBusy(false);
    }
  };

  const triggerDownload = async (
    fmt: "geotiff-4class" | "geotiff-binary" | "png-4class" | "geojson",
  ) => {
    if (!sceneId) return;
    if (dirty) {
      await handleSaveMask();
    }
    window.open(api.exportUrl(sceneId, fmt), "_blank");
  };

  const liveStats = useMemo(() => computeLocalStats(mask, classes), [mask, classes]);
  const hoveredClass = hoverPixel ? classes.find((c) => c.id === hoverPixel.classId) : null;

  const tools: { id: ToolId; title: string; icon: React.ReactNode }[] = [
    { id: "pan", title: "Pan (V)", icon: <Hand className="h-4 w-4" /> },
    { id: "brush", title: "Brush (B)", icon: <Brush className="h-4 w-4" /> },
    { id: "eraser", title: "Erase to Clear Sky (E)", icon: <Eraser className="h-4 w-4" /> },
    { id: "polygon", title: "Polygon (P)", icon: <Pentagon className="h-4 w-4" /> },
    { id: "fill", title: "Fill Region Class (G)", icon: <PaintBucket className="h-4 w-4" /> },
  ];

  return (
    <div className="flex h-screen w-screen flex-col bg-neutral-100 text-neutral-900">
      {/* Minimal Light Header */}
      <header className="flex h-12 shrink-0 items-center justify-between border-b border-neutral-200 bg-white px-3.5">
        <div className="flex items-center gap-3">
          <span className="text-sm font-semibold tracking-tight text-neutral-900">CloudMask</span>
          <span className="h-4 w-px bg-neutral-200" />

          <select
            value={sceneId ?? ""}
            onChange={(e) => void handleSelectScene(e.target.value)}
            className="max-w-60 rounded-md border border-neutral-200 bg-neutral-50 px-2.5 py-1 text-xs text-neutral-800 focus:border-blue-500 focus:outline-none"
          >
            {scenes.map((s) => (
              <option key={s.scene_id} value={s.scene_id}>
                {s.meta.filename} ({s.meta.width}×{s.meta.height})
              </option>
            ))}
          </select>

          <button
            type="button"
            onClick={() => sceneUploadRef.current?.click()}
            className="flex items-center gap-1.5 rounded-md border border-neutral-200 bg-white px-2.5 py-1 text-xs font-medium text-neutral-700 hover:bg-neutral-50"
          >
            <Upload className="h-3.5 w-3.5" />
            Upload
          </button>
          <input
            ref={sceneUploadRef}
            type="file"
            accept=".tif,.tiff,.png,.jpg,.jpeg"
            onChange={handleUploadScene}
            className="hidden"
          />

          <button
            type="button"
            onClick={() => void handleCreateSample()}
            className="flex items-center gap-1 rounded-md border border-neutral-200 bg-white px-2.5 py-1 text-xs font-medium text-neutral-700 hover:bg-neutral-50"
          >
            <Plus className="h-3.5 w-3.5" />
            Sample
          </button>
        </div>

        <div className="flex items-center gap-2">
          {modelStatus && (
            <div className="flex items-center gap-1">
              <span
                title={modelStatus.error ?? modelStatus.checkpoint_name ?? ""}
                className={`flex items-center gap-1.5 rounded-md border px-2 py-1 text-xs font-medium ${
                  modelStatus.ready
                    ? "border-emerald-200 bg-emerald-50 text-emerald-700"
                    : "border-rose-200 bg-rose-50 text-rose-700"
                }`}
              >
                <span
                  className={`h-1.5 w-1.5 rounded-full ${
                    modelStatus.ready ? "bg-emerald-500" : "bg-rose-500"
                  }`}
                />
                {modelStatus.ready ? "U-Net Ready" : "Model Missing / Error"}
              </span>
              <button
                type="button"
                onClick={() => void handleReloadModel()}
                title="Cek ulang model backend"
                className="rounded-md border border-neutral-200 bg-white p-1.5 text-neutral-600 hover:bg-neutral-50"
              >
                <RefreshCw className={`h-3.5 w-3.5 ${busy ? "animate-spin" : ""}`} />
              </button>
            </div>
          )}

          <button
            type="button"
            onClick={() => void handleSaveMask()}
            disabled={!sceneId || !dirty}
            className={`flex items-center gap-1.5 rounded-md px-3 py-1 text-xs font-medium transition ${
              dirty
                ? "bg-neutral-900 text-white hover:bg-neutral-800"
                : "border border-neutral-200 bg-neutral-50 text-neutral-400"
            }`}
          >
            <Save className="h-3.5 w-3.5" />
            {dirty ? "Save" : "Saved"}
          </button>
        </div>
      </header>

      {/* Main Workspace */}
      <div className="flex min-h-0 flex-1">
        {/* Icon-Only Left Tool Rail */}
        <aside className="flex w-12 shrink-0 flex-col items-center gap-1 border-r border-neutral-200 bg-white py-2.5">
          {tools.map((t) => {
            const active = activeTool === t.id;
            return (
              <button
                key={t.id}
                type="button"
                title={t.title}
                onClick={() => setActiveTool(t.id)}
                className={`flex h-9 w-9 items-center justify-center rounded-md transition ${
                  active
                    ? "bg-neutral-900 text-white"
                    : "text-neutral-600 hover:bg-neutral-100 hover:text-neutral-900"
                }`}
              >
                {t.icon}
              </button>
            );
          })}

          <div className="my-1.5 h-px w-6 bg-neutral-200" />

          <button
            type="button"
            title="Undo (Ctrl+Z)"
            disabled={!canUndo}
            onClick={handleUndo}
            className="flex h-9 w-9 items-center justify-center rounded-md text-neutral-600 hover:bg-neutral-100 disabled:opacity-35"
          >
            <Undo2 className="h-4 w-4" />
          </button>
          <button
            type="button"
            title="Redo (Ctrl+Y)"
            disabled={!canRedo}
            onClick={handleRedo}
            className="flex h-9 w-9 items-center justify-center rounded-md text-neutral-600 hover:bg-neutral-100 disabled:opacity-35"
          >
            <Redo2 className="h-4 w-4" />
          </button>
          <button
            type="button"
            title="Fit View"
            onClick={() => setResetSignal((n) => n + 1)}
            className="flex h-9 w-9 items-center justify-center rounded-md text-neutral-600 hover:bg-neutral-100"
          >
            <Maximize2 className="h-4 w-4" />
          </button>
        </aside>

        {/* Center Canvas */}
        <main className="relative flex min-w-0 flex-1 flex-col">
          {/* Model Error Banner (only when model is missing or errored) */}
          {modelStatus && !modelStatus.ready && (
            <div className="flex items-center justify-between border-b border-rose-200 bg-rose-50 px-4 py-2 text-xs text-rose-800">
              <div className="flex items-center gap-2">
                <AlertCircle className="h-4 w-4 shrink-0 text-rose-600" />
                <span>{modelStatus.error}</span>
              </div>
              <button
                type="button"
                onClick={() => void handleReloadModel()}
                className="shrink-0 rounded border border-rose-300 bg-white px-2.5 py-0.5 text-xs font-medium text-rose-700 hover:bg-rose-100"
              >
                Reload Model
              </button>
            </div>
          )}

          {/* Brush Size Floating Control (only when brush/eraser active) */}
          {(activeTool === "brush" || activeTool === "eraser") && (
            <div className="absolute top-3 left-3 z-20 flex items-center gap-2.5 rounded-md border border-neutral-200 bg-white/95 px-2.5 py-1.5 text-xs shadow-sm">
              <span className="text-neutral-500">Size</span>
              <input
                type="range"
                min={1}
                max={48}
                value={brushSize}
                onChange={(e) => setBrushSize(Number(e.target.value))}
                className="w-24 accent-neutral-900"
              />
              <span className="w-8 text-right font-mono text-neutral-800">{brushSize}px</span>
            </div>
          )}

          {sceneId && sceneMeta ? (
            <AnnotationCanvas
              imageUrl={api.previewUrl(sceneId, preset, previewBust)}
              width={sceneMeta.width}
              height={sceneMeta.height}
              mask={mask}
              classes={classes}
              visibleClasses={visibleClasses}
              showOverlay={showOverlay}
              opacity={opacity}
              activeTool={activeTool}
              activeClassId={activeClassId}
              brushSize={brushSize}
              zoomSignal={zoomSignal}
              resetSignal={resetSignal}
              onMaskCommit={commitMaskEdit}
              onHoverPixel={setHoverPixel}
              onZoomChange={setDisplayZoom}
            />
          ) : (
            <div className="flex h-full items-center justify-center text-xs text-neutral-500">
              Loading...
            </div>
          )}

          {/* Compact Bottom-Right Controls */}
          <div className="absolute right-3 bottom-3 z-20 flex items-center gap-1.5 rounded-md border border-neutral-200 bg-white/95 px-2 py-1 text-xs shadow-sm">
            {hoverPixel && (
              <>
                <span className="px-1 font-mono text-[11px] text-neutral-600">
                  {hoverPixel.x},{hoverPixel.y} · {hoveredClass?.name}
                </span>
                <span className="h-3.5 w-px bg-neutral-200" />
              </>
            )}

            <button
              type="button"
              onClick={() => setShowOverlay((s) => !s)}
              className={`flex items-center gap-1 rounded px-1.5 py-0.5 text-xs font-medium ${
                showOverlay ? "bg-neutral-900 text-white" : "text-neutral-600 hover:bg-neutral-100"
              }`}
              title="Toggle Mask (M)"
            >
              {showOverlay ? <Eye className="h-3.5 w-3.5" /> : <EyeOff className="h-3.5 w-3.5" />}
              Mask
            </button>

            <span className="h-3.5 w-px bg-neutral-200" />

            <button
              type="button"
              onClick={() => setZoomSignal((z) => (z < 0 ? z - 1 : -1))}
              className="rounded p-1 text-neutral-600 hover:bg-neutral-100"
            >
              <ZoomOut className="h-3.5 w-3.5" />
            </button>
            <span className="w-10 text-center font-mono text-[11px] text-neutral-700">
              {Math.round(displayZoom * 100)}%
            </span>
            <button
              type="button"
              onClick={() => setZoomSignal((z) => (z > 0 ? z + 1 : 1))}
              className="rounded p-1 text-neutral-600 hover:bg-neutral-100"
            >
              <ZoomIn className="h-3.5 w-3.5" />
            </button>
          </div>
        </main>

        {/* Clean Right Inspector */}
        <aside className="flex w-64 shrink-0 flex-col gap-5 overflow-y-auto border-l border-neutral-200 bg-white p-3.5">
          {/* Classes */}
          <section className="space-y-2">
            <div className="flex items-center justify-between">
              <span className="text-[11px] font-semibold tracking-wide text-neutral-500 uppercase">
                Classes
              </span>
              <span className="font-mono text-[11px] text-neutral-500">
                Cloud {liveStats.occluded_percent}%
              </span>
            </div>

            <div className="space-y-1">
              {liveStats.classes.map((cls) => {
                const isSelected = activeClassId === cls.id;
                const isVisible = visibleClasses[cls.id];
                return (
                  <div
                    key={cls.id}
                    onClick={() => {
                      setActiveClassId(cls.id);
                      setVisibleClasses((prev) => ({ ...prev, [cls.id]: true }));
                      if (activeTool === "pan" || activeTool === "eraser") {
                        setActiveTool("brush");
                      }
                    }}
                    className={`flex cursor-pointer items-center justify-between rounded-md border px-2 py-1.5 text-xs transition ${
                      isSelected
                        ? "border-neutral-900 bg-neutral-100 font-medium"
                        : "border-transparent hover:bg-neutral-50"
                    }`}
                  >
                    <div className="flex items-center gap-2">
                      <span
                        className="h-3 w-3 shrink-0 rounded-sm"
                        style={{ backgroundColor: cls.color }}
                      />
                      <span className="text-neutral-800">{cls.name}</span>
                    </div>

                    <div className="flex items-center gap-1.5">
                      <span className="font-mono text-[11px] text-neutral-500">
                        {cls.percent}%
                      </span>
                      <button
                        type="button"
                        onClick={(e) => {
                          e.stopPropagation();
                          setVisibleClasses((prev) => ({ ...prev, [cls.id]: !prev[cls.id] }));
                        }}
                        className="rounded p-0.5 text-neutral-400 hover:text-neutral-700"
                      >
                        {isVisible ? <Eye className="h-3.5 w-3.5" /> : <EyeOff className="h-3.5 w-3.5" />}
                      </button>
                    </div>
                  </div>
                );
              })}
            </div>

            <div className="pt-1">
              <div className="mb-1 flex items-center justify-between text-[11px] text-neutral-500">
                <span>Opacity</span>
                <span className="font-mono">{Math.round(opacity * 100)}%</span>
              </div>
              <input
                type="range"
                min={0.1}
                max={1}
                step={0.05}
                value={opacity}
                onChange={(e) => setOpacity(Number(e.target.value))}
                className="w-full accent-neutral-900"
              />
            </div>
          </section>

          {/* Band Composite */}
          <section className="space-y-2 border-t border-neutral-200 pt-3.5">
            <span className="block text-[11px] font-semibold tracking-wide text-neutral-500 uppercase">
              Composite
            </span>
            <select
              value={preset}
              onChange={(e) => setPreset(e.target.value)}
              className="w-full rounded-md border border-neutral-200 bg-neutral-50 px-2.5 py-1.5 text-xs text-neutral-800 focus:border-blue-500 focus:outline-none"
            >
              {Object.entries(presets).map(([k, label]) => (
                <option key={k} value={k}>
                  {label}
                </option>
              ))}
            </select>
            {sceneMeta && (
              <div className="text-[11px] text-neutral-500">
                {sceneMeta.band_profile ?? `${sceneMeta.original_bands} bands`} ·{" "}
                {sceneMeta.crs ?? "No CRS"}
              </div>
            )}
          </section>

          {/* Auto-Segment Action */}
          <section className="space-y-2 border-t border-neutral-200 pt-3.5">
            <span className="block text-[11px] font-semibold tracking-wide text-neutral-500 uppercase">
              Inference
            </span>
            <button
              type="button"
              onClick={() => void handleRerunPrediction()}
              disabled={!sceneId || !modelStatus?.ready}
              className="w-full rounded-md bg-neutral-900 px-3 py-2 text-xs font-medium text-white hover:bg-neutral-800 disabled:bg-neutral-200 disabled:text-neutral-400"
            >
              Run U-Net Segmentation
            </button>
          </section>

          {/* Exports */}
          <section className="space-y-1.5 border-t border-neutral-200 pt-3.5">
            <span className="mb-1 block text-[11px] font-semibold tracking-wide text-neutral-500 uppercase">
              Export
            </span>
            <button
              type="button"
              disabled={!sceneId}
              onClick={() => void triggerDownload("geotiff-binary")}
              className="flex w-full items-center justify-between rounded-md border border-neutral-200 bg-white px-2.5 py-1.5 text-xs font-medium text-neutral-800 hover:bg-neutral-50"
            >
              <span>Binary Mask M (Restormer)</span>
              <Download className="h-3.5 w-3.5 text-neutral-500" />
            </button>
            <button
              type="button"
              disabled={!sceneId}
              onClick={() => void triggerDownload("geotiff-4class")}
              className="flex w-full items-center justify-between rounded-md border border-neutral-200 bg-white px-2.5 py-1.5 text-xs text-neutral-700 hover:bg-neutral-50"
            >
              <span>4-Class GeoTIFF</span>
              <Download className="h-3.5 w-3.5 text-neutral-400" />
            </button>
            <button
              type="button"
              disabled={!sceneId}
              onClick={() => void triggerDownload("png-4class")}
              className="flex w-full items-center justify-between rounded-md border border-neutral-200 bg-white px-2.5 py-1.5 text-xs text-neutral-700 hover:bg-neutral-50"
            >
              <span>4-Class PNG</span>
              <Download className="h-3.5 w-3.5 text-neutral-400" />
            </button>
            <button
              type="button"
              disabled={!sceneId}
              onClick={() => void triggerDownload("geojson")}
              className="flex w-full items-center justify-between rounded-md border border-neutral-200 bg-white px-2.5 py-1.5 text-xs text-neutral-700 hover:bg-neutral-50"
            >
              <span>Polygons GeoJSON</span>
              <Download className="h-3.5 w-3.5 text-neutral-400" />
            </button>
          </section>
        </aside>
      </div>

      {/* Minimal Toast */}
      {toast && (
        <div
          className={`fixed bottom-4 left-16 z-50 rounded-md border px-3 py-1.5 text-xs font-medium shadow-md ${
            toast.type === "ok"
              ? "border-neutral-200 bg-white text-neutral-900"
              : "border-rose-200 bg-rose-50 text-rose-800"
          }`}
        >
          {toast.text}
        </div>
      )}
    </div>
  );
}
