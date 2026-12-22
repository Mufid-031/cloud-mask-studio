import type { HealthResponse, ModelStatus, SceneListItem, SceneResponse } from "./types";

async function handleJson<T>(res: Response): Promise<T> {
  if (!res.ok) {
    let msg = `HTTP ${res.status}`;
    try {
      const data = await res.json();
      if (data?.detail) msg = String(data.detail);
    } catch {
      // ignore
    }
    throw new Error(msg);
  }
  return res.json() as Promise<T>;
}

export const api = {
  health: (): Promise<HealthResponse> =>
    fetch("/api/health").then((r) => handleJson<HealthResponse>(r)),

  reloadModel: (): Promise<{ model: ModelStatus }> =>
    fetch("/api/model/reload", { method: "POST" }).then((r) =>
      handleJson<{ model: ModelStatus }>(r),
    ),

  listScenes: (): Promise<SceneListItem[]> =>
    fetch("/api/scenes").then((r) => handleJson<SceneListItem[]>(r)),

  createSampleScene: (width = 256, height = 256, seed = 42): Promise<SceneResponse> =>
    fetch("/api/scenes/sample", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ width, height, seed }),
    }).then((r) => handleJson<SceneResponse>(r)),

  uploadScene: (file: File): Promise<SceneResponse> => {
    const fd = new FormData();
    fd.append("file", file);
    return fetch("/api/scenes/upload", { method: "POST", body: fd }).then((r) =>
      handleJson<SceneResponse>(r),
    );
  },

  getScene: (sceneId: string): Promise<SceneResponse> =>
    fetch(`/api/scenes/${sceneId}`).then((r) => handleJson<SceneResponse>(r)),

  previewUrl: (sceneId: string, preset: string, bust?: number): string =>
    `/api/scenes/${sceneId}/preview?preset=${encodeURIComponent(preset)}${bust ? `&t=${bust}` : ""}`,

  rerunPrediction: (sceneId: string): Promise<SceneResponse> =>
    fetch(`/api/scenes/${sceneId}/predict`, {
      method: "POST",
    }).then((r) => handleJson<SceneResponse>(r)),

  saveMask: (sceneId: string, mask: Uint8Array): Promise<SceneResponse> => {
    const b64 = uint8ToBase64(mask);
    return fetch(`/api/scenes/${sceneId}/mask`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ mask_b64: b64 }),
    }).then((r) => handleJson<SceneResponse>(r));
  },

  exportUrl: (
    sceneId: string,
    fmt: "geotiff-4class" | "geotiff-binary" | "png-4class" | "geojson",
  ): string => `/api/scenes/${sceneId}/export/${fmt}`,
};

export function base64ToUint8(b64: string): Uint8Array {
  const bin = atob(b64);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) {
    out[i] = bin.charCodeAt(i);
  }
  return out;
}

export function uint8ToBase64(arr: Uint8Array): string {
  const chunkSize = 0x8000;
  let str = "";
  for (let i = 0; i < arr.length; i += chunkSize) {
    str += String.fromCharCode(...arr.subarray(i, i + chunkSize));
  }
  return btoa(str);
}
