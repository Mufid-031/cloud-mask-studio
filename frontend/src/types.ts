export type ToolId = "pan" | "brush" | "eraser" | "polygon" | "fill";

export interface CloudClassInfo {
  id: number;
  key: string;
  name: string;
  color: string;
  description: string;
}

export interface ClassStat {
  id: number;
  key: string;
  name: string;
  color: string;
  pixels: number;
  percent: number;
}

export interface SceneStats {
  total_pixels: number;
  occluded_pixels: number;
  occluded_percent: number;
  classes: ClassStat[];
}

export interface ModelStatus {
  architecture: string;
  in_channels: number;
  num_classes: number;
  device: string;
  ready: boolean;
  state: "ready" | "missing" | "error";
  checkpoint_name: string | null;
  checkpoints_dir: string;
  error: string | null;
}

export interface HealthResponse {
  status: string;
  classes: CloudClassInfo[];
  bands: string[];
  presets: Record<string, string>;
  model: ModelStatus;
}

export interface SceneMeta {
  filename: string;
  width: number;
  height: number;
  original_bands: number;
  band_profile?: string;
  is_13band: boolean;
  crs: string | null;
  transform: number[] | null;
  dtype: string;
  edited_manually?: boolean;
  inference_error?: string | null;
  inference?: {
    mode: string;
    mean_confidence: number;
    checkpoint_name: string | null;
  } | null;
}

export interface SceneResponse {
  scene_id: string;
  meta: SceneMeta;
  stats: SceneStats;
  mask_b64: string;
}

export interface SceneListItem {
  scene_id: string;
  meta: SceneMeta;
  stats: SceneStats;
}
