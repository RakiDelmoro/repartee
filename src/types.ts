export interface AudioChunk {
  startS: number;
  endS: number;
}

/** One word with the time the ASR model measured for it, in seconds. */
export interface WordTiming {
  startS: number;
  endS: number;
  text: string;
}

export interface Transcript {
  text: string;
  language: string;
  durationS: number;
  chunks: AudioChunk[];
  /** Absolute word timings, offset by the chunk each word came from. */
  words: WordTiming[];
  model: string;
  elapsedS: number;
}

export interface Entry {
  id: string;
  device: string;
  startedAt: string | null;
  endedAt: string | null;
  durationS: number | null;
  language: string | null;
  model: string | null;
  audio: string | null;
  audioBytes: number | null;
  status: string;
  createdAt: string;
  summary: string;
  transcript: string;
  /**
   * Search keys extracted from the transcript. They are the tree's lexical
   * anchors: a summary can drop a name, a key list should not.
   */
  keys: string[];
}

export interface EntryRow {
  id: string;
  device: string;
  started_at: string | null;
  ended_at: string | null;
  duration_s: number | null;
  language: string | null;
  model: string | null;
  audio: string | null;
  audio_bytes: number | null;
  status: string;
  created_at: string;
  path: string;
  summary: string;
  transcript?: string;
  keys: string[];
}

export interface SearchHit {
  id: string;
  path: string | null;
  device: string | null;
  started_at: string | null;
  duration_s: number | null;
  kind: string;
  seq: number;
  segment_id: number;
  start_s: number | null;
  end_s: number | null;
  snippet: string;
  text: string;
  score: number;
  matched_by: string;
}

export interface NeuralNode {
  id: string;
  label: string;
  started_at: string | null;
  /** When the recording stopped; the node is named after this. */
  ended_at: string | null;
  duration_s: number | null;
  segments: number;
  summary: string;
  cluster: number;
  /** Normalised 0..1 position, assigned once on the server. */
  x: number;
  y: number;
}

export interface NeuralLink {
  source: string;
  target: string;
  weight: number;
  kind: string;
}

export interface TopicCluster {
  id: number;
  count: number;
  label: string;
}

export interface NeuralData {
  nodes: NeuralNode[];
  links: NeuralLink[];
  clusters: TopicCluster[];
  days: string[];
}
