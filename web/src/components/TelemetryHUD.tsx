import type { AirCanvasEngine, EngineSnapshot } from '../engine/engine';
import { GestureClassifier, type Backend } from '../ml/onnxClassifier';
import { useState } from 'react';

interface MetricItem {
  label: string;
  value: string;
}

function getTelemetryMetrics(snap: EngineSnapshot): MetricItem[] {
  const demo = snap.mode === 'demo';
  const live = snap.mode === 'camera';
  const fmt = (v: number, digits = 1): string => (v > 0 ? v.toFixed(digits) : '–');

  return [
    {
      label: 'Landmark frames',
      value: live || demo ? `${fmt(snap.trackerFps, 0)} per second` : '–',
    },
    {
      label: 'Hand tracking',
      value: live
        ? `${fmt(snap.trackMs)} ms on ${snap.delegate === 'GPU' ? 'GPU' : 'CPU'}`
        : demo
          ? 'skipped in the replay'
          : '–',
    },
    {
      label: 'Gesture model',
      value: snap.modelMs > 0 ? `${fmt(snap.modelMs, 2)} ms per window` : '–',
    },
    {
      label: 'Model',
      value: snap.meta
        ? `${(snap.meta.params / 1000).toFixed(1)}K parameters, ${Math.round(snap.meta.onnx_kb)} KB`
        : '–',
    },
    {
      label: 'Input window',
      value: snap.meta ? `${snap.meta.window} frames at ${snap.meta.fps} Hz` : '–',
    },
  ];
}

function MetricRow({ label, value }: MetricItem) {
  return (
    <div>
      <dt>{label}</dt>
      <dd>{value}</dd>
    </div>
  );
}

function MetricsList({ snap }: { snap: EngineSnapshot }) {
  return (
    <dl className="metrics">
      {getTelemetryMetrics(snap).map((metric) => (
        <MetricRow key={metric.label} {...metric} />
      ))}
    </dl>
  );
}

interface BackendSelectorProps {
  engine: AirCanvasEngine | null;
  snap: EngineSnapshot;
}

function BackendSelector({ engine, snap }: BackendSelectorProps) {
  const webgpu = GestureClassifier.webgpuAvailable();
  const [pending, setPending] = useState<Backend | null>(null);
  const shown = pending ?? snap.backend;

  const choose = (backend: Backend) => {
    if (!engine || backend === snap.backend) return;
    setPending(backend);
    void engine.setBackend(backend).finally(() => setPending(null));
  };

  return (
    <fieldset className="backend" disabled={!engine || snap.backendBusy} aria-busy={snap.backendBusy}>
      <legend>Run the model on{snap.backendBusy ? ' (switching…)' : ''}</legend>
      <label>
        <input type="radio" name="backend" checked={shown === 'wasm'} onChange={() => choose('wasm')} />
        CPU (WASM, 1 thread)
      </label>
      <label title={webgpu ? undefined : 'This browser does not expose WebGPU'}>
        <input type="radio" name="backend" checked={shown === 'webgpu'} disabled={!webgpu} onChange={() => choose('webgpu')} />
        GPU (WebGPU)
      </label>
    </fieldset>
  );
}

export function TelemetryHUD({ engine, snap }: { engine: AirCanvasEngine | null; snap: EngineSnapshot }) {
  return (
    <section className="panel telemetry" aria-labelledby="telemetry-title">
      <h2 id="telemetry-title">On this device</h2>
      <MetricsList snap={snap} />
      <BackendSelector engine={engine} snap={snap} />
    </section>
  );
}
