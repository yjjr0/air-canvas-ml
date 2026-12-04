import { useState, type KeyboardEvent as ReactKeyboardEvent } from 'react';
import { CollectorPanel } from './CollectorPanel';
import { GestureGuide } from './GestureGuide';
import { TeachPanel } from './TeachPanel';
import { AirCanvasEngine, EngineSnapshot } from '../engine/engine';

interface TabsPanelProps {
  engine: AirCanvasEngine | null;
  snap: EngineSnapshot;
}

type Tab = 'gestures' | 'teach' | 'collect';
const TABS: { id: Tab; label: string }[] = [
    { id: 'gestures', label: 'Gestures' },
    { id: 'teach', label: 'Teach' },
    { id: 'collect', label: 'Collect data' },
];

export function TabsPanel({ engine, snap }: TabsPanelProps) {
    const changeTab = () => {
        const hash = window.location.hash.slice(1);
        return hash === 'teach' || hash === 'collect' ? hash : 'gestures';
    }
    const [tab, setTab] = useState<Tab>(changeTab);

    return (
        <section className="panel tabs-panel">
            <TabsSelector tab={tab} setTab={setTab} />
            <div className="tabpanel" role="tabpanel" id={`panel-${tab}`} aria-labelledby={`tab-${tab}`} tabIndex={0}>
                {tab === 'gestures' && <GestureGuide />}
                {tab === 'teach' && <TeachPanel engine={engine} snap={snap} />}
                {tab === 'collect' && <CollectorPanel engine={engine} snap={snap} />}
            </div>
        </section>
    );
}

function TabsSelector({ tab, setTab }: { tab: Tab; setTab: (tab: Tab) => void }) {
    const onTabKey = (ev: ReactKeyboardEvent<HTMLButtonElement>) => {
        const i = TABS.findIndex((t) => t.id === tab);
        const next = ev.key === 'ArrowRight' ? (i + 1) % TABS.length : ev.key === 'ArrowLeft' ? (i - 1 + TABS.length) % TABS.length : -1;
        if (next < 0) return;
        ev.preventDefault();
        setTab(TABS[next].id);
        document.getElementById(`tab-${TABS[next].id}`)?.focus();
    };

    return (
        <div className="tabs" role="tablist" aria-label="Tools">
            {TABS.map((t) => (
                <button
                    key={t.id}
                    id={`tab-${t.id}`}
                    type="button"
                    role="tab"
                    aria-selected={tab === t.id}
                    aria-controls={`panel-${t.id}`}
                    tabIndex={tab === t.id ? 0 : -1}
                    className="tab"
                    onClick={() => setTab(t.id)}
                    onKeyDown={onTabKey}
                >
                {t.label}
                </button>
            ))}
        </div>
    );
}